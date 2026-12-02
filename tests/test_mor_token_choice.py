"""Mixture-of-Recursions (MoR) token-choice routing tests: PyTorch reference, Triton optimized operators,
DeltaMoE / HierDeltaMoE recursive blocks, and Qwen3.5 integration (gradient checkpointing & recursion-wise KV cache)."""

import copy
import sys

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.modules["fla"] = None  # type: ignore[assignment]  # CPU-safe Qwen3.5 tests without flash-linear-attention
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: E402

from shared_delta_moe import (  # noqa: E402
    DeltaMoE,
    HierDeltaMoE,
    TokenChoiceRecursionBlock,
    TokenChoiceRouter,
    max_vio,
    random_experts,
    routing_entropy,
    token_choice_loop_batched,
    token_choice_loop_flat,
)
from shared_delta_moe.constants import HAS_TRITON  # noqa: E402
from shared_delta_moe.models.mor import token_choice_route_pytorch  # noqa: E402
from shared_delta_moe.models.qwen3_5.mor import mor_token_choice_layers  # noqa: E402

GPU = torch.cuda.is_available() and HAS_TRITON


def _naive_token_choice_loop(
    fn,
    x: torch.Tensor,
    router: TokenChoiceRouter,
    valid_mask: torch.Tensor | None = None,
    force_max_depth: bool = False,
):
    """Independent token-by-token reference for token-wise stacks (exact paper Eq. 2.2)."""
    orig_shape = x.shape
    x_flat = x.reshape(-1, orig_shape[-1])
    T = x_flat.shape[0]
    logits = router.logits(x_flat).float() / router.temp
    probs = torch.sigmoid(logits) * router.alpha if router.router_func == "sigmoid" else F.softmax(logits, dim=-1) * router.alpha
    if force_max_depth:
        depths = torch.full((T,), router.num_recursions - 1, dtype=torch.int64, device=x.device)
    else:
        scores = probs + router.router_bias.unsqueeze(0) if router.router_bias is not None else probs
        depths = scores.argmax(dim=-1)
    if valid_mask is not None:
        m = valid_mask.reshape(-1).ne(0)
        depths = torch.where(m, depths, torch.zeros_like(depths))
    weights = probs.gather(-1, depths.unsqueeze(-1)).squeeze(-1)

    outs = []
    for t in range(T):
        h = x_flat[t : t + 1]
        d = int(depths[t].item())
        for r in range(d + 1):
            h = fn(h, r)
        if router.gating == "weighted":
            h = (h.float() * weights[t]).to(x.dtype)
        if router.residual:
            h = x_flat[t : t + 1] + h
        outs.append(h)
    return torch.cat(outs, dim=0).view(orig_shape), depths, weights


# --------------------------------------------------------------------------------------------- Router & metrics (CPU)


@pytest.mark.parametrize("router_type", ["linear", "mlp", "wide_mlp"])
@pytest.mark.parametrize("router_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("balancing", ["loss", "loss_free", "none"])
@pytest.mark.parametrize("z_loss", [True, False])
def test_router_variants_and_losses(router_type, router_func, balancing, z_loss):
    torch.manual_seed(0)
    H, N_r = 24, 3
    router = TokenChoiceRouter(
        H,
        N_r,
        router_type=router_type,
        router_func=router_func,
        balancing=balancing,
        z_loss=z_loss,
        temp=1.3,
    )
    x = torch.randn(2, 9, H, requires_grad=True)
    res = router.route(x, backend="pytorch")
    assert res.depths.shape == (2, 9)
    assert res.weights.shape == (2, 9)
    assert res.counts.shape == (N_r,)
    assert int(res.counts.sum().item()) == 18
    assert torch.isclose(res.balancing_ratio.sum(), torch.tensor(1.0))

    if balancing == "loss":
        assert res.balancing_loss is not None
        assert res.balancing_loss.ndim == 0
    else:
        assert res.balancing_loss is None

    if z_loss:
        assert res.z_loss is not None
        assert res.z_loss.ndim == 0
        # Verify exact ST-MoE z-loss value
        z = router.logits(x).float() / router.temp
        want_z = torch.logsumexp(z, dim=-1).square().mean()
        torch.testing.assert_close(res.z_loss, want_z)
    else:
        assert res.z_loss is None

    loss = res.weights.sum()
    if res.balancing_loss is not None:
        loss = loss + 0.1 * res.balancing_loss
    if res.z_loss is not None:
        loss = loss + 1e-4 * res.z_loss
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in router.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_loss_free_bias_affects_selection_only():
    torch.manual_seed(1)
    H, N_r = 16, 4
    router = TokenChoiceRouter(H, N_r, balancing="loss_free", bias_update_rate=0.05)
    x = torch.randn(3, 12, H)
    # Bias heavily toward depth 2
    router.router_bias.copy_(torch.tensor([-10.0, -10.0, 10.0, -10.0]))
    res = router.route(x, backend="pytorch")
    assert (res.depths == 2).all()
    # Weights must come from UNBIASED softmax probabilities, not probs + bias!
    unbiased_probs = F.softmax(router.logits(x).float(), dim=-1)
    torch.testing.assert_close(res.weights, unbiased_probs[..., 2])

    # Update bias: depth 2 is overloaded (ratio=1 > 0.25 -> bias decreases), others underloaded (bias increases)
    before = router.router_bias.clone()
    router.update_bias(res.balancing_ratio)
    expected_delta = torch.tensor([0.05, 0.05, -0.05, 0.05])
    torch.testing.assert_close(router.router_bias - before, expected_delta)


def test_metrics_max_vio_and_entropy():
    balanced = torch.tensor([0.25, 0.25, 0.25, 0.25])
    torch.testing.assert_close(max_vio(balanced), torch.tensor(0.0))
    torch.testing.assert_close(routing_entropy(balanced), torch.tensor(torch.log(torch.tensor(4.0)).item()), atol=1e-5, rtol=1e-5)

    collapsed = torch.tensor([1.0, 0.0, 0.0, 0.0])
    torch.testing.assert_close(max_vio(collapsed), torch.tensor(3.0))
    assert routing_entropy(collapsed).item() < 1e-6


def test_valid_mask_excludes_padding_and_clamps_depth():
    torch.manual_seed(2)
    H, N_r = 16, 3
    router = TokenChoiceRouter(H, N_r, balancing="loss", z_loss=True)
    x = torch.randn(2, 8, H, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]])
    res = router.route(x, valid_mask=mask, backend="pytorch")
    assert int(res.counts.sum().item()) == 8
    assert (res.depths[mask == 0] == 0).all()

    # Exact match to routing only the 8 valid tokens
    x_valid = x[mask == 1].detach().clone().requires_grad_(True)
    res_valid = router.route(x_valid, backend="pytorch")
    torch.testing.assert_close(res.balancing_loss, res_valid.balancing_loss)
    torch.testing.assert_close(res.z_loss, res_valid.z_loss)
    torch.testing.assert_close(res.balancing_ratio, res_valid.balancing_ratio)

    # All-zero mask must not NaN
    zero_mask = torch.zeros_like(mask)
    res_zero = router.route(x, valid_mask=zero_mask, backend="pytorch")
    assert int(res_zero.counts.sum().item()) == 0
    assert (res_zero.depths == 0).all()
    assert torch.isfinite(res_zero.balancing_loss) and torch.isfinite(res_zero.z_loss)


# --------------------------------------------------------------------------------------------- Flat & Batched loops (CPU)


@pytest.mark.parametrize("gating", ["weighted", "unweighted"])
@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("num_recursions", [1, 3, 4])
def test_flat_and_batched_match_naive_reference(gating, residual, num_recursions):
    torch.manual_seed(10)
    B, S, H = 3, 11, 24
    layer = nn.Sequential(nn.Linear(H, H), nn.SiLU(), nn.Linear(H, H))
    router = TokenChoiceRouter(H, num_recursions, gating=gating, residual=residual)
    x_base = torch.randn(B, S, H)

    # Reference
    x_ref = x_base.clone().requires_grad_(True)
    r_ref = copy.deepcopy(router)
    l_ref = copy.deepcopy(layer)
    y_ref, d_ref, w_ref = _naive_token_choice_loop(lambda h, r: l_ref(h), x_ref, r_ref)
    g_out = torch.randn_like(y_ref)
    y_ref.backward(g_out)

    # Flat mode
    x_flat = x_base.clone().requires_grad_(True)
    r_flat = copy.deepcopy(router)
    l_flat = copy.deepcopy(layer)
    out_flat = token_choice_loop_flat(lambda h, r, ctx: l_flat(h), x_flat, r_flat, backend="pytorch")
    out_flat.hidden_states.backward(g_out)

    torch.testing.assert_close(out_flat.hidden_states, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(out_flat.route.depths, d_ref.view(B, S))
    torch.testing.assert_close(out_flat.route.weights, w_ref.view(B, S))
    torch.testing.assert_close(x_flat.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(r_flat.net.weight.grad, r_ref.net.weight.grad, atol=1e-5, rtol=1e-5)
    for pf, pr in zip(l_flat.parameters(), l_ref.parameters()):
        torch.testing.assert_close(pf.grad, pr.grad, atol=1e-5, rtol=1e-5)

    # Batched 2D mode
    x_bat = x_base.clone().requires_grad_(True)
    r_bat = copy.deepcopy(router)
    l_bat = copy.deepcopy(layer)
    out_bat = token_choice_loop_batched(lambda h, r, ctx: l_bat(h), x_bat, r_bat, backend="pytorch")
    out_bat.hidden_states.backward(g_out)

    torch.testing.assert_close(out_bat.hidden_states, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_bat.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(r_bat.net.weight.grad, r_ref.net.weight.grad, atol=1e-5, rtol=1e-5)
    for pb, pr in zip(l_bat.parameters(), l_ref.parameters()):
        torch.testing.assert_close(pb.grad, pr.grad, atol=1e-5, rtol=1e-5)


def test_empty_batch_rows_and_extreme_skews():
    """Explicitly tests batches where earlier/middle rows have 0 active tokens at r >= 1 (regression for official MoR bug),
    plus all-depth-0, all-max-depth, B=1, and S=1."""
    torch.manual_seed(20)
    H, N_r = 16, 3
    layer = nn.Linear(H, H)
    router = TokenChoiceRouter(H, N_r, balancing="loss_free")

    # Craft inputs so batch 0 and batch 2 have all depth 0, batch 1 has mixed, batch 3 has all depth 2.
    with torch.no_grad():
        router.net.weight.zero_()
        router.net.weight[0, 0] = 5.0
        router.net.weight[1, 1] = 5.0
        router.net.weight[2, 2] = 5.0

    B, S = 4, 6
    x = torch.zeros(B, S, H)
    x[0, :, 0] = 1.0  # batch 0 -> all depth 0
    x[1, :2, 0] = 1.0  # batch 1 -> mixed 0, 1, 2
    x[1, 2:4, 1] = 1.0
    x[1, 4:, 2] = 1.0
    x[2, :, 0] = 1.0  # batch 2 -> all depth 0
    x[3, :, 2] = 1.0  # batch 3 -> all depth 2
    x = x + 0.05 * torch.randn_like(x)

    cos = torch.randn(B, S, 8)
    sin = torch.randn(B, S, 8)
    pos_ids = torch.arange(S).unsqueeze(0).expand(B, S)

    seen_batches = {}

    def stack_bat(h, r, ctx):
        seen_batches[r] = ctx.active_batches.tolist()
        assert ctx.position_embeddings[0].shape[:2] == h.shape[:2]
        assert ctx.position_ids.shape == h.shape[:2]
        return layer(h)

    x_ref = x.clone().requires_grad_(True)
    y_ref, _, _ = _naive_token_choice_loop(lambda h, r: layer(h), x_ref, router)

    x_bat = x.clone().requires_grad_(True)
    out = token_choice_loop_batched(
        stack_bat, x_bat, router, position_embeddings=(cos, sin), position_ids=pos_ids, backend="pytorch"
    )
    assert seen_batches[0] == [0, 1, 2, 3]
    assert seen_batches[1] == [1, 3]
    assert seen_batches[2] == [1, 3]
    torch.testing.assert_close(out.hidden_states, y_ref, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    out.hidden_states.backward(g)
    torch.testing.assert_close(x_bat.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

    # All depth 0 (rounds 1, 2 skipped)
    x0 = torch.zeros(2, 5, H)
    x0[:, :, 0] = 2.0
    rounds_run = []
    out0 = token_choice_loop_batched(lambda h, r, ctx: (rounds_run.append(r), layer(h))[1], x0, router, backend="pytorch")
    assert rounds_run == [0]
    y0_ref, _, _ = _naive_token_choice_loop(lambda h, r: layer(h), x0, router)
    torch.testing.assert_close(out0.hidden_states, y0_ref, atol=1e-5, rtol=1e-5)

    # S=1 single-token decode
    x1 = torch.randn(1, 1, H)
    out1 = token_choice_loop_batched(lambda h, r, ctx: layer(h), x1, router, backend="pytorch")
    y1_ref, _, _ = _naive_token_choice_loop(lambda h, r: layer(h), x1, router)
    torch.testing.assert_close(out1.hidden_states, y1_ref, atol=1e-5, rtol=1e-5)


def test_delta_moe_and_hier_delta_moe_recursion_block():
    torch.manual_seed(30)
    H, I, N = 32, 48, 3
    base, *experts = random_experts(H, I, N + 1, torch.float32, "cpu")
    dmoe = DeltaMoE.from_experts(base, experts, torch.randn(N + 1, H), top_k=2)
    blk = TokenChoiceRecursionBlock(dmoe, H, num_recursions=3, mode="flat")

    x = torch.randn(2, 10, H, requires_grad=True)
    out = blk(x)
    assert out.hidden_states.shape == (2, 10, H)
    loss = out.hidden_states.square().mean() + 0.1 * out.route.balancing_loss + 1e-4 * out.route.z_loss
    loss.backward()
    assert x.grad is not None and blk.router.net.weight.grad is not None and dmoe.router.weight.grad is not None

    # HierDeltaMoE
    base2, *ex2 = random_experts(H, I, 5, torch.float32, "cpu")
    rw = torch.randn(2 + 2 * 3, H)
    hmoe = HierDeltaMoE.from_experts(base2, [ex2[:2], ex2[2:4]], rw, [1, 1], top_k=1, group_top_k=1)
    hblk = TokenChoiceRecursionBlock(hmoe, H, num_recursions=3, mode="flat", router_func="sigmoid")
    x2 = torch.randn(2, 7, H, requires_grad=True)
    out2 = hblk(x2)
    assert out2.hidden_states.shape == (2, 7, H)
    (out2.hidden_states.sum() + out2.route.balancing_loss).backward()
    assert x2.grad is not None and hblk.router.net.weight.grad is not None


# --------------------------------------------------------------------------------------------- Qwen3.5 integration (CPU)


def _tiny_qwen35(with_moe: bool = True) -> Qwen3_5ForCausalLM:
    H, I, N = 32, 48, 3
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=H,
        intermediate_size=I,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        tie_word_embeddings=False,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
    )
    torch.manual_seed(0)
    m = Qwen3_5ForCausalLM(cfg).eval()
    if with_moe:
        for i in range(1, 3):
            g = torch.Generator().manual_seed(i)
            torch.manual_seed(i)
            base, *experts = random_experts(H, I, N + 1, torch.float32, "cpu")
            m.model.layers[i].mlp = DeltaMoE.from_experts(base, experts, torch.randn(N + 1, H, generator=g), top_k=2)
    return m


def test_qwen35_mor_cache_matches_full_forward():
    """Recursion-wise selective KV & linear-attention caching: generate(use_cache=True) matches full forward."""
    m = mor_token_choice_layers(_tiny_qwen35(), start=1, size=2, num_recursions=3, init_std=0.5, backend="pytorch").eval()
    x = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        out = m.generate(
            x,
            max_new_tokens=6,
            do_sample=False,
            min_new_tokens=6,
            return_dict_in_generate=True,
            output_logits=True,
            pad_token_id=0,
        )
        assert len(out.past_key_values.layers) == 4 + 2 * 2
        # Round-0 full_attention layer (slot 1) caches every token; deeper rounds cache <= round-0 tokens.
        len_r0 = out.past_key_values.layers[1].get_seq_length()
        len_r1 = out.past_key_values.layers[4].get_seq_length()
        len_r2 = out.past_key_values.layers[6].get_seq_length()
        assert len_r0 == 15  # 10 prompt + 5 cached decode steps (last generated token isn't fed back)
        assert 0 <= len_r2 <= len_r1 <= len_r0
        full = m(out.sequences).logits[0, 9:-1]
    torch.testing.assert_close(torch.cat(out.logits), full, atol=1e-4, rtol=1e-4)


def test_qwen35_mor_grad_checkpointing_matches_plain():
    m = mor_token_choice_layers(_tiny_qwen35(), start=1, size=2, num_recursions=3, init_std=0.5, backend="pytorch")
    m_ckpt = copy.deepcopy(m)
    m.train()
    m_ckpt.train()
    m_ckpt.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    x = torch.randint(0, 128, (2, 12))
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[1, 9:] = 0

    out1 = m(x, attention_mask=mask)
    loss1 = out1.logits.float().square().mean() + 0.1 * m.model.mor_aux + 1e-3 * m.model.mor_z_loss
    loss1.backward()

    out2 = m_ckpt(x, attention_mask=mask)
    loss2 = out2.logits.float().square().mean() + 0.1 * m_ckpt.model.mor_aux + 1e-3 * m_ckpt.model.mor_z_loss
    loss2.backward()

    torch.testing.assert_close(out2.logits, out1.logits, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(m.named_parameters(), m_ckpt.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None, n1
        else:
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-4, rtol=1e-4, msg=n1)


# --------------------------------------------------------------------------------------------- GPU Triton vs PyTorch


@pytest.mark.skipif(not GPU, reason="CUDA + Triton required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("router_func", ["softmax", "sigmoid"])
@pytest.mark.parametrize("balancing", ["loss", "loss_free", "none"])
@pytest.mark.parametrize("num_recursions", [1, 3, 5, 16, 33])
def test_triton_route_matches_pytorch(dtype, router_func, balancing, num_recursions):
    from shared_delta_moe.triton_kernels.mor import fused_token_choice_route

    torch.manual_seed(42)
    T = 513
    logits_base = torch.randn(T, num_recursions, device="cuda", dtype=dtype)
    bias = torch.randn(num_recursions, device="cuda", dtype=torch.float32) * 0.2 if balancing == "loss_free" else None
    mask = (torch.rand(T, device="cuda") > 0.15).to(torch.int64)
    alpha = 1.0 if router_func == "softmax" else 0.1
    compute_bal = balancing == "loss"

    l_pt = logits_base.clone().requires_grad_(True)
    d_pt, w_pt, c_pt, r_pt, b_pt, z_pt = token_choice_route_pytorch(
        l_pt,
        bias=bias,
        valid_mask=mask,
        temp=1.25,
        alpha=alpha,
        router_func=router_func,
        compute_bal=compute_bal,
        compute_z=True,
    )

    l_tr = logits_base.clone().requires_grad_(True)
    d_tr, w_tr, c_tr, r_tr, b_tr, z_tr = fused_token_choice_route(
        l_tr,
        bias=bias,
        valid_mask=mask,
        temp=1.25,
        alpha=alpha,
        router_func=router_func,
        compute_bal=compute_bal,
        compute_z=True,
    )

    assert torch.equal(d_tr, d_pt)
    assert torch.equal(c_tr, c_pt)
    atol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(w_tr, w_pt, atol=atol, rtol=atol)
    torch.testing.assert_close(r_tr, r_pt, atol=1e-5, rtol=1e-5)
    if compute_bal:
        torch.testing.assert_close(b_tr, b_pt, atol=atol, rtol=atol)
    torch.testing.assert_close(z_tr, z_pt, atol=atol, rtol=atol)

    gw = torch.randn_like(w_pt)
    loss_pt = (w_pt * gw).sum() + (0.3 * b_pt if b_pt is not None else 0.0) + 0.05 * z_pt
    loss_tr = (w_tr * gw).sum() + (0.3 * b_tr if b_tr is not None else 0.0) + 0.05 * z_tr
    loss_pt.backward()
    loss_tr.backward()
    grad_atol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(l_tr.grad, l_pt.grad, atol=grad_atol, rtol=grad_atol)


@pytest.mark.skipif(not GPU, reason="CUDA + Triton required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("gating", ["weighted", "unweighted"])
@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("H", [37, 256, 2048])
def test_triton_flat_loop_matches_pytorch(dtype, gating, residual, H):
    torch.manual_seed(100)
    B, S, N_r = 3, 67, 4
    layer = nn.Linear(H, H, device="cuda", dtype=dtype)
    router = TokenChoiceRouter(H, N_r, gating=gating, residual=residual, device="cuda", dtype=torch.float32)
    x_base = torch.randn(B, S, H, device="cuda", dtype=dtype)
    mask = torch.ones(B, S, device="cuda", dtype=torch.long)
    mask[1, 50:] = 0
    mask[2, 60:] = 0

    x_pt = x_base.clone().requires_grad_(True)
    r_pt, l_pt = copy.deepcopy(router), copy.deepcopy(layer)
    out_pt = token_choice_loop_flat(lambda h, r, ctx: l_pt(h), x_pt, r_pt, valid_mask=mask, backend="pytorch")

    x_tr = x_base.clone().requires_grad_(True)
    r_tr, l_tr = copy.deepcopy(router), copy.deepcopy(layer)
    out_tr = token_choice_loop_flat(lambda h, r, ctx: l_tr(h), x_tr, r_tr, valid_mask=mask, backend="triton")

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out_tr.hidden_states, out_pt.hidden_states, atol=atol, rtol=atol)
    assert torch.equal(out_tr.route.depths, out_pt.route.depths)

    g = torch.randn_like(x_base)
    loss_pt = (out_pt.hidden_states * g).sum() + 0.1 * out_pt.route.balancing_loss + 1e-3 * out_pt.route.z_loss
    loss_tr = (out_tr.hidden_states * g).sum() + 0.1 * out_tr.route.balancing_loss + 1e-3 * out_tr.route.z_loss
    loss_pt.backward()
    loss_tr.backward()

    grad_atol = 1e-3 if dtype == torch.float32 else 5e-2
    torch.testing.assert_close(x_tr.grad, x_pt.grad, atol=grad_atol, rtol=grad_atol)
    torch.testing.assert_close(r_tr.net.weight.grad, r_pt.net.weight.grad, atol=grad_atol, rtol=grad_atol)
    torch.testing.assert_close(l_tr.weight.grad, l_pt.weight.grad, atol=grad_atol, rtol=grad_atol)


@pytest.mark.skipif(not GPU, reason="CUDA + Triton required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("drop_empty", [True, False])
@pytest.mark.parametrize("broadcast_meta", [False, True])
def test_triton_batched_loop_matches_pytorch(dtype, drop_empty, broadcast_meta):
    torch.manual_seed(200)
    B, S, H, D, N_r = 4, 29, 128, 32, 3
    layer = nn.Linear(H, H, device="cuda", dtype=dtype)
    router = TokenChoiceRouter(H, N_r, device="cuda", dtype=torch.float32)

    # Make batch 0 all depth 0 to test empty-row dropping vs keeping!
    with torch.no_grad():
        router.net.weight.zero_()
        router.net.weight[0, 0] = 6.0
        router.net.weight[1, 1] = 6.0
        router.net.weight[2, 2] = 6.0
    x_base = torch.randn(B, S, H, device="cuda", dtype=dtype) * 0.2
    x_base[0, :, 0] = 2.0
    x_base[1, :10, 0] = 2.0
    x_base[1, 10:20, 1] = 2.0
    x_base[1, 20:, 2] = 2.0
    x_base[2, :, 1] = 2.0
    x_base[3, :, 2] = 2.0

    mb = 1 if broadcast_meta else B
    cos = torch.randn(mb, S, D, device="cuda", dtype=dtype)
    sin = torch.randn(mb, S, D, device="cuda", dtype=dtype)
    causal = torch.triu(torch.full((mb, 1, S, S), torch.finfo(dtype).min, device="cuda", dtype=dtype), diagonal=1)

    def make_stack(lin):
        def stack(h, r, ctx):
            c_r, s_r = ctx.position_embeddings
            # Mix RoPE & mask into output so any compaction mismatch shows up immediately
            scale = (c_r[..., 0] + s_r[..., 0]).unsqueeze(-1) * 0.05 + 1.0
            if ctx.attention_mask is not None and ctx.attention_mask.ndim == 4:
                # Verify no row in attention mask is all -inf (would cause SDPA NaN)
                assert torch.isfinite(ctx.attention_mask.max(dim=-1).values).all()
            return lin(h) * scale
        return stack

    x_pt = x_base.clone().requires_grad_(True)
    r_pt, l_pt = copy.deepcopy(router), copy.deepcopy(layer)
    out_pt = token_choice_loop_batched(
        make_stack(l_pt),
        x_pt,
        r_pt,
        attention_mask=causal,
        position_embeddings=(cos, sin),
        drop_empty_batches=drop_empty,
        backend="pytorch",
    )

    x_tr = x_base.clone().requires_grad_(True)
    r_tr, l_tr = copy.deepcopy(router), copy.deepcopy(layer)
    out_tr = token_choice_loop_batched(
        make_stack(l_tr),
        x_tr,
        r_tr,
        attention_mask=causal,
        position_embeddings=(cos, sin),
        drop_empty_batches=drop_empty,
        backend="triton",
    )

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out_tr.hidden_states, out_pt.hidden_states, atol=atol, rtol=atol)
    g = torch.randn_like(x_base)
    out_pt.hidden_states.backward(g)
    out_tr.hidden_states.backward(g)
    grad_atol = 1e-3 if dtype == torch.float32 else 5e-2
    torch.testing.assert_close(x_tr.grad, x_pt.grad, atol=grad_atol, rtol=grad_atol)
    torch.testing.assert_close(r_tr.net.weight.grad, r_pt.net.weight.grad, atol=grad_atol, rtol=grad_atol)


@pytest.mark.skipif(not GPU, reason="CUDA + Triton required")
def test_triton_retain_graph_and_checkpoint():
    """Verify _FusedStepDispatch works cleanly under retain_graph=True, autograd.grad, and outer checkpointing."""
    torch.manual_seed(300)
    H, N_r = 64, 3
    layer = nn.Linear(H, H, device="cuda")
    router = TokenChoiceRouter(H, N_r, device="cuda")
    x = torch.randn(2, 32, H, device="cuda", requires_grad=True)

    out = token_choice_loop_flat(lambda h, r, ctx: layer(h), x, router, backend="triton")
    loss = out.hidden_states.square().sum() + out.route.balancing_loss
    g1 = torch.autograd.grad(loss, [x, router.net.weight, layer.weight], retain_graph=True)
    g2 = torch.autograd.grad(loss, [x, router.net.weight, layer.weight])
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b)

    # Outer activation checkpointing wrapping the entire token_choice_loop_flat
    x_c = x.detach().clone().requires_grad_(True)
    r_c, l_c = copy.deepcopy(router), copy.deepcopy(layer)

    def run(inp):
        res = token_choice_loop_flat(lambda h, r, ctx: l_c(h), inp, r_c, backend="triton")
        return res.hidden_states, res.route.balancing_loss

    y_c, bal_c = checkpoint(run, x_c, use_reentrant=False)
    (y_c.square().sum() + bal_c).backward()
    torch.testing.assert_close(x_c.grad, g1[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(r_c.net.weight.grad, g1[1], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(l_c.weight.grad, g1[2], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not GPU, reason="CUDA + Triton required")
def test_qwen35_mor_triton_matches_pytorch_cuda():
    m_pt = mor_token_choice_layers(_tiny_qwen35(), start=1, size=2, num_recursions=3, init_std=0.5, backend="pytorch").cuda()
    m_tr = copy.deepcopy(m_pt)
    m_tr.model.config.mor = {**m_tr.model.config.mor, "backend": "triton"}
    m_pt.train()
    m_tr.train()

    x = torch.randint(0, 128, (2, 16), device="cuda")
    mask = torch.ones(2, 16, dtype=torch.long, device="cuda")
    mask[1, 12:] = 0

    o_pt = m_pt(x, attention_mask=mask)
    o_tr = m_tr(x, attention_mask=mask)
    torch.testing.assert_close(o_tr.logits, o_pt.logits, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(m_tr.model.mor_aux, m_pt.model.mor_aux, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m_tr.model.mor_z_loss, m_pt.model.mor_z_loss, atol=1e-5, rtol=1e-5)

    (o_pt.logits.square().mean() + 0.1 * m_pt.model.mor_aux + 1e-3 * m_pt.model.mor_z_loss).backward()
    (o_tr.logits.square().mean() + 0.1 * m_tr.model.mor_aux + 1e-3 * m_tr.model.mor_z_loss).backward()
    for (n1, p1), (n2, p2) in zip(m_pt.named_parameters(), m_tr.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None, n1
        else:
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-4, rtol=1e-4, msg=n1)


# --------------------------------------------------------------------------------------------- Round-1 regression tests


def test_balancing_loss_exact_values_and_sigmoid_redistribution():
    """Verify Switch balancing loss exact values and that sigmoid balancing redistributes load instead of collapsing."""
    torch.manual_seed(401)
    T, N_r = 32, 3
    logits = torch.randn(T, N_r, requires_grad=True)
    _, _, counts, ratio, bal_sm, _ = token_choice_route_pytorch(logits, router_func="softmax", alpha=1.0, compute_bal=True, compute_z=False)
    probs_sm = F.softmax(logits.float(), dim=-1)
    want_sm = N_r * (ratio.detach() * probs_sm.mean(0)).sum()
    torch.testing.assert_close(bal_sm, want_sm)

    # Sigmoid: normalized across depths so overloaded depth gets positive grad (pushed down), underloaded gets negative grad (pushed up)
    logits_sig = torch.tensor([[-1.0, -1.0, 2.0]] * 12 + [[2.0, -1.0, -1.0]] * 2, requires_grad=True)
    _, _, c_sig, r_sig, bal_sig, _ = token_choice_route_pytorch(logits_sig, router_func="sigmoid", alpha=0.1, compute_bal=True, compute_z=False)
    assert c_sig.tolist() == [2, 0, 12]
    assert bal_sig.item() > 1.0  # imbalanced > 1.0 (never collapses to 0)
    bal_sig.backward()
    # Depth 2 is overloaded (ratio=12/14 > 1/3) -> grad > 0; depth 1 is underloaded (ratio=0) -> grad < 0
    assert (logits_sig.grad[:, 2] > 0).all()
    assert (logits_sig.grad[:, 1] < 0).all()


@pytest.mark.parametrize("router_func", ["softmax", "sigmoid"])
def test_valid_mask_nan_isolation_and_zero_grad(router_func):
    torch.manual_seed(402)
    logits = torch.randn(12, 3)
    mask = torch.tensor([1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0])
    logits_nan = logits.clone()
    logits_nan[3, :] = float("nan")
    logits_nan[4, :] = float("-inf")
    logits_nan[11, :] = float("inf")
    logits_nan.requires_grad_(True)

    _, w, _, _, bal, zl = token_choice_route_pytorch(
        logits_nan, valid_mask=mask, router_func=router_func, compute_bal=True, compute_z=True
    )
    assert torch.isfinite(w).all() and torch.isfinite(bal) and torch.isfinite(zl)
    # Differentiate weights on valid tokens together with bal + zl (realistic training loss)
    (w[mask == 1].sum() + bal + zl).backward()
    assert torch.isfinite(logits_nan.grad).all()
    assert (logits_nan.grad[mask == 0] == 0).all()


def test_qwen35_mor_lazy_dynamic_cache():
    from transformers.models.qwen3_5.modeling_qwen3_5 import DynamicCache

    H, I = 32, 48
    cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=H, intermediate_size=I, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        tie_word_embeddings=False, layer_types=["full_attention"] * 4,
    )
    torch.manual_seed(0)
    m = mor_token_choice_layers(Qwen3_5ForCausalLM(cfg).eval(), start=1, size=2, num_recursions=3, init_std=0.5, backend="pytorch")
    x = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        full = m(x, use_cache=False).logits
        cache = DynamicCache()  # lazy, no config passed
        o1 = m(x[:, :5], past_key_values=cache, use_cache=True)
        o2 = m(x[:, 5:], past_key_values=o1.past_key_values, use_cache=True)
    torch.testing.assert_close(torch.cat([o1.logits, o2.logits], dim=1), full, atol=1e-4, rtol=1e-4)


def test_loss_free_bias_stays_fp32_under_bfloat16():
    router = TokenChoiceRouter(16, 3, balancing="loss_free", bias_update_rate=0.001).to(torch.bfloat16)
    assert router.router_bias is not None and router.router_bias.dtype == torch.float32
    router.router_bias.copy_(torch.tensor([0.5, 0.5, 0.5]))
    ratio = torch.tensor([0.0, 0.0, 1.0])
    for _ in range(100):
        router.update_bias(ratio)
    torch.testing.assert_close(router.router_bias, torch.tensor([0.6, 0.6, 0.4]), atol=1e-5, rtol=1e-5)


def test_force_max_depth_router_norm_eps_bias_and_batched_block():
    torch.manual_seed(403)
    B, S, H, N_r = 2, 7, 16, 3
    layer = nn.Linear(H, H)
    blk = TokenChoiceRecursionBlock(
        layer, H, N_r, mode="batched", router_norm_eps=1e-6, bias=True, router_func="sigmoid", balancing="loss"
    )
    x = torch.randn(B, S, H, requires_grad=True)
    out_max = blk(x, force_max_depth=True)
    assert (out_max.route.depths == N_r - 1).all()
    y_ref, _, _ = _naive_token_choice_loop(lambda h, r: layer(h), x, blk.router, force_max_depth=True)
    torch.testing.assert_close(out_max.hidden_states, y_ref, atol=1e-5, rtol=1e-5)


def test_edge_cases_empty_drop_empty_false_s1_and_cpu_checkpoint():
    torch.manual_seed(404)
    H, N_r = 16, 3
    layer = nn.Linear(H, H)
    router = TokenChoiceRouter(H, N_r)

    # Empty tensor (B=0 / S=0 / T=0)
    out_empty_flat = token_choice_loop_flat(lambda h, r, ctx: layer(h), torch.empty(0, H), router, backend="pytorch")
    assert out_empty_flat.hidden_states.shape == (0, H)
    out_empty_bat = token_choice_loop_batched(lambda h, r, ctx: layer(h), torch.empty(2, 0, H), router, backend="pytorch")
    assert out_empty_bat.hidden_states.shape == (2, 0, H)

    # drop_empty_batches=False with B_r=2, S_r=1 (row 0 empty, row 1 has 1 active token) -> ctx.attention_mask must not be None!
    with torch.no_grad():
        router.net.weight.zero_()
        router.net.weight[0, 0] = 5.0
        router.net.weight[1, 1] = 5.0
    x = torch.zeros(2, 4, H)
    x[0, :, 0] = 1.0  # all depth 0
    x[1, :3, 0] = 1.0
    x[1, 3, 1] = 1.0  # single token at depth 1
    seen_mask = {}

    def stack_chk(h, r, ctx):
        seen_mask[r] = ctx.attention_mask
        return layer(h)

    token_choice_loop_batched(stack_chk, x, router, drop_empty_batches=False, backend="pytorch")
    assert seen_mask[1] is not None and seen_mask[1].tolist() == [[0], [1]]

    # Broadcast (1, S) 2D attention mask with B > 1
    m2d = torch.ones(1, 4, dtype=torch.long)
    out_bcast = token_choice_loop_batched(lambda h, r, ctx: layer(h), x, router, attention_mask=m2d, backend="pytorch")
    assert out_bcast.hidden_states.shape == (2, 4, H)

    # cu_seqlens in flat mode
    seen_cu = {}
    out_cu = token_choice_loop_flat(
        lambda h, r, ctx: (seen_cu.setdefault(r, ctx.cu_seqlens.tolist()), layer(h))[1], x, router, backend="pytorch"
    )
    assert seen_cu[0] == [0, 4, 8] and seen_cu[1] == [0, 0, 1]

    # CPU outer checkpoint with ops.replay
    x_c = torch.randn(2, 6, H, requires_grad=True)
    y_ref = token_choice_loop_flat(lambda h, r, ctx: layer(h), x_c, router, backend="pytorch").hidden_states
    g_ref = torch.autograd.grad(y_ref.square().sum(), [x_c, router.net.weight, layer.weight])
    y_ck = checkpoint(
        lambda inp: token_choice_loop_flat(lambda h, r, ctx: layer(h), inp, router, backend="pytorch").hidden_states,
        x_c,
        use_reentrant=False,
    )
    g_ck = torch.autograd.grad(y_ck.square().sum(), [x_c, router.net.weight, layer.weight])
    for a, b in zip(g_ref, g_ck):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
def test_qwen35_mor_chunked_prefill_and_eager_causality(attn_impl):
    m = _tiny_qwen35()
    m.config._attn_implementation = attn_impl
    m = mor_token_choice_layers(m, start=1, size=2, num_recursions=3, init_std=0.5, backend="pytorch").eval()

    x = torch.randint(0, 128, (1, 12))
    with torch.no_grad():
        full = m(x, use_cache=False).logits
        # Chunked prefill (6 + 6 tokens) must match full 12-token forward under BOTH sdpa and eager!
        o1 = m(x[:, :6], use_cache=True)
        o2 = m(x[:, 6:], past_key_values=o1.past_key_values, use_cache=True)
        chunked = torch.cat([o1.logits, o2.logits], dim=1)
    torch.testing.assert_close(chunked, full, atol=1e-4, rtol=1e-4)

    # Strict causality under use_cache=True: changing last token must NOT affect positions 0..10
    x_alt = x.clone()
    x_alt[0, -1] = (x_alt[0, -1] + 1) % 128
    with torch.no_grad():
        y_a = m(x, use_cache=True).logits
        y_b = m(x_alt, use_cache=True).logits
    torch.testing.assert_close(y_a[:, :-1], y_b[:, :-1], atol=1e-5, rtol=1e-5)

    # B > 1 with explicit past_key_values (e.g. generate(B=2)) and num_recursions > 1 raises NotImplementedError
    with pytest.raises(NotImplementedError):
        m.generate(torch.randint(0, 128, (2, 6)), max_new_tokens=2, do_sample=False, pad_token_id=0)


def test_qwen35_alias_training_mode_sync():
    from shared_delta_moe.models.qwen3_5.looped import loop_layers

    # Test both mor_token_choice_layers and loop_layers with non-zero attention_dropout
    for kind in ("mor", "loop"):
        m = _tiny_qwen35(with_moe=False)
        m.config.attention_dropout = 0.5
        for lyr in m.model.layers:
            if hasattr(lyr, "self_attn"):
                lyr.self_attn.attention_dropout = 0.5
        m.train()  # created in train mode
        if kind == "mor":
            mor_token_choice_layers(m, start=1, size=2, num_recursions=3, init_std=0.5, backend="pytorch")
            aliases = m.model.__dict__["_mor_aliases"]
        else:
            loop_layers(m, start=1, size=2, repeats=3)
            aliases = m.model.__dict__["_loop_aliases"]
            with torch.no_grad():
                m.model.loop_update.up.weight.normal_(0, 0.3)

        m.eval()
        for r_layers in aliases:
            for al in r_layers:
                assert not al.training
                for attr in ("self_attn", "linear_attn"):
                    if attr in al._modules:
                        assert not al._modules[attr].training
        x = torch.randint(0, 128, (1, 10))
        torch.manual_seed(1)
        y1 = m(x).logits
        torch.manual_seed(2)
        y2 = m(x).logits
        torch.testing.assert_close(y1, y2)  # deterministic in eval()!

        m.train()
        for r_layers in aliases:
            for al in r_layers:
                assert al.training
                for attr in ("self_attn", "linear_attn"):
                    if attr in al._modules:
                        assert al._modules[attr].training


@pytest.mark.skipif(not GPU, reason="CUDA + Triton required")
def test_triton_route_validation_cpu_mask_and_loss_only_bwd():
    from shared_delta_moe.triton_kernels.mor import fused_token_choice_route

    torch.manual_seed(501)
    logits = torch.randn(32, 3, device="cuda", requires_grad=True)
    # Length mismatch must raise AssertionError instead of OOB GPU read
    with pytest.raises(AssertionError):
        fused_token_choice_route(logits, valid_mask=torch.ones(10, device="cuda"))
    with pytest.raises(AssertionError):
        fused_token_choice_route(logits, bias=torch.zeros(2, device="cuda"))

    # CPU valid_mask and CPU bias moved cleanly; grad_weights=None (only bal+z differentiated)
    mask_cpu = torch.ones(32, dtype=torch.bool)
    mask_cpu[25:] = False
    l_pt = logits.detach().clone().requires_grad_(True)
    l_tr = logits.detach().clone().requires_grad_(True)
    _, _, _, _, b_pt, z_pt = token_choice_route_pytorch(l_pt, valid_mask=mask_cpu, router_func="sigmoid", compute_bal=True, compute_z=True)
    _, _, _, _, b_tr, z_tr = fused_token_choice_route(l_tr, valid_mask=mask_cpu, router_func="sigmoid", compute_bal=True, compute_z=True)
    torch.testing.assert_close(b_tr, b_pt, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(z_tr, z_pt, atol=1e-5, rtol=1e-5)
    (b_pt + z_pt).backward()
    (b_tr + z_tr).backward()
    torch.testing.assert_close(l_tr.grad, l_pt.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not GPU, reason="CUDA + Triton required")
@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
def test_triton_standalone_step_dispatch_exact_grads(residual, weighted):
    from shared_delta_moe.triton_kernels.mor import fused_mor_step_dispatch

    torch.manual_seed(502)
    T, H = 12, 48
    # Rows 0,2,5,7 exit (next_pos=-1); rows 1,3,4,6 continue (next_pos=0..3); remaining rows untouched in final_in
    orig_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32, device="cuda")
    next_pos = torch.tensor([-1, 0, -1, 1, 2, -1, 3, -1], dtype=torch.int32, device="cuda")
    # Also test non-contiguous orig_idx/next_pos
    orig_nc = orig_idx.repeat_interleave(2)[::2]
    next_nc = next_pos.repeat_interleave(2)[::2]

    y = torch.randn(8, H, device="cuda", requires_grad=True)
    w = torch.rand(T, device="cuda", requires_grad=True)
    x_init = torch.randn(T, H, device="cuda", requires_grad=True)
    final_in = torch.randn(T, H, device="cuda", requires_grad=True)  # leaf with requires_grad=True!

    f_out, n_out = fused_mor_step_dispatch(
        y, w, x_init if residual else None, final_in, orig_nc, next_nc, 4, weighted=weighted, residual=residual
    )
    gf = torch.randn_like(f_out)
    gn = torch.randn_like(n_out)
    loss = (f_out * gf).sum() + (n_out * gn).sum()
    loss.backward()

    # Exact PyTorch reference
    y_r = y.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    xi_r = x_init.detach().clone().requires_grad_(True)
    fi_r = final_in.detach().clone().requires_grad_(True)
    ex = next_pos < 0
    co = next_pos >= 0
    ex_orig = orig_idx[ex].long()
    ex_val = y_r[ex] * w_r[ex_orig, None] if weighted else y_r[ex]
    if residual:
        ex_val = xi_r[ex_orig] + ex_val
    fo_r = fi_r.clone()
    fo_r[ex_orig] = ex_val
    no_r = y_r[co]
    ((fo_r * gf).sum() + (no_r * gn).sum()).backward()

    torch.testing.assert_close(f_out, fo_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(n_out, no_r, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y.grad, y_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(final_in.grad, fi_r.grad, atol=1e-5, rtol=1e-5)
    if residual:
        torch.testing.assert_close(x_init.grad, xi_r.grad, atol=1e-5, rtol=1e-5)
    else:
        assert x_init.grad is None
    if weighted:
        torch.testing.assert_close(w.grad, w_r.grad, atol=1e-4, rtol=1e-4)
    else:
        assert w.grad is None


@pytest.mark.skipif(not GPU, reason="CUDA + Triton required")
def test_triton_unweighted_no_spurious_grad_and_float64_mask():
    from shared_delta_moe.models.mor import _pack_4d_mask_pytorch
    from shared_delta_moe.triton_kernels.mor import fused_pack_4d_mask

    # Unweighted + residual=False + frozen x/stack -> hidden_states.requires_grad must be False (matching PyTorch)
    H = 32
    router = TokenChoiceRouter(H, 3, gating="unweighted", residual=False, device="cuda")
    x = torch.randn(2, 8, H, device="cuda")  # requires_grad=False
    out_pt = token_choice_loop_flat(lambda h, r, ctx: h * 2.0, x, router, backend="pytorch")
    out_tr = token_choice_loop_flat(lambda h, r, ctx: h * 2.0, x, router, backend="triton")
    assert not out_pt.hidden_states.requires_grad
    assert not out_tr.hidden_states.requires_grad

    # float64 and bool 4D mask packing exact match (finite finfo.min, not -inf!)
    gs = torch.tensor([[0, 2, -1], [1, 3, 4]], dtype=torch.int32, device="cuda")
    ab = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    for dt in (torch.float64, torch.bool):
        if dt == torch.bool:
            m4 = torch.tril(torch.ones((2, 1, 6, 6), dtype=torch.bool, device="cuda"))
        else:
            m4 = torch.triu(torch.full((2, 1, 6, 6), torch.finfo(dt).min, dtype=dt, device="cuda"), diagonal=1)
        got = fused_pack_4d_mask(m4, gs, ab)
        want = _pack_4d_mask_pytorch(m4, gs, ab)
        assert torch.equal(got, want)


def test_anchor_residual_zero_init_identity_and_grads() -> None:
    from shared_delta_moe.models.mor import TokenChoiceRouter, token_choice_loop_full_context

    torch.manual_seed(0)
    B, L, H = 2, 12, 32
    x = torch.randn(B, L, H)
    layer = nn.Sequential(nn.Linear(H, H), nn.SiLU(), nn.Linear(H, H))
    stack = lambda h, r: h + 0.1 * layer(h)

    r0 = TokenChoiceRouter(H, 3, alpha=3.0, anchor_residual=True, residual_scale_init=0.0)
    out0 = token_choice_loop_full_context(stack, x, r0, backend="pytorch")
    base_y = stack(x, 0)
    assert torch.allclose(out0.hidden_states, base_y, atol=1e-6)

    r1 = TokenChoiceRouter(H, 3, alpha=3.0, anchor_residual=True, residual_scale_init=0.02)
    out1 = token_choice_loop_full_context(stack, x, r1, backend="pytorch")
    loss = out1.hidden_states.pow(2).mean() + 0.05 * out1.route.balancing_loss
    loss.backward()
    assert r1.residual_scales is not None and r1.residual_scales.grad is not None
    assert r1.residual_scales.grad.abs().sum().item() > 0.0
    assert isinstance(r1.net, nn.Linear)
    assert r1.net.weight.grad is not None and r1.net.weight.grad.abs().sum().item() > 0.0
