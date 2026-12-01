"""Looped Qwen3.5 (models/qwen3_5/looped.py, models/looped.py) and per-expert LoRA (models/lora.py), on a tiny model,
fp32, CPU: at init the loop is the plain model; fixed routing reuses round 0's routing (== a hand-rolled loop);
generation with the per-round cache slots == the full forward; checkpointed gradients == plain ones; LoRA == a
reference MoE with LoRA experts."""

import copy
import sys

import pytest
import torch

sys.modules["fla"] = None  # CPU test: no flash-linear-attention Triton kernels
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: E402

from shared_delta_moe import DeltaMoE, GridDeltaMoE, mlp, random_experts  # noqa: E402
from shared_delta_moe.models.lora import add_expert_lora  # noqa: E402
from shared_delta_moe.models.qwen3_5.looped import loop_layers  # noqa: E402

H, I, N = 32, 48, 3
START, SIZE = 1, 2  # layers 1 (full attention) and 2 (linear attention)


def moe(seed: int) -> DeltaMoE:
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    base, *experts = random_experts(H, I, N + 1, torch.float32, "cpu")
    return DeltaMoE.from_experts(base, experts, torch.randn(N + 1, H, generator=g), top_k=2)


def tiny(lora: bool = False) -> Qwen3_5ForCausalLM:
    cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=H, intermediate_size=I, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, tie_word_embeddings=False,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
    )  # fmt: skip
    torch.manual_seed(0)
    m = Qwen3_5ForCausalLM(cfg).eval()
    for i in range(START, START + SIZE):
        m.model.layers[i].mlp = moe(i)
        if lora:
            add_expert_lora(m.model.layers[i].mlp, 4, 8)
    return m


def perturb(m: Qwen3_5ForCausalLM) -> None:
    torch.manual_seed(1)
    with torch.no_grad():
        m.model.loop_update.up.weight.normal_(0, 0.3)
        for n, p in m.named_parameters():
            if "lora_b" in n:
                p.normal_(0, 0.3)


@pytest.mark.parametrize("routing", ["fixed", "dynamic"])
def test_init_is_plain(routing):
    plain = tiny()
    looped = loop_layers(copy.deepcopy(plain), START, SIZE, 3, routing)
    x = torch.randint(0, 128, (2, 12))
    torch.testing.assert_close(looped(x).logits, plain(x).logits)  # feedback 0: every round repeats round 0
    perturb(looped)
    assert (looped(x).logits - plain(x).logits).abs().max() > 1e-3


def test_fixed_routing():
    m = loop_layers(tiny(), START, SIZE, 3, "fixed")
    perturb(m)
    calls = []
    for i in range(START, START + SIZE):
        m.model.layers[i].mlp.router.register_forward_hook(lambda mod, a, o: calls.append(mod))
    x = torch.randint(0, 128, (2, 12))
    got = m(x).logits
    assert len(calls) == SIZE  # the routers run in round 0 only

    # reference: the same model routing every round (dynamic), each block's topk replaced on the instance by one
    # that computes once and then returns that
    ref = copy.deepcopy(m)
    ref.model.config.loop = {**ref.model.config.loop, "routing": "dynamic"}
    for i in range(START, START + SIZE):
        b = ref.model.layers[i].mlp
        saved = []

        def topk(xx, router=None, b=b, saved=saved):
            if not saved:
                saved.append(DeltaMoE.topk(b, xx, router))
            return saved[0]

        b.topk = topk
    torch.testing.assert_close(got, ref(x).logits)
    torch.testing.assert_close(got, m(x).logits)  # and nothing left over between calls


def test_dynamic_routes_every_round():
    m = loop_layers(tiny(), START, SIZE, 3, "dynamic")
    calls = []
    for i in range(START, START + SIZE):
        m.model.layers[i].mlp.router.register_forward_hook(lambda mod, a, o: calls.append(mod))
    m(torch.randint(0, 128, (2, 12)))
    assert len(calls) == 3 * SIZE


@pytest.mark.parametrize("routing", ["fixed", "dynamic"])
def test_cache_matches_full_forward(routing):
    m = loop_layers(tiny(lora=True), START, SIZE, 3, routing)
    perturb(m)
    x = torch.randint(0, 128, (1, 10))
    with torch.no_grad():
        out = m.generate(x, max_new_tokens=6, do_sample=False, min_new_tokens=6, return_dict_in_generate=True,
                         output_logits=True, pad_token_id=0)  # fmt: skip
        assert len(out.past_key_values.layers) == 4 + 2 * SIZE
        full = m(out.sequences).logits[0, 9:-1]
    torch.testing.assert_close(torch.cat(out.logits), full, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("routing", ["fixed", "dynamic"])
def test_checkpoint_gradients(routing):
    m = loop_layers(tiny(lora=True), START, SIZE, 3, routing)
    perturb(m)
    m.train()
    x = torch.randint(0, 128, (2, 12))
    res = []
    for ckpt in (False, True):
        if ckpt:
            m.gradient_checkpointing_enable()
        m.zero_grad()
        loss = m(x, labels=x).loss + 0.01 * torch.stack(m.model.loop_aux).mean()
        expected_aux = SIZE * (1 if routing == "fixed" else 3)
        assert len(m.model.loop_aux) == expected_aux
        loss.backward()
        assert len(m.model.loop_aux) == expected_aux  # checkpoint recompute does not append again
        res.append((loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}))
    torch.testing.assert_close(res[0][0], res[1][0])
    assert res[0][1].keys() == res[1][1].keys()
    for k in ("model.loop_update.up.weight", "model.loop_update.update_logit", "model.layers.1.mlp.router.weight",
              "model.layers.2.mlp.lora_b_down"):  # fmt: skip
        assert k in res[0][1] and res[0][1][k].abs().sum() > 0, k
    for k in res[0][1]:
        torch.testing.assert_close(res[0][1][k], res[1][1][k], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("grid", [False, True])
def test_expert_lora(grid):
    m = moe(0)
    if grid:
        m = GridDeltaMoE.from_delta_moe(m, levels=4, group=16)
    x = torch.randn(20, H)
    with torch.no_grad():
        want0 = m(x)
    add_expert_lora(m, 4, 8)
    torch.testing.assert_close(m(x), want0)  # B = 0
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_b" in n:
                p.normal_(0, 0.3)
    got = m(x)
    idx, r = m.route(x)
    want = torch.zeros_like(x)
    for t in range(len(x)):
        for s in range(2):
            e = int(idx[t, s])
            g, u, d = m.weights(e)
            xt = x[t:t + 1]
            if e < 0:
                y = mlp(xt, g, u, d)
            else:
                lo = lambda p, v: v @ getattr(m, f"lora_a_{p}")[e].T @ getattr(m, f"lora_b_{p}")[e].T * 2  # noqa: E731
                hh = torch.nn.functional.silu(xt @ g.T + lo("gate", xt)) * (xt @ u.T + lo("up", xt))
                y = hh @ d.T + lo("down", hh)
            want[t] += r[t, s] * y[0]
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    got.sum().backward()
    assert m.lora_b_up.grad.abs().sum() > 0 and m.router.weight.grad.abs().sum() > 0


def test_checkpoint_retain_graph_and_nested_keep_routing():
    from shared_delta_moe.models.looped import keep_routing, loop, loopable

    m = loop_layers(tiny(lora=True), START, SIZE, 3, "fixed")
    perturb(m)
    m.train()
    m.gradient_checkpointing_enable()
    x = torch.randint(0, 128, (2, 10))
    loss = m(x, labels=x).loss + 0.01 * torch.stack(m.model.loop_aux).mean()
    loss.backward(retain_graph=True)
    assert len(m.model.loop_aux) == SIZE
    loss.backward()
    assert len(m.model.loop_aux) == SIZE

    # Nested keep_routing preserves outer recompute=True.
    b = loopable(moe(0))
    aux: list[torch.Tensor] = []

    def stack(h: torch.Tensor, r: int) -> torch.Tensor:
        def outer(z: torch.Tensor) -> torch.Tensor:
            return keep_routing(lambda u: b(u), [b])(z)
        return torch.utils.checkpoint.checkpoint(keep_routing(outer, [b]), h, use_reentrant=False)

    inp = torch.randn(6, H, requires_grad=True)
    y = loop(stack, inp, None, 1, [b], "fixed", aux)
    assert len(aux) == 1
    (y.sum() + aux[0]).backward()
    assert len(aux) == 1


def test_balance_loss_valid_mask():
    from shared_delta_moe.models.looped import balance_loss

    # Direct balance_loss masking: left/right padding, bool mask, packed doc-ID mask, and router gradient parity.
    b = moe(0)
    x_real = torch.randn(6, H)
    b.zero_grad()
    idx_real, _ = b.topk(x_real)
    want = balance_loss(b, x_real, idx_real)
    want.backward()
    want_grad = b.router.weight.grad.clone()

    pad = torch.randn(4, H) * 50.0
    for xs, mask in [
        (torch.cat([x_real, pad], dim=0), torch.tensor([1] * 6 + [0] * 4)),
        (torch.cat([pad, x_real], dim=0), torch.tensor([0] * 4 + [1] * 6)),
        (torch.cat([x_real, pad], dim=0), torch.tensor([True] * 6 + [False] * 4)),
        (torch.cat([x_real, pad], dim=0), torch.tensor([1, 1, 2, 2, 3, 3, 0, 0, 0, 0])),
    ]:
        b.zero_grad()
        idx, _ = b.topk(xs)
        got = balance_loss(b, xs, idx, valid_mask=mask)
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
        got.backward()
        torch.testing.assert_close(b.router.weight.grad, want_grad, atol=1e-5, rtol=1e-5)

    # All-zero mask: finite 0 loss and finite zero gradient.
    b.zero_grad()
    idx0, _ = b.topk(pad)
    zloss = balance_loss(b, pad, idx0, valid_mask=torch.zeros(4, dtype=torch.long))
    assert zloss.item() == 0.0 and torch.isfinite(zloss)
    zloss.backward()
    assert torch.isfinite(b.router.weight.grad).all() and b.router.weight.grad.abs().sum() == 0

    # End-to-end through LoopedQwen3_5TextModel with right-padding attention_mask and checkpointing.
    m = loop_layers(tiny(lora=True), START, SIZE, 3, "fixed")
    perturb(m)
    m.train()
    m.gradient_checkpointing_enable()
    x1 = torch.randint(1, 128, (1, 8))
    out1 = m(x1)
    aux_unpadded = torch.stack(m.model.loop_aux).detach().clone()
    (out1.logits.sum() + torch.stack(m.model.loop_aux).mean()).backward()
    g1 = m.model.layers[START].mlp.router.weight.grad.clone()

    m.zero_grad()
    x2 = torch.cat([x1, torch.zeros((1, 4), dtype=torch.long)], dim=1)
    mask2 = torch.tensor([[1] * 8 + [0] * 4], dtype=torch.long)
    out2 = m(x2, attention_mask=mask2)
    aux_padded = torch.stack(m.model.loop_aux).detach().clone()
    torch.testing.assert_close(aux_padded, aux_unpadded, atol=1e-5, rtol=1e-5)
    (out2.logits[:, :8].sum() + torch.stack(m.model.loop_aux).mean()).backward()
    assert len(m.model.loop_aux) == SIZE
    torch.testing.assert_close(m.model.layers[START].mlp.router.weight.grad, g1, atol=1e-4, rtol=1e-4)


def test_router_norm_eps():
    from shared_delta_moe import HierDeltaMoE
    from shared_delta_moe.models.looped import balance_loss

    eps = 1e-6
    b_norm = moe(0)
    b_raw = copy.deepcopy(b_norm)
    b_norm.router_norm_eps = eps

    x0 = torch.randn(12, H) * 7.0
    x_n = x0.clone().requires_grad_()
    x_r = x0.clone().requires_grad_()
    x_unit = (x_r.float() * torch.rsqrt(x_r.float().square().mean(-1, keepdim=True) + eps)).to(x_r.dtype)

    idx_n, w_n = b_norm.topk(x_n)
    idx_r, w_r = b_raw.topk(x_unit)
    assert torch.equal(idx_n, idx_r)
    torch.testing.assert_close(w_n, w_r, atol=1e-6, rtol=1e-6)

    aux_n = balance_loss(b_norm, x_n, idx_n)
    aux_r = balance_loss(b_raw, x_unit, idx_r)
    torch.testing.assert_close(aux_n, aux_r, atol=1e-6, rtol=1e-6)
    (w_n.sum() + aux_n).backward()
    (w_r.sum() + aux_r).backward()
    torch.testing.assert_close(x_n.grad, x_r.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b_norm.router.weight.grad, b_raw.router.weight.grad, atol=1e-5, rtol=1e-5)

    # All-zero token stays finite (both forward and backward), and bf16 x + fp32 router works.
    xz = torch.zeros(4, H, requires_grad=True)
    _, wz = b_norm.topk(xz)
    assert torch.isfinite(wz).all()
    wz.sum().backward()
    assert torch.isfinite(xz.grad).all()

    b_bf16 = copy.deepcopy(b_norm).to(torch.bfloat16)
    b_bf16.router.float()
    _, w_bf16 = b_bf16.topk(x0.to(torch.bfloat16))
    assert torch.isfinite(w_bf16).all()

    # Preserved by GridDeltaMoE.from_delta_moe and to_moe()
    g_norm = GridDeltaMoE.from_delta_moe(b_norm, levels=4, group=16)
    assert g_norm.router_norm_eps == eps
    assert torch.equal(g_norm.topk(x0)[0], idx_n)
    plain = b_norm.to_moe()
    assert plain.router_norm_eps == eps
    torch.testing.assert_close(plain(x0), b_norm(x0), atol=1e-5, rtol=1e-5)

    # HierDeltaMoE and HierMoE use the same _router_input helper and preserve router_norm_eps
    torch.manual_seed(2)
    hm_norm = HierDeltaMoE(H, I, [2, 1], [1, 0], top_k=1, group_top_k=1, dtype=torch.float32)
    for p in hm_norm.parameters():
        torch.nn.init.normal_(p, std=0.1)
    hm_raw = copy.deepcopy(hm_norm)
    hm_norm.router_norm_eps = eps
    hi_n, hw_n = hm_norm.topk(x0)
    hi_r, hw_r = hm_raw.topk(x_unit.detach())
    assert torch.equal(hi_n, hi_r)
    torch.testing.assert_close(hw_n, hw_r, atol=1e-6, rtol=1e-6)
    hplain = hm_norm.to_moe()
    assert hplain.router_norm_eps == eps
    torch.testing.assert_close(hplain(x0), hm_norm(x0), atol=1e-5, rtol=1e-5)
