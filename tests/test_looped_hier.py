"""Looped HierDeltaMoE (fixed / fixed_group / dynamic), hier_balance_loss, router_kl_anchor_loss,
and fold_expert_lora on tiny Qwen3.5 (fp32, CPU)."""

import copy
import sys

import pytest
import torch

sys.modules["fla"] = None  # CPU test: no flash-linear-attention Triton kernels
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM  # noqa: E402

from shared_delta_moe import HierDeltaMoE, random_experts  # noqa: E402
from shared_delta_moe.models.looped import (  # noqa: E402
    clear_router_anchor,
    hier_balance_loss,
    router_kl_anchor_loss,
    set_router_anchor,
)
from shared_delta_moe.models.lora import _ExpertLoRA, add_expert_lora, fold_expert_lora  # noqa: E402
from shared_delta_moe.models.qwen3_5.looped import loop_layers  # noqa: E402

H, I = 32, 48
GROUP_SIZES = [2, 2, 2]
GROUP_ZEROS = [1, 1, 1]
START, SIZE = 1, 2  # layers 1 (full_attention) and 2 (linear_attention)


def hier_moe(seed: int, group_top_k: int | None = 1, top_k: int = 1) -> HierDeltaMoE:
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    n_delta = sum(GROUP_SIZES)
    base, *experts = random_experts(H, I, n_delta + 1, torch.float32, "cpu")
    groups, off = [], 0
    for sz in GROUP_SIZES:
        groups.append(experts[off : off + sz])
        off += sz
    n_rows = len(GROUP_SIZES) + sum(e + z for e, z in zip(GROUP_SIZES, GROUP_ZEROS))
    rw = torch.randn(n_rows, H, generator=g)
    return HierDeltaMoE.from_experts(base, groups, rw, GROUP_ZEROS, top_k=top_k, group_top_k=group_top_k)


def tiny_hier(lora: bool = False, group_top_k: int | None = 1, top_k: int = 1) -> Qwen3_5ForCausalLM:
    cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=H, intermediate_size=I, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, tie_word_embeddings=False,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
    )  # fmt: skip
    torch.manual_seed(0)
    m = Qwen3_5ForCausalLM(cfg).eval()
    for i in range(4):
        m.model.layers[i].mlp = hier_moe(i, group_top_k=group_top_k, top_k=top_k)
        if lora and START <= i < START + SIZE:
            add_expert_lora(m.model.layers[i].mlp, 4, 8)
    return m


def perturb(m: Qwen3_5ForCausalLM) -> None:
    torch.manual_seed(7)
    with torch.no_grad():
        m.model.loop_update.up.weight.normal_(0, 0.3)
        for n, p in m.named_parameters():
            if "lora_b" in n:
                p.normal_(0, 0.3)


@pytest.mark.parametrize("routing", ["fixed", "fixed_group", "dynamic"])
def test_hier_init_is_plain(routing):
    plain = tiny_hier()
    looped = loop_layers(copy.deepcopy(plain), START, SIZE, 3, routing)
    x = torch.randint(0, 128, (2, 10))
    torch.testing.assert_close(looped(x).logits, plain(x).logits, atol=1e-5, rtol=1e-5)
    perturb(looped)
    assert (looped(x).logits - plain(x).logits).abs().max() > 1e-3


def test_fixed_group_matches_reference():
    m = loop_layers(tiny_hier(group_top_k=2, top_k=1), START, SIZE, 3, "fixed_group")
    perturb(m)
    x = torch.randint(0, 128, (2, 10))
    got = m(x).logits

    # Reference: dynamic loop where each block captures round-0 outer groups (gi, hg) and passes them to topk_with_groups.
    ref = copy.deepcopy(m)
    ref.model.config.loop = {**ref.model.config.loop, "routing": "dynamic"}
    for i in range(START, START + SIZE):
        b = ref.model.layers[i].mlp
        saved = []

        def topk(xx, router=None, b=b, saved=saved):
            if not saved:
                idx, w, grp = HierDeltaMoE.topk_with_groups(b, xx, router)
                saved.append(grp)
                return idx, w
            idx, w, _ = HierDeltaMoE.topk_with_groups(b, xx, router, fixed_groups=saved[0])
            return idx, w

        b.topk = topk
    torch.testing.assert_close(got, ref(x).logits, atol=1e-5, rtol=1e-5)
    # No leftover state between forward calls
    torch.testing.assert_close(got, m(x).logits, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("routing", ["fixed", "fixed_group", "dynamic"])
def test_hier_cache_matches_full_forward(routing):
    m = loop_layers(tiny_hier(lora=True, group_top_k=1, top_k=2), START, SIZE, 3, routing)
    perturb(m)
    x = torch.randint(0, 128, (1, 8))
    with torch.no_grad():
        out = m.generate(
            x, max_new_tokens=5, do_sample=False, min_new_tokens=5,
            return_dict_in_generate=True, output_logits=True, pad_token_id=0,
        )
        assert len(out.past_key_values.layers) == 4 + 2 * SIZE
        full = m(out.sequences).logits[0, 7:-1]
    torch.testing.assert_close(torch.cat(out.logits), full, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("routing", ["fixed", "fixed_group", "dynamic"])
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_hier_checkpoint_grad_parity(routing, use_reentrant):
    m1 = loop_layers(tiny_hier(lora=True, group_top_k=2, top_k=1), START, SIZE, 3, routing)
    perturb(m1)
    set_router_anchor(m1)
    with torch.no_grad():
        for i in range(START, START + SIZE):
            m1.model.layers[i].mlp.router.weight.add_(0.05)

    m2 = copy.deepcopy(m1)
    m1.train()
    m2.train()
    m2.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})

    x = torch.randint(1, 128, (2, 8))
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

    out1 = m1(x, attention_mask=mask)
    loss1 = out1.logits.sum() + torch.stack(m1.model.loop_aux).mean() + torch.stack(m1.model.loop_kl).mean()
    loss1.backward()

    out2 = m2(x, attention_mask=mask)
    loss2 = out2.logits.sum() + torch.stack(m2.model.loop_aux).mean() + torch.stack(m2.model.loop_kl).mean()
    loss2.backward()

    expected_len = SIZE if routing == "fixed" else 3 * SIZE
    assert len(m1.model.loop_aux) == expected_len
    assert len(m2.model.loop_aux) == expected_len
    assert len(m1.model.loop_kl) == expected_len
    assert len(m2.model.loop_kl) == expected_len

    torch.testing.assert_close(out2.logits, out1.logits, atol=1e-5, rtol=1e-5)
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is not None or p2.grad is not None:
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-3, rtol=1e-3, msg=f"grad mismatch on {n}")


def test_hier_balance_and_kl_masking():
    b = hier_moe(3, group_top_k=1, top_k=1)
    x_real = torch.randn(6, H)
    pad = torch.randn(4, H) * 50.0
    xs = torch.cat([x_real, pad], dim=0)
    mask = torch.tensor([1] * 6 + [0] * 4)

    torch.testing.assert_close(hier_balance_loss(b, xs, mask), hier_balance_loss(b, x_real), atol=1e-5, rtol=1e-5)

    ref_w = b.router.weight.detach().clone()
    assert router_kl_anchor_loss(b, x_real, ref_w).item() == pytest.approx(0.0, abs=1e-6)

    with torch.no_grad():
        b.router.weight.add_(0.2 * torch.randn_like(b.router.weight))
    kl_real = router_kl_anchor_loss(b, x_real, ref_w)
    kl_pad = router_kl_anchor_loss(b, xs, ref_w, valid_mask=mask)
    assert kl_real.item() > 1e-4
    torch.testing.assert_close(kl_pad, kl_real, atol=1e-5, rtol=1e-5)

    # All-zero mask stays finite and zero
    z_bal = hier_balance_loss(b, pad, valid_mask=torch.zeros(4, dtype=torch.long))
    z_kl = router_kl_anchor_loss(b, pad, ref_w, valid_mask=torch.zeros(4, dtype=torch.long))
    assert z_bal.item() == 0.0 and z_kl.item() == 0.0

    # set_router_anchor is non-persistent and clear_router_anchor removes it
    m = tiny_hier()
    assert set_router_anchor(m) == 4
    assert not any("_router_anchor" in k for k in m.state_dict())
    clear_router_anchor(m)
    assert all(getattr(m.model.layers[i].mlp, "_router_anchor", None) is None for i in range(4))


def test_fold_expert_lora_parity():
    m = loop_layers(tiny_hier(lora=True, group_top_k=1, top_k=2), START, SIZE, 3, "fixed_group")
    perturb(m)
    x = torch.randint(0, 128, (2, 10))
    with torch.no_grad():
        before = m(x).logits

    for i in range(START, START + SIZE):
        blk = m.model.layers[i].mlp
        assert isinstance(blk, _ExpertLoRA)
        fold_expert_lora(blk)
        assert not isinstance(blk, _ExpertLoRA)
        assert isinstance(blk, HierDeltaMoE)
        assert not any("lora_" in k for k in blk.state_dict())

    with torch.no_grad():
        after = m(x).logits
    torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("routing", ["fixed", "fixed_group", "dynamic"])
def test_vllm_loop_alias_mlp_matches_hf_loop(routing):
    from shared_delta_moe.models.looped import loop, loopable
    from shared_delta_moe.vllm_plugin import _LoopAliasMLP, _VllmBlock

    class DummyVllmHier(_VllmBlock, HierDeltaMoE):
        def __init__(self, src: HierDeltaMoE):
            nn.Module.__init__(self)
            self.__dict__.update(src.__dict__)
            self._parameters = src._parameters
            self._buffers = src._buffers
            self._modules = src._modules
            self.tp = 1

        def _run_kernel(self, x, idx, r, shape):
            # Reference materialised forward using idx, r (no CUDA/Triton needed on CPU)
            out = torch.zeros_like(x)
            for e in idx.unique().tolist():
                rows, slots = (idx == e).nonzero(as_tuple=True)
                g, u, d = (self.gate, self.up, self.down) if e == self.n_delta else self.weights(e)
                from shared_delta_moe.models.moe import mlp as run_mlp
                y = run_mlp(x[rows], g, u, d)
                out = out.index_add(0, rows, (r[rows, slots, None] * y).to(out.dtype))
            return out.view(shape)

    from torch import nn
    from shared_delta_moe.models.looped import LoopUpdate

    torch.manual_seed(11)
    src = hier_moe(5, group_top_k=2, top_k=1)
    hf_blk = loopable(copy.deepcopy(src))
    vllm_blk = DummyVllmHier(copy.deepcopy(src))
    vllm_blk._loop_mode = routing
    T = 10
    if routing == "fixed":
        vllm_blk.register_buffer("_loop_idx", torch.zeros(32, vllm_blk.top_k, dtype=torch.long), persistent=False)
        vllm_blk.register_buffer("_loop_r", torch.zeros(32, vllm_blk.top_k, dtype=torch.float32), persistent=False)
    elif routing == "fixed_group":
        vllm_blk.register_buffer("_loop_gi", torch.zeros(32, 2, dtype=torch.long), persistent=False)
        vllm_blk.register_buffer("_loop_hg", torch.zeros(32, 2, dtype=torch.float32), persistent=False)
    alias_mlp = _LoopAliasMLP(vllm_blk, routing)

    upd = LoopUpdate(H, 8, 1e-6, 0.2)
    with torch.no_grad():
        upd.up.weight.normal_(0, 0.3)

    x = torch.randn(T, H)
    with torch.no_grad():
        want = loop(lambda h, r: h + hf_blk(h), x, upd, 3, [hf_blk], routing=routing)
        h = x + vllm_blk(x)
        for _ in range(1, 3):
            inp = x + upd.feedback(h)
            h = upd.blend(h, inp + alias_mlp(inp))
    torch.testing.assert_close(h, want, atol=1e-5, rtol=1e-5)


def test_uneven_groups_extreme_logits_and_dense_groups():
    """Uneven group widths with extreme logit gaps never pick padded columns; group_top_k=None works cleanly."""
    torch.manual_seed(13)
    base, *experts = random_experts(H, I, 4, torch.float32, "cpu")
    # Group 0 has width 3 (2 delta + 1 zero), Group 1 has width 1 (1 delta + 0 zero, 2 padded cols!)
    rw = torch.zeros(2 + 3 + 1, H)
    hm = HierDeltaMoE.from_experts(base, [experts[:2], [experts[2]]], rw, [1, 0], top_k=1, group_top_k=None)
    x = torch.randn(8, H)
    # Force huge negative logit on group 1 valid expert so softmax underflows to 0.0 if naively topk-ed
    with torch.no_grad():
        hm.router.weight.zero_()
        hm.router.weight[2 + 3].fill_(-1e4)  # group 1 expert 0
        x[:, 0] = 1.0
    idx, w, (gi, hg) = hm.topk_with_groups(x)
    idx2, w2, _ = hm.topk_with_groups(x, fixed_groups=(gi, hg))
    assert torch.equal(idx, idx2)
    # Group 1 slot (col 1) must pick delta index 2 (NOT n_delta=3 from padded col)
    assert (idx2[:, 1] == 2).all()

    # True softmax underflow case: Group 0 has width 3 (2 delta + 1 zero), Group 1 has width 2 (2 delta + 0 zero,
    # 1 padded col), top_k=2 with logits [-1e4, +1e4] on Group 1 so col 0 softmax underflows to 0.0 == padded col.
    base2, *exps2 = random_experts(H, I, 5, torch.float32, "cpu")
    hm2 = HierDeltaMoE.from_experts(
        base2, [exps2[:2], exps2[2:4]], torch.zeros(2 + 3 + 2, H), [1, 0], top_k=2, group_top_k=None
    )
    with torch.no_grad():
        hm2.router.weight.zero_()
        hm2.router.weight[2 + 3].fill_(-1e4)  # Group 1 expert 0 -> underflows softmax to 0.0
        hm2.router.weight[2 + 4].fill_(+1e4)  # Group 1 expert 1 -> softmax = 1.0
    _, _, grp2 = hm2.topk_with_groups(x)
    idx_u, _, _ = hm2.topk_with_groups(x, fixed_groups=grp2)
    # Group 1 slots (cols 2, 3) must be {2, 3} (both valid deltas, NEVER n_delta=4 from the padded col!)
    assert (idx_u[:, 2:] < hm2.n_delta).all()

    # Dense groups (group_top_k=None) end-to-end under fixed_group + hier_balance_loss + router_kl_anchor_loss
    m = loop_layers(tiny_hier(lora=True, group_top_k=None, top_k=1), START, SIZE, 3, "fixed_group")
    perturb(m)
    set_router_anchor(m)
    m.train()
    out = m(torch.randint(1, 128, (2, 6)))
    assert len(m.model.loop_aux) == 3 * SIZE
    assert len(m.model.loop_kl) == 3 * SIZE
    (out.logits.sum() + torch.stack(m.model.loop_aux).mean() + torch.stack(m.model.loop_kl).mean()).backward()
    # When no router anchor is set, loop_kl is None (not empty list)
    clear_router_anchor(m)
    m(torch.randint(1, 128, (1, 4)))
    assert m.model.loop_kl is None


def test_fold_expert_lora_both_orders_and_plain():
    from shared_delta_moe.models.looped import _LoopRouting, loopable

    x = torch.randn(6, H)
    # Order 1: add_expert_lora then loopable
    b1 = hier_moe(9, group_top_k=1, top_k=2)
    add_expert_lora(b1, 4, 8)
    with torch.no_grad():
        for p in ("gate", "up", "down"):
            getattr(b1, f"lora_b_{p}").normal_(0, 0.2)
    loopable(b1)
    y1 = b1(x).detach()
    fold_expert_lora(b1)
    assert isinstance(b1, _LoopRouting) and not isinstance(b1, _ExpertLoRA)
    torch.testing.assert_close(b1(x), y1, atol=1e-4, rtol=1e-4)

    # Order 2: loopable then add_expert_lora
    b2 = hier_moe(10, group_top_k=1, top_k=2)
    loopable(b2)
    add_expert_lora(b2, 4, 8)
    with torch.no_grad():
        for p in ("gate", "up", "down"):
            getattr(b2, f"lora_b_{p}").normal_(0, 0.2)
    y2 = b2(x).detach()
    fold_expert_lora(b2)
    assert isinstance(b2, _LoopRouting) and not isinstance(b2, _ExpertLoRA)
    torch.testing.assert_close(b2(x), y2, atol=1e-4, rtol=1e-4)

    # Plain HierDeltaMoE (no loopable)
    b3 = hier_moe(11, group_top_k=1, top_k=2)
    add_expert_lora(b3, 4, 8)
    with torch.no_grad():
        for p in ("gate", "up", "down"):
            getattr(b3, f"lora_b_{p}").normal_(0, 0.2)
    y3 = b3(x).detach()
    fold_expert_lora(b3)
    assert type(b3) is HierDeltaMoE
    torch.testing.assert_close(b3(x), y3, atol=1e-4, rtol=1e-4)


def test_3d_loss_inputs_bf16_force_and_pure_logits_checkpoint():
    b = hier_moe(12, group_top_k=1, top_k=1)
    b.router_norm_eps = 1e-6
    x3 = torch.randn(2, 5, H)
    mask2 = torch.tensor([[1, 1, 1, 2, 0], [1, 1, 0, 0, 0]])
    torch.testing.assert_close(
        hier_balance_loss(b, x3, mask2),
        hier_balance_loss(b, x3.reshape(-1, H), mask2.reshape(-1)),
    )
    ref = b.router.weight.detach().clone() + 0.1
    torch.testing.assert_close(
        router_kl_anchor_loss(b, x3, ref, mask2),
        router_kl_anchor_loss(b, x3.reshape(-1, H), ref, mask2.reshape(-1)),
    )

    # bf16 x + fp32 router + force under fixed_group
    b_bf = copy.deepcopy(b).to(torch.bfloat16)
    b_bf.router.float()
    b_bf.force = [1, 0]
    idx, w, grp = b_bf.topk_with_groups(x3.reshape(-1, H).to(torch.bfloat16))
    idx2, w2, _ = b_bf.topk_with_groups(x3.reshape(-1, H).to(torch.bfloat16), fixed_groups=grp)
    assert torch.equal(idx, idx2) and torch.equal(w, w2)

    # Checkpoint grad parity with logits-only loss (no aux/kl) to confirm hg flows from rounds > 0 to round 0
    m1 = loop_layers(tiny_hier(lora=True, group_top_k=2, top_k=1), START, SIZE, 3, "fixed_group")
    perturb(m1)
    m2 = copy.deepcopy(m1)
    m1.train()
    m2.train()
    m2.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    inp = torch.randint(1, 128, (2, 6))
    m1(inp).logits.sum().backward()
    m2(inp).logits.sum().backward()
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is not None or p2.grad is not None:
            torch.testing.assert_close(p2.grad, p1.grad, atol=1e-3, rtol=1e-3, msg=f"logits-only grad mismatch {n}")


@pytest.mark.parametrize("routing", ["fixed", "fixed_group", "dynamic"])
def test_vllm_setup_and_run_loop_with_inplace_residual(routing, monkeypatch):
    """Test real _setup_vllm_loop + _run_vllm_loop with stub decoder layers whose fused RMSNorm mutates residual
    in place, verifying: zero clobbering of round-0 _modules / named_parameters, distinct cache slots per round
    in static_forward_context, and exact numerical parity with HF loop()."""
    import types
    from torch import nn
    from shared_delta_moe.models.looped import loop, loopable
    from shared_delta_moe.models.moe import mlp as run_mlp
    from shared_delta_moe.vllm_plugin import _LoopAliasMLP, _VllmBlock, _run_vllm_loop, _setup_vllm_loop

    static_ctx: dict[str, object] = {}

    class StubAttention(nn.Module):
        def __init__(self, num_heads, head_dim, scaling, num_kv_heads, cache_config, quant_config, prefix="", **kw):
            super().__init__()
            self.prefix = prefix
            static_ctx[prefix] = self

        def forward(self, x):
            return x * 0.25

    class StubSelfAttn(nn.Module):
        def __init__(self, prefix):
            super().__init__()
            self.num_heads, self.head_dim, self.scaling, self.num_kv_heads = 4, 8, 0.25, 2
            self.proj = nn.Linear(H, H, bias=False)
            self.attn = StubAttention(4, 8, 0.25, 2, None, None, prefix=f"{prefix}.self_attn.attn")

        def forward(self, x):
            return self.attn(self.proj(x))

    class StubGDN(nn.Module):
        def __init__(self, prefix):
            super().__init__()
            self.prefix = prefix
            self.layer_idx = 0
            self.kv_cache = [torch.tensor([]), torch.tensor([])]
            self.proj = nn.Linear(H, H, bias=False)
            static_ctx[prefix] = self

        def forward(self, x):
            return self.proj(x) * 0.5

    class StubVllmHier(_VllmBlock, HierDeltaMoE):
        def __init__(self, src: HierDeltaMoE):
            nn.Module.__init__(self)
            self.__dict__.update(src.__dict__)
            self._parameters = src._parameters
            self._buffers = src._buffers
            self._modules = src._modules
            self.tp = 1

        def _run_kernel(self, x, idx, r, shape):
            out = torch.zeros_like(x)
            for e in idx.unique().tolist():
                rows, slots = (idx == e).nonzero(as_tuple=True)
                g, u, d = (self.gate, self.up, self.down) if e == self.n_delta else self.weights(e)
                y = run_mlp(x[rows], g, u, d)
                out = out.index_add(0, rows, (r[rows, slots, None] * y).to(out.dtype))
            return out.view(shape)

    class StubLayer(nn.Module):
        def __init__(self, idx, layer_type, mlp_mod):
            super().__init__()
            self.layer_idx = idx
            self.layer_type = layer_type
            if layer_type == "full_attention":
                self.self_attn = StubSelfAttn(f"model.layers.{idx}")
            else:
                self.linear_attn = StubGDN(f"model.layers.{idx}.linear_attn")
            self.mlp = mlp_mod

        def forward(self, positions, hidden_states, residual):
            # Mimic vLLM fused_add_rms_norm in-place mutation of residual!
            if residual is None:
                residual = hidden_states
                h = residual * 0.9
            else:
                residual.add_(hidden_states)
                h = residual * 0.9
            attn_out = self.self_attn(h) if self.layer_type == "full_attention" else self.linear_attn(h)
            residual.add_(attn_out)  # in-place mutation of residual!
            mlp_out = self.mlp(residual * 0.8)
            return mlp_out, residual

    class StubModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(
                hidden_size=H, rms_norm_eps=1e-6, num_hidden_layers=4,
                loop={"start": 1, "size": 2, "repeats": 3, "routing": routing, "feedback_rank": 8, "update_init": 0.2},
            )
            self.embed_tokens = nn.Embedding(32, H)
            types_list = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
            self.layers = nn.ModuleList([
                StubLayer(i, types_list[i], StubVllmHier(hier_moe(i + 20, group_top_k=2, top_k=1))) for i in range(4)
            ])
            self.start_layer, self.end_layer = 0, 4
            self.norm = lambda hs, res=None: (hs + res, res) if res is not None else hs

        def embed_input_ids(self, ids):
            return self.embed_tokens(ids)

        def _maybe_add_hidden_state(self, aux, idx, hs, res):
            return aux

    # Stub vllm imports used inside _setup_vllm_loop
    fake_dist = types.SimpleNamespace(get_pp_group=lambda: types.SimpleNamespace(world_size=1))
    fake_attn_mod = types.SimpleNamespace(Attention=StubAttention)
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "vllm.model_executor", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention", fake_attn_mod)

    vllm_cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="auto"),
        quant_config=None,
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=32),
        compilation_config=types.SimpleNamespace(static_forward_context=static_ctx, cudagraph_capture_sizes=[64]),
    )

    torch.manual_seed(42)
    m = StubModel()
    before_params = set(dict(m.named_parameters()).keys())
    _setup_vllm_loop(m, vllm_cfg, prefix="model")
    after_params = set(dict(m.named_parameters()).keys())

    # All original MLP/attn params still present; only loop_update.* added (zero duplicate params!)
    assert before_params.issubset(after_params)
    assert after_params - before_params == {"loop_update.down.weight", "loop_update.up.weight", "loop_update.update_logit"}
    # Round 0 keeps real StubVllmHier; rounds 1 & 2 have _LoopAliasMLP and distinct cache slots
    assert isinstance(m.layers[1].mlp, StubVllmHier)
    assert isinstance(m._loop_aliases[1][0].mlp, _LoopAliasMLP)
    assert isinstance(m._loop_aliases[2][0].mlp, _LoopAliasMLP)
    assert m.layers[1].self_attn.attn is not m._loop_aliases[1][0].self_attn.attn
    assert m._loop_aliases[1][0].self_attn.attn is not m._loop_aliases[2][0].self_attn.attn
    assert "model.layers.4.self_attn.attn" in static_ctx and "model.layers.6.self_attn.attn" in static_ctx
    assert "model.layers.5.linear_attn" in static_ctx and "model.layers.7.linear_attn" in static_ctx
    assert len(m._loop_aliases[1][1].linear_attn.kv_cache) == 2
    assert m._loop_aliases[1][1].linear_attn.kv_cache is not m.layers[2].linear_attn.kv_cache
    # Buffer size covers cudagraph_capture_sizes (64 > 32)
    if routing == "fixed":
        assert m.layers[1].mlp._loop_idx.shape[0] == 64
    elif routing == "fixed_group":
        assert m.layers[1].mlp._loop_gi.shape[0] == 64

    # Perturb loop_update and check exact parity vs non-mutating HF-style loop()
    with torch.no_grad():
        m.loop_update.up.weight.normal_(0, 0.3)

    ids = torch.randint(0, 32, (12,))
    pos = torch.arange(12)
    with torch.no_grad():
        got = _run_vllm_loop(m, ids, pos, None, None)

        # Reference non-mutating pass using HF loop()
        h_ref = m.embed_tokens(ids).clone()
        hs, res = m.layers[0](pos, h_ref.clone(), None)
        anchor_ref = hs + res
        hf_moes = [loopable(copy.deepcopy(m.layers[i].mlp)) for i in (1, 2)]
        for hm in hf_moes:
            hm._loop_mode = None

        def ref_stack(x, r):
            hs_r, res_r = x.clone(), None
            for idx_j, layer_i in enumerate((1, 2)):
                lay = m.layers[layer_i]
                if res_r is None:
                    res_r = hs_r
                    h_in = res_r * 0.9
                else:
                    res_r = res_r + hs_r
                    h_in = res_r * 0.9
                ao = lay.self_attn(h_in) if lay.layer_type == "full_attention" else lay.linear_attn(h_in)
                res_r = res_r + ao
                hs_r = hf_moes[idx_j](res_r * 0.8)
            return hs_r + res_r

        h_mid = loop(ref_stack, anchor_ref, m.loop_update, 3, hf_moes, routing=routing)
        hs, res = m.layers[3](pos, h_mid.clone(), None)
        want, _ = m.norm(hs, res)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
