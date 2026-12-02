r"""Fused Triton operators for Mixture-of-Recursions (MoR) token-choice routing.

Implements the hot paths of token-choice routing from *"Mixture-of-Recursions: Learning Dynamic Recursive Depths for
Adaptive Token-Level Computation"* (Bae et al., 2025, arXiv:2507.10524) without per-batch Python loops or per-sample
host-device synchronisations:

1. ``fused_token_choice_route`` (forward + backward autograd function):
   Single-pass fused router activation (``softmax`` or ``sigmoid`` with temperature and scale :math:`\alpha`),
   optional loss-free balancing bias, top-1 depth assignment, unbiased weight gather, masked Switch-style balancing
   loss, masked ST-MoE router z-loss, and per-depth token histogram. Never materialises the :math:`(T, N_r)`
   probability matrix in HBM; backward recomputes probabilities in float32 registers from ``logits``.

2. ``build_mor_plan_flat`` / ``build_mor_plan_batched``:
   Vectorised / Triton routing-plan builders that replace per-batch ``torch.where`` + ``pad_sequence`` loops with
   a single tiny :math:`(N_r,)` host read of per-round sizes for the entire forward pass.

3. ``fused_mor_step_dispatch`` (standalone exact) & ``_step_dispatch_loop`` (zero-copy multi-round):
   Unified step-transition kernels for both 1D ragged (flat) and 2D padded modes. At the end of recursion round
   :math:`r`, exiting tokens (:math:`d_t = r`) write :math:`x_{\text{init}} + w_t y_t` directly into ``final_x``
   (zero atomics: each token exits at exactly one round), while continuing tokens (:math:`d_t > r`) write directly
   into the compacted input buffer of round :math:`r + 1`, eliminating the intermediate full-sequence ``updates``
   scatter-then-gather round-trip. Backward computes :math:`\partial L / \partial w_t` via per-row float32 register
   reduction with zero atomics.

4. ``fused_pack_rope`` / ``fused_pack_4d_mask``:
   Single-launch Triton kernels to compact RoPE ``(cos, sin)`` and 4D attention masks for 2D batched recursion rounds
   (with safe diagonal unmasked entries on padding queries to prevent SDPA NaNs).
"""

from typing import Any, NamedTuple

import torch
import triton  # type: ignore[import-untyped]
import triton.language as tl  # type: ignore[import-untyped]
from torch import Tensor

from ..ops import pow2

MAX_TRITON_RECURSIONS = 64


# --------------------------------------------------------------------------------------------- fused routing kernel


@triton.jit
def _route_fwd_kernel(
    logits_ptr,
    bias_ptr,
    mask_ptr,
    replay_ptr,
    depths_ptr,
    weights_ptr,
    counts_ptr,
    p_sum_ptr,
    z_sum_ptr,
    T,
    N_R,
    s_lt,
    s_ln,
    inv_temp,
    alpha,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_REPLAY: tl.constexpr,
    IS_SIGMOID: tl.constexpr,
    COMPUTE_BAL: tl.constexpr,
    COMPUTE_Z: tl.constexpr,
    FORCE_MAX: tl.constexpr,
    NP: tl.constexpr,
    BT: tl.constexpr,
):
    pid = tl.program_id(0)
    t_offs = pid * BT + tl.arange(0, BT)
    t_in = t_offs < T
    j_ar = tl.arange(0, NP)
    j_in = j_ar < N_R

    ptrs = logits_ptr + t_offs.to(tl.int64)[:, None] * s_lt + j_ar.to(tl.int64)[None, :] * s_ln
    z_raw = tl.load(ptrs, mask=t_in[:, None] & j_in[None, :], other=0.0).to(tl.float32)
    z = z_raw * inv_temp

    if HAS_MASK:
        m = tl.load(mask_ptr + t_offs, mask=t_in, other=0)
        tok_valid = t_in & (m != 0)
        z = tl.where(tok_valid[:, None], z, 0.0)
    else:
        tok_valid = t_in

    z_masked = tl.where(j_in[None, :], z, -float("inf"))
    z_max = tl.max(z_masked, axis=1)
    exp_z = tl.where(j_in[None, :], tl.exp(z_masked - z_max[:, None]), 0.0)
    sum_exp = tl.sum(exp_z, axis=1)
    lse = z_max + tl.log(sum_exp)

    if IS_SIGMOID:
        sig = tl.where(j_in[None, :], tl.sigmoid(z), 0.0)
        probs = sig * alpha
    else:
        probs = (exp_z / sum_exp[:, None]) * alpha

    if HAS_REPLAY:
        depth = tl.load(replay_ptr + t_offs, mask=t_in, other=0).to(tl.int32)
    elif FORCE_MAX:
        depth = tl.where(tok_valid, N_R - 1, 0).to(tl.int32)
    else:
        if HAS_BIAS:
            bias = tl.load(bias_ptr + j_ar, mask=j_in, other=0.0).to(tl.float32)
            scores = probs + bias[None, :]
        else:
            scores = probs
        scores = tl.where(j_in[None, :], scores, -float("inf"))
        depth = tl.argmax(scores, axis=1, tie_break_left=True).to(tl.int32)
        if HAS_MASK:
            depth = tl.where(tok_valid, depth, 0)

    is_d = j_ar[None, :] == depth[:, None]
    weight = tl.sum(tl.where(is_d, probs, 0.0), axis=1)

    tl.store(depths_ptr + t_offs.to(tl.int64), depth.to(tl.int64), mask=t_in)
    tl.store(weights_ptr + t_offs.to(tl.int64), weight, mask=t_in)

    cnt_blk = tl.sum(tl.where(tok_valid[:, None] & is_d, 1, 0), axis=0).to(tl.int32)
    tl.atomic_add(counts_ptr + j_ar, cnt_blk, mask=j_in, sem="relaxed")

    if COMPUTE_BAL:
        if IS_SIGMOID:
            sig_sum = tl.maximum(tl.sum(sig, axis=1), 1e-12)
            p_bal = sig / sig_sum[:, None]
        else:
            p_bal = probs
        p_blk = tl.sum(tl.where(tok_valid[:, None] & j_in[None, :], p_bal, 0.0), axis=0)
        tl.atomic_add(p_sum_ptr + j_ar, p_blk, mask=j_in, sem="relaxed")

    if COMPUTE_Z:
        z_blk = tl.sum(tl.where(tok_valid, lse * lse, 0.0), axis=0)
        tl.atomic_add(z_sum_ptr, z_blk, sem="relaxed")


@triton.jit
def _route_bwd_kernel(
    logits_ptr,
    depths_ptr,
    mask_ptr,
    gw_ptr,
    bal_c_ptr,
    z_scale_ptr,
    dlogits_ptr,
    T,
    N_R,
    s_lt,
    s_ln,
    s_dt,
    s_dn,
    inv_temp,
    alpha,
    HAS_MASK: tl.constexpr,
    HAS_GW: tl.constexpr,
    HAS_BAL: tl.constexpr,
    HAS_Z: tl.constexpr,
    IS_SIGMOID: tl.constexpr,
    NP: tl.constexpr,
    BT: tl.constexpr,
):
    pid = tl.program_id(0)
    t_offs = pid * BT + tl.arange(0, BT)
    t_in = t_offs < T
    j_ar = tl.arange(0, NP)
    j_in = j_ar < N_R

    ptrs = logits_ptr + t_offs.to(tl.int64)[:, None] * s_lt + j_ar.to(tl.int64)[None, :] * s_ln
    z_raw = tl.load(ptrs, mask=t_in[:, None] & j_in[None, :], other=0.0).to(tl.float32)
    z = z_raw * inv_temp

    if HAS_MASK:
        m = tl.load(mask_ptr + t_offs, mask=t_in, other=0)
        tok_valid = t_in & (m != 0)
        z = tl.where(tok_valid[:, None], z, 0.0)
    else:
        tok_valid = t_in

    z_masked = tl.where(j_in[None, :], z, -float("inf"))
    z_max = tl.max(z_masked, axis=1)
    exp_z = tl.where(j_in[None, :], tl.exp(z_masked - z_max[:, None]), 0.0)
    sum_exp = tl.sum(exp_z, axis=1)
    sm = exp_z / sum_exp[:, None]

    if IS_SIGMOID:
        sig = tl.where(j_in[None, :], tl.sigmoid(z), 0.0)
        dsig = sig * (1.0 - sig)

    dz = tl.zeros((BT, NP), dtype=tl.float32)

    if HAS_GW:
        depth = tl.load(depths_ptr + t_offs.to(tl.int64), mask=t_in, other=0).to(tl.int32)
        gw = tl.load(gw_ptr + t_offs.to(tl.int64), mask=t_in, other=0.0).to(tl.float32)
        is_d = j_ar[None, :] == depth[:, None]
        if IS_SIGMOID:
            d_w = tl.where(is_d, (gw[:, None] * alpha) * dsig, 0.0)
        else:
            w_val = tl.sum(tl.where(is_d, sm * alpha, 0.0), axis=1)
            d_w = (gw * w_val)[:, None] * (tl.where(is_d, 1.0, 0.0) - sm)
        dz += tl.where(tok_valid[:, None], d_w, 0.0)

    if HAS_BAL:
        c = tl.load(bal_c_ptr + j_ar, mask=j_in, other=0.0).to(tl.float32)
        if IS_SIGMOID:
            sig_sum_raw = tl.sum(sig, axis=1)
            sig_sum = tl.maximum(sig_sum_raw, 1e-12)
            q = sig / sig_sum[:, None]
            dot_cq = tl.where(sig_sum_raw > 1e-12, tl.sum(c[None, :] * q, axis=1), 0.0)
            d_bal = (dsig / sig_sum[:, None]) * (c[None, :] - dot_cq[:, None])
        else:
            dot_cp = tl.sum(c[None, :] * sm, axis=1)
            d_bal = alpha * sm * (c[None, :] - dot_cp[:, None])
        dz += tl.where(tok_valid[:, None], d_bal, 0.0)

    if HAS_Z:
        z_scale = tl.load(z_scale_ptr).to(tl.float32)
        lse = z_max + tl.log(sum_exp)
        d_z = (z_scale * lse)[:, None] * sm
        dz += tl.where(tok_valid[:, None], d_z, 0.0)

    dlogits = dz * inv_temp
    out_ptrs = dlogits_ptr + t_offs.to(tl.int64)[:, None] * s_dt + j_ar.to(tl.int64)[None, :] * s_dn
    tl.store(out_ptrs, dlogits.to(dlogits_ptr.dtype.element_ty), mask=t_in[:, None] & j_in[None, :])


class _FusedTokenChoiceRoute(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits: Tensor,
        bias: Tensor | None,
        valid_mask: Tensor | None,
        replay_depths: Tensor | None,
        temp: float,
        alpha: float,
        is_sigmoid: bool,
        compute_bal: bool,
        compute_z: bool,
        force_max_depth: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        T, N_r = logits.shape
        device = logits.device

        mask_flat: Tensor | None = None
        if valid_mask is not None:
            mask_flat = valid_mask.reshape(-1).to(device=device).contiguous()
            assert mask_flat.shape[0] == T, f"valid_mask length {mask_flat.shape[0]} != tokens {T}"

        bias_c: Tensor | None = None
        if bias is not None:
            bias_c = bias.reshape(-1).to(device=device, dtype=torch.float32).contiguous()
            assert bias_c.shape[0] == N_r, f"bias length {bias_c.shape[0]} != num_recursions {N_r}"

        replay_c: Tensor | None = None
        if replay_depths is not None:
            replay_c = replay_depths.reshape(-1).to(device=device).contiguous()
            assert replay_c.shape[0] == T, f"replay_depths length {replay_c.shape[0]} != tokens {T}"

        depths = torch.empty(T, dtype=torch.int64, device=device)
        weights = torch.empty(T, dtype=torch.float32, device=device)
        counts = torch.zeros(N_r, dtype=torch.int32, device=device)
        p_sum = torch.zeros(N_r, dtype=torch.float32, device=device)
        z_sum = torch.zeros(1, dtype=torch.float32, device=device)

        if T > 0:
            NP = max(2, pow2(N_r))
            BT = 64 if NP >= 32 else 128
            with torch.cuda.device(device):
                _route_fwd_kernel[(triton.cdiv(T, BT),)](
                    logits,
                    bias_c if bias_c is not None else logits,
                    mask_flat if mask_flat is not None else logits,
                    replay_c if replay_c is not None else logits,
                    depths,
                    weights,
                    counts,
                    p_sum,
                    z_sum,
                    T,
                    N_r,
                    logits.stride(0),
                    logits.stride(1),
                    1.0 / temp,
                    alpha,
                    HAS_BIAS=bias_c is not None,
                    HAS_MASK=mask_flat is not None,
                    HAS_REPLAY=replay_c is not None,
                    IS_SIGMOID=is_sigmoid,
                    COMPUTE_BAL=compute_bal,
                    COMPUTE_Z=compute_z,
                    FORCE_MAX=force_max_depth,
                    NP=NP,
                    BT=BT,
                )

        counts_i64 = counts.to(torch.int64)
        denom = counts_i64.sum().to(torch.float32).clamp_min(1.0)
        ratio = counts_i64.to(torch.float32) / denom
        bal_loss = (
            (N_r * (ratio * (p_sum / denom))).sum()
            if compute_bal
            else torch.zeros((), dtype=torch.float32, device=device)
        )
        z_loss = (z_sum[0] / denom) if compute_z else torch.zeros((), dtype=torch.float32, device=device)

        ctx.save_for_backward(
            logits,
            depths,
            mask_flat if mask_flat is not None else torch.empty(0, device=device),
            ratio,
            denom,
        )
        ctx.has_mask = mask_flat is not None
        ctx.temp = temp
        ctx.alpha = alpha
        ctx.is_sigmoid = is_sigmoid
        ctx.compute_bal = compute_bal
        ctx.compute_z = compute_z
        ctx.mark_non_differentiable(depths, counts_i64, ratio)
        return depths, weights, counts_i64, ratio, bal_loss, z_loss

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_depths: Tensor | None,
        grad_weights: Tensor | None,
        grad_counts: Tensor | None,
        grad_ratio: Tensor | None,
        grad_bal: Tensor | None,
        grad_z: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        if not ctx.needs_input_grad[0]:
            return (None,) * 10
        logits, depths, mask_flat, ratio, denom = ctx.saved_tensors
        T, N_r = logits.shape
        device = logits.device
        dlogits = torch.empty_like(logits)
        has_gw = grad_weights is not None
        has_bal = ctx.compute_bal and grad_bal is not None
        has_z = ctx.compute_z and grad_z is not None
        if T == 0 or (not has_gw and not has_bal and not has_z):
            dlogits.zero_()
            return (dlogits,) + (None,) * 9

        gw_c = grad_weights.contiguous() if has_gw else logits  # type: ignore[union-attr]
        bal_c = ((grad_bal.to(torch.float32) * (float(N_r) / denom)) * ratio).contiguous() if has_bal else logits  # type: ignore[union-attr]
        z_scale = ((2.0 * grad_z.to(torch.float32)) / denom).reshape(1).contiguous() if has_z else logits  # type: ignore[union-attr]

        NP = max(2, pow2(N_r))
        BT = 64 if NP >= 32 else 128
        with torch.cuda.device(device):
            _route_bwd_kernel[(triton.cdiv(T, BT),)](
                logits,
                depths,
                mask_flat,
                gw_c,
                bal_c,
                z_scale,
                dlogits,
                T,
                N_r,
                logits.stride(0),
                logits.stride(1),
                dlogits.stride(0),
                dlogits.stride(1),
                1.0 / ctx.temp,
                ctx.alpha,
                HAS_MASK=ctx.has_mask,
                HAS_GW=has_gw,
                HAS_BAL=has_bal,
                HAS_Z=has_z,
                IS_SIGMOID=ctx.is_sigmoid,
                NP=NP,
                BT=BT,
            )
        return (dlogits,) + (None,) * 9


def fused_token_choice_route(
    logits: Tensor,
    *,
    bias: Tensor | None = None,
    valid_mask: Tensor | None = None,
    replay_depths: Tensor | None = None,
    temp: float = 1.0,
    alpha: float = 1.0,
    router_func: str = "softmax",
    compute_bal: bool = True,
    compute_z: bool = True,
    force_max_depth: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    r"""Fused Triton token-choice routing (forward + backward) over flattened ``logits`` ``(T, N_r)``.

    Returns:
        ``(depths, weights, counts, balancing_ratio, balancing_loss, z_loss)`` where ``balancing_loss`` and ``z_loss``
        are ``None`` when ``compute_bal`` / ``compute_z`` are False.
    """
    assert logits.ndim == 2 and logits.is_cuda, "fused_token_choice_route expects 2D CUDA logits"
    assert logits.shape[1] <= MAX_TRITON_RECURSIONS, f"num_recursions {logits.shape[1]} > {MAX_TRITON_RECURSIONS}"
    is_sigmoid = router_func == "sigmoid"
    depths, weights, counts, ratio, bal, zl = _FusedTokenChoiceRoute.apply(
        logits, bias, valid_mask, replay_depths, temp, alpha, is_sigmoid, compute_bal, compute_z, force_max_depth
    )
    return depths, weights, counts, ratio, (bal if compute_bal else None), (zl if compute_z else None)


# --------------------------------------------------------------------------------------------- plan builders


@triton.jit
def _scatter_flat_next_kernel(
    cur_orig_ptr,
    cur_depth_ptr,
    dst_ptr,
    next_orig_ptr,
    next_depth_ptr,
    next_pos_ptr,
    N_cur,
    round_idx,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N_cur
    d = tl.load(cur_depth_ptr + offs, mask=valid, other=0)
    keep = valid & (d > round_idx)
    dst = tl.load(dst_ptr + offs, mask=valid, other=0)
    pos = tl.where(d > round_idx, dst, -1)
    tl.store(next_pos_ptr + offs, pos, mask=valid)
    orig = tl.load(cur_orig_ptr + offs, mask=keep, other=0)
    tl.store(next_orig_ptr + dst, orig, mask=keep)
    tl.store(next_depth_ptr + dst, d, mask=keep)


class FlatPlan(NamedTuple):
    """Precomputed 1D ragged routing plan for all recursion rounds."""

    active_counts: list[int]
    orig_indices: list[Tensor]  # per active round r: (T_r,) int32 original flat token index
    next_positions: list[Tensor]  # per active round r: (T_r,) int32 dest index in round r+1, or -1 if exiting
    cu_seqlens: list[Tensor] | None  # optional per-round (B + 1,) int32 for varlen attention


def build_mor_plan_flat(
    depths_flat: Tensor,
    num_recursions: int,
    counts: Tensor | None = None,
    batch_shape: tuple[int, int] | None = None,
) -> FlatPlan:
    """Build 1D ragged compaction plan with a single ``(N_r,)`` host transfer and zero per-batch loops."""
    device = depths_flat.device
    T = depths_flat.shape[0]
    if counts is None:
        counts = torch.bincount(depths_flat.to(torch.int64), minlength=num_recursions)
    active_counts_t = counts.flip(0).cumsum(0).flip(0)
    active_counts = [int(c) for c in active_counts_t.tolist()]
    if active_counts:
        active_counts[0] = T  # invalid masked tokens have depth 0 and always exit at round 0

    orig_indices: list[Tensor] = []
    next_positions: list[Tensor] = []
    cur_orig = torch.arange(T, dtype=torch.int32, device=device)
    cur_depth = depths_flat.to(torch.int32).contiguous()

    for r in range(num_recursions):
        n_cur = active_counts[r]
        if n_cur == 0:
            break
        orig_indices.append(cur_orig)
        n_next = active_counts[r + 1] if r + 1 < num_recursions else 0
        if n_next == 0:
            next_positions.append(torch.full((n_cur,), -1, dtype=torch.int32, device=device))
            break
        keep = cur_depth > r
        dst = torch.cumsum(keep, dim=0, dtype=torch.int32) - 1
        next_pos = torch.empty(n_cur, dtype=torch.int32, device=device)
        next_orig = torch.empty(n_next, dtype=torch.int32, device=device)
        next_depth = torch.empty(n_next, dtype=torch.int32, device=device)
        BLOCK = 1024
        with torch.cuda.device(device):
            _scatter_flat_next_kernel[(triton.cdiv(n_cur, BLOCK),)](
                cur_orig, cur_depth, dst, next_orig, next_depth, next_pos, n_cur, r, BLOCK=BLOCK
            )
        next_positions.append(next_pos)
        cur_orig, cur_depth = next_orig, next_depth

    cu_seqlens: list[Tensor] | None = None
    if batch_shape is not None:
        B, S = batch_shape
        d2 = depths_flat.reshape(B, S)
        cu_seqlens = []
        for r in range(len(orig_indices)):
            lens = (d2 >= r).sum(dim=1, dtype=torch.int32)
            cu = torch.zeros(B + 1, dtype=torch.int32, device=device)
            cu[1:] = torch.cumsum(lens, dim=0, dtype=torch.int32)
            cu_seqlens.append(cu)

    return FlatPlan(active_counts, orig_indices, next_positions, cu_seqlens)


@triton.jit
def _scatter_2d_index_kernel(
    active_ptr,
    col_pos_ptr,
    b_to_rb_ptr,
    gather_s_ptr,
    orig_flat_ptr,
    B,
    S,
    S_r,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < B * S
    act = tl.load(active_ptr + offs, mask=valid, other=0) != 0
    b = offs // S
    s = offs - b * S
    rb = tl.load(b_to_rb_ptr + b, mask=act, other=-1)
    c = tl.load(col_pos_ptr + offs, mask=act, other=0)
    keep = act & (rb >= 0)
    slot = rb * S_r + c
    tl.store(gather_s_ptr + slot, s, mask=keep)
    tl.store(orig_flat_ptr + slot, offs, mask=keep)


@triton.jit
def _fill_2d_next_pos_kernel(
    orig_flat_ptr,
    depths_ptr,
    next_col_ptr,
    next_b_to_rb_ptr,
    next_pos_ptr,
    N_cur,
    S,
    S_next,
    round_idx,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N_cur
    orig = tl.load(orig_flat_ptr + offs, mask=valid, other=-1)
    is_real = valid & (orig >= 0)
    d = tl.load(depths_ptr + orig, mask=is_real, other=0)
    cont = is_real & (d > round_idx)
    b = orig // S
    rb_next = tl.load(next_b_to_rb_ptr + b, mask=cont, other=-1)
    c_next = tl.load(next_col_ptr + orig, mask=cont, other=0)
    nxt = tl.where(is_real, tl.where(d > round_idx, rb_next * S_next + c_next, -1), -2)
    tl.store(next_pos_ptr + offs, nxt, mask=valid)


class BatchedPlan(NamedTuple):
    """Precomputed 2D padded routing plan for all recursion rounds."""

    num_active_rounds: int
    batch_sizes: list[int]  # B_r per active round
    seq_lens_max: list[int]  # S_r per active round
    active_batches: list[Tensor]  # (B_r,) int32 original batch index
    seq_lens: list[Tensor]  # (B_r,) int32 valid token count per row
    gather_s: list[Tensor]  # (B_r, S_r) int32 original sequence pos or -1
    orig_flat: list[Tensor]  # (B_r * S_r,) int32 original flat index b*S + s or -1
    next_positions: list[Tensor]  # (B_r * S_r,) int32 dest flat index in round r+1, -1 exit, -2 pad


def build_mor_plan_batched(
    depths_2d: Tensor,
    num_recursions: int,
    drop_empty_batches: bool = True,
) -> BatchedPlan:
    """Build 2D padded compaction plan across all rounds with a single tiny host transfer."""
    B, S = depths_2d.shape
    device = depths_2d.device
    depths_i32 = depths_2d.to(torch.int32).contiguous()

    lens_all: list[Tensor] = []
    max_s_list: list[Tensor] = []
    b_cnt_list: list[Tensor] = []
    for r in range(num_recursions):
        if r == 0:
            lens = torch.full((B,), S, dtype=torch.int32, device=device)
        else:
            lens = (depths_i32 >= r).sum(dim=1, dtype=torch.int32)
        lens_all.append(lens)
        max_s_list.append(lens.max() if B > 0 else torch.zeros((), dtype=torch.int32, device=device))
        b_cnt_list.append(
            (lens > 0).sum(dtype=torch.int32) if drop_empty_batches else torch.tensor(B, dtype=torch.int32, device=device)
        )

    summary = torch.stack([torch.stack(max_s_list), torch.stack(b_cnt_list)], dim=1).tolist()
    batch_sizes: list[int] = []
    seq_lens_max: list[int] = []
    active_batches: list[Tensor] = []
    seq_lens_out: list[Tensor] = []
    gather_s_list: list[Tensor] = []
    orig_flat_list: list[Tensor] = []
    b_to_rb_list: list[Tensor] = []
    col_pos_list: list[Tensor] = []

    BLOCK = 1024
    for r in range(num_recursions):
        s_r, b_r = int(summary[r][0]), int(summary[r][1])
        if s_r == 0 or b_r == 0:
            break
        batch_sizes.append(b_r)
        seq_lens_max.append(s_r)
        lens = lens_all[r]
        if r == 0:
            ab = torch.arange(B, dtype=torch.int32, device=device)
            b_to_rb = ab
            sl = lens
            gs = torch.arange(S, dtype=torch.int32, device=device).unsqueeze(0).expand(B, S).contiguous()
            of = torch.arange(B * S, dtype=torch.int32, device=device)
            cp = gs
        else:
            if drop_empty_batches and b_r < B:
                ab = torch.nonzero(lens > 0, as_tuple=False).squeeze(-1).to(torch.int32)
                b_to_rb = torch.full((B,), -1, dtype=torch.int32, device=device)
                b_to_rb[ab.to(torch.int64)] = torch.arange(b_r, dtype=torch.int32, device=device)
                sl = lens[ab.to(torch.int64)]
            else:
                ab = torch.arange(B, dtype=torch.int32, device=device)
                b_to_rb = ab
                sl = lens
            act = (depths_i32 >= r).contiguous()
            cp = (torch.cumsum(act, dim=1, dtype=torch.int32) - 1).contiguous()
            gs = torch.full((b_r, s_r), -1, dtype=torch.int32, device=device)
            of = torch.full((b_r * s_r,), -1, dtype=torch.int32, device=device)
            with torch.cuda.device(device):
                _scatter_2d_index_kernel[(triton.cdiv(B * S, BLOCK),)](
                    act.view(-1), cp.view(-1), b_to_rb, gs.view(-1), of, B, S, s_r, BLOCK=BLOCK
                )
        active_batches.append(ab)
        seq_lens_out.append(sl)
        gather_s_list.append(gs)
        orig_flat_list.append(of)
        b_to_rb_list.append(b_to_rb)
        col_pos_list.append(cp)

    num_active = len(batch_sizes)
    next_positions: list[Tensor] = []
    for r in range(num_active):
        of = orig_flat_list[r]
        n_cur = of.shape[0]
        if r + 1 >= num_active:
            nxt = torch.where(of >= 0, -1, -2).to(torch.int32)
        else:
            nxt = torch.empty(n_cur, dtype=torch.int32, device=device)
            with torch.cuda.device(device):
                _fill_2d_next_pos_kernel[(triton.cdiv(n_cur, BLOCK),)](
                    of,
                    depths_i32.view(-1),
                    col_pos_list[r + 1].view(-1),
                    b_to_rb_list[r + 1],
                    nxt,
                    n_cur,
                    S,
                    seq_lens_max[r + 1],
                    r,
                    BLOCK=BLOCK,
                )
        next_positions.append(nxt)

    return BatchedPlan(
        num_active_rounds=num_active,
        batch_sizes=batch_sizes,
        seq_lens_max=seq_lens_max,
        active_batches=active_batches,
        seq_lens=seq_lens_out,
        gather_s=gather_s_list,
        orig_flat=orig_flat_list,
        next_positions=next_positions,
    )


# --------------------------------------------------------------------------------------------- fused step dispatch


@triton.jit
def _step_dispatch_fwd_kernel(
    y_ptr,
    xinit_ptr,
    w_ptr,
    orig_ptr,
    next_ptr,
    final_ptr,
    next_x_ptr,
    N_cur,
    H,
    sy_r,
    sy_h,
    sxi_r,
    sxi_h,
    sf_r,
    sf_h,
    sn_r,
    sn_h,
    HAS_NEXT: tl.constexpr,
    WEIGHTED: tl.constexpr,
    RESIDUAL: tl.constexpr,
    BH: tl.constexpr,
):
    row = tl.program_id(0)
    h_blk = tl.program_id(1)
    orig = tl.load(orig_ptr + row)
    if orig < 0:
        return
    nxt = tl.load(next_ptr + row)
    offs_h = h_blk * BH + tl.arange(0, BH)
    hmask = offs_h < H

    y_val = tl.load(y_ptr + row.to(tl.int64) * sy_r + offs_h.to(tl.int64) * sy_h, mask=hmask, other=0.0)
    if nxt < 0:
        out = y_val.to(tl.float32)
        if WEIGHTED:
            w = tl.load(w_ptr + orig).to(tl.float32)
            out = out * w
        if RESIDUAL:
            xi = tl.load(
                xinit_ptr + orig.to(tl.int64) * sxi_r + offs_h.to(tl.int64) * sxi_h, mask=hmask, other=0.0
            ).to(tl.float32)
            out = xi + out
        tl.store(
            final_ptr + orig.to(tl.int64) * sf_r + offs_h.to(tl.int64) * sf_h,
            out.to(final_ptr.dtype.element_ty),
            mask=hmask,
        )
    else:
        if HAS_NEXT:
            tl.store(
                next_x_ptr + nxt.to(tl.int64) * sn_r + offs_h.to(tl.int64) * sn_h,
                y_val.to(next_x_ptr.dtype.element_ty),
                mask=hmask,
            )


@triton.jit
def _step_dispatch_bwd_kernel(
    y_ptr,
    w_ptr,
    orig_ptr,
    next_ptr,
    dfinal_ptr,
    dnext_ptr,
    dy_ptr,
    dw_ptr,
    dxinit_ptr,
    dfinal_in_ptr,
    N_cur,
    H,
    sy_r,
    sy_h,
    sdf_r,
    sdf_h,
    sdn_r,
    sdn_h,
    sdy_r,
    sdy_h,
    sdxi_r,
    sdxi_h,
    sdfi_r,
    sdfi_h,
    HAS_DFINAL: tl.constexpr,
    HAS_DNEXT: tl.constexpr,
    NEED_GY: tl.constexpr,
    NEED_GW: tl.constexpr,
    WRITE_GXINIT: tl.constexpr,
    ZERO_DFINAL_IN: tl.constexpr,
    WEIGHTED: tl.constexpr,
    BH: tl.constexpr,
):
    row = tl.program_id(0)
    orig = tl.load(orig_ptr + row)
    if orig < 0:
        if NEED_GY:
            for h0 in range(0, H, BH):
                offs_h = h0 + tl.arange(0, BH)
                hmask = offs_h < H
                zeros = tl.zeros((BH,), dtype=tl.float32).to(dy_ptr.dtype.element_ty)
                tl.store(dy_ptr + row.to(tl.int64) * sdy_r + offs_h.to(tl.int64) * sdy_h, zeros, mask=hmask)
        return

    nxt = tl.load(next_ptr + row)
    if nxt < 0:
        if HAS_DFINAL:
            w = tl.load(w_ptr + orig).to(tl.float32) if WEIGHTED else 1.0
            dw_acc = tl.zeros((BH,), dtype=tl.float32)
            for h0 in range(0, H, BH):
                offs_h = h0 + tl.arange(0, BH)
                hmask = offs_h < H
                dy = tl.load(
                    dfinal_ptr + orig.to(tl.int64) * sdf_r + offs_h.to(tl.int64) * sdf_h, mask=hmask, other=0.0
                ).to(tl.float32)
                if NEED_GY:
                    gy = dy * w if WEIGHTED else dy
                    tl.store(
                        dy_ptr + row.to(tl.int64) * sdy_r + offs_h.to(tl.int64) * sdy_h,
                        gy.to(dy_ptr.dtype.element_ty),
                        mask=hmask,
                    )
                if WEIGHTED and NEED_GW:
                    yv = tl.load(
                        y_ptr + row.to(tl.int64) * sy_r + offs_h.to(tl.int64) * sy_h, mask=hmask, other=0.0
                    ).to(tl.float32)
                    dw_acc += tl.where(hmask, dy * yv, 0.0)
                if WRITE_GXINIT:
                    tl.store(
                        dxinit_ptr + orig.to(tl.int64) * sdxi_r + offs_h.to(tl.int64) * sdxi_h,
                        dy.to(dxinit_ptr.dtype.element_ty),
                        mask=hmask,
                    )
                if ZERO_DFINAL_IN:
                    z_fi = tl.zeros((BH,), dtype=tl.float32).to(dfinal_in_ptr.dtype.element_ty)
                    tl.store(
                        dfinal_in_ptr + orig.to(tl.int64) * sdfi_r + offs_h.to(tl.int64) * sdfi_h, z_fi, mask=hmask
                    )
            if WEIGHTED and NEED_GW:
                tl.store(dw_ptr + orig, tl.sum(dw_acc, axis=0))
        else:
            if NEED_GY:
                for h0 in range(0, H, BH):
                    offs_h = h0 + tl.arange(0, BH)
                    hmask = offs_h < H
                    zeros = tl.zeros((BH,), dtype=tl.float32).to(dy_ptr.dtype.element_ty)
                    tl.store(dy_ptr + row.to(tl.int64) * sdy_r + offs_h.to(tl.int64) * sdy_h, zeros, mask=hmask)
    else:
        if NEED_GY:
            for h0 in range(0, H, BH):
                offs_h = h0 + tl.arange(0, BH)
                hmask = offs_h < H
                if HAS_DNEXT:
                    gn = tl.load(
                        dnext_ptr + nxt.to(tl.int64) * sdn_r + offs_h.to(tl.int64) * sdn_h, mask=hmask, other=0.0
                    )
                    tl.store(
                        dy_ptr + row.to(tl.int64) * sdy_r + offs_h.to(tl.int64) * sdy_h,
                        gn.to(dy_ptr.dtype.element_ty),
                        mask=hmask,
                    )
                else:
                    zeros = tl.zeros((BH,), dtype=tl.float32).to(dy_ptr.dtype.element_ty)
                    tl.store(dy_ptr + row.to(tl.int64) * sdy_r + offs_h.to(tl.int64) * sdy_h, zeros, mask=hmask)


def _run_step_dispatch_fwd(
    y_2d: Tensor,
    w_ref: Tensor,
    x_init_2d: Tensor | None,
    final_out: Tensor,
    orig_c: Tensor,
    next_c: Tensor,
    n_next: int,
    zero_init_next: bool,
    weighted: bool,
    residual: bool,
) -> Tensor:
    N_cur, H = y_2d.shape
    device = y_2d.device
    has_next = n_next > 0
    out_dtype = final_out.dtype
    if has_next:
        next_x = (
            torch.zeros((n_next, H), dtype=out_dtype, device=device)
            if zero_init_next
            else torch.empty((n_next, H), dtype=out_dtype, device=device)
        )
    else:
        next_x = torch.empty((0, H), dtype=out_dtype, device=device)

    use_res = residual and x_init_2d is not None
    xinit_ref = x_init_2d if use_res and x_init_2d is not None else final_out
    if N_cur > 0 and H > 0:
        BH = min(1024, max(32, pow2(H)))
        with torch.cuda.device(device):
            _step_dispatch_fwd_kernel[(N_cur, triton.cdiv(H, BH))](
                y_2d,
                xinit_ref,
                w_ref,
                orig_c,
                next_c,
                final_out,
                next_x,
                N_cur,
                H,
                y_2d.stride(0),
                y_2d.stride(1),
                xinit_ref.stride(0),
                xinit_ref.stride(1),
                final_out.stride(0),
                final_out.stride(1),
                next_x.stride(0) if has_next else H,
                next_x.stride(1) if has_next else 1,
                HAS_NEXT=has_next,
                WEIGHTED=weighted,
                RESIDUAL=use_res,
                BH=BH,
            )
    return next_x


def _run_step_dispatch_bwd(
    y_saved: Tensor,
    w_ref: Tensor,
    orig_c: Tensor,
    next_c: Tensor,
    grad_final_out: Tensor | None,
    grad_next_x: Tensor | None,
    N_cur: int,
    T_total: int,
    H: int,
    y_dtype: torch.dtype,
    xinit_dtype: torch.dtype,
    need_gy: bool,
    need_gw: bool,
    write_gxinit: bool,
    zero_dfinal_in: bool,
    weighted: bool,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
    device = orig_c.device
    has_dfinal = grad_final_out is not None
    has_dnext = grad_next_x is not None and grad_next_x.shape[0] > 0

    grad_y = torch.empty((N_cur, H), dtype=y_dtype, device=device) if need_gy else None
    grad_w = torch.zeros((T_total,), dtype=torch.float32, device=device) if need_gw else None
    grad_xinit = torch.zeros((T_total, H), dtype=xinit_dtype, device=device) if (write_gxinit and has_dfinal) else None
    grad_final_in: Tensor | None = None
    if zero_dfinal_in and grad_final_out is not None:
        grad_final_in = grad_final_out.clone()

    need_kernel = N_cur > 0 and H > 0 and (need_gy or need_gw or (write_gxinit and has_dfinal) or (zero_dfinal_in and has_dfinal))
    if need_kernel:
        BH = min(2048, max(32, pow2(H)))
        df_ref: Tensor = grad_final_out if grad_final_out is not None else w_ref
        dn_ref: Tensor = grad_next_x if (grad_next_x is not None and grad_next_x.shape[0] > 0) else w_ref
        dy_ref: Tensor = grad_y if grad_y is not None else w_ref
        dw_ref: Tensor = grad_w if grad_w is not None else w_ref
        y_ref: Tensor = y_saved if need_gw else w_ref
        dxi_ref: Tensor = grad_xinit if grad_xinit is not None else w_ref
        dfi_ref: Tensor = grad_final_in if grad_final_in is not None else w_ref
        with torch.cuda.device(device):
            _step_dispatch_bwd_kernel[(N_cur,)](
                y_ref,
                w_ref,
                orig_c,
                next_c,
                df_ref,
                dn_ref,
                dy_ref,
                dw_ref,
                dxi_ref,
                dfi_ref,
                N_cur,
                H,
                y_ref.stride(0) if need_gw else H,
                y_ref.stride(1) if need_gw else 1,
                df_ref.stride(0) if has_dfinal else H,
                df_ref.stride(1) if has_dfinal else 1,
                dn_ref.stride(0) if has_dnext else H,
                dn_ref.stride(1) if has_dnext else 1,
                dy_ref.stride(0) if need_gy else H,
                dy_ref.stride(1) if need_gy else 1,
                dxi_ref.stride(0) if grad_xinit is not None else H,
                dxi_ref.stride(1) if grad_xinit is not None else 1,
                dfi_ref.stride(0) if grad_final_in is not None else H,
                dfi_ref.stride(1) if grad_final_in is not None else 1,
                HAS_DFINAL=has_dfinal,
                HAS_DNEXT=has_dnext,
                NEED_GY=need_gy,
                NEED_GW=need_gw,
                WRITE_GXINIT=grad_xinit is not None,
                ZERO_DFINAL_IN=grad_final_in is not None,
                WEIGHTED=weighted,
                BH=BH,
            )

    return grad_y, grad_w, grad_xinit, grad_final_in


class _FusedStepDispatchLoop(torch.autograd.Function):
    """Internal zero-copy multi-round step dispatch used exclusively by ``token_choice_loop_flat`` / ``batched``.

    Relies on the loop invariant: ``final_acc`` starts as an unreferenced ``empty_like(x_flat)`` (``requires_grad=False``),
    every token ``0 .. T-1`` exits at exactly one round, and ``residual`` is constant across all rounds (so returning
    ``grad_x_init = grad_final_out`` on round 0 captures the exact residual gradient across all tokens with zero copy).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        y_2d: Tensor,
        weights_flat: Tensor,
        x_init_2d: Tensor | None,
        final_acc: Tensor,
        orig_idx: Tensor,
        next_pos: Tensor,
        n_next: int,
        zero_init_next: bool,
        weighted: bool,
        residual: bool,
        is_first_round: bool,
    ) -> tuple[Tensor, Tensor]:
        assert not residual or x_init_2d is not None, "residual=True requires x_init_2d"
        w_ref = weights_flat.contiguous()
        orig_c = orig_idx.contiguous()
        next_c = next_pos.contiguous()
        next_x = _run_step_dispatch_fwd(
            y_2d, w_ref, x_init_2d, final_acc, orig_c, next_c, n_next, zero_init_next, weighted, residual
        )

        # final_acc is written only at disjoint rows where next_pos < 0 (tokens exiting at this round).
        # Never save final_acc for backward so subsequent rounds' disjoint in-place writes keep all versions valid.
        ctx.mark_dirty(final_acc)
        ctx.save_for_backward(
            y_2d if (weighted and ctx.needs_input_grad[1]) else torch.empty(0, device=y_2d.device),
            w_ref,
            orig_c,
            next_c,
        )
        ctx.T_total = final_acc.shape[0]
        ctx.H = y_2d.shape[1]
        ctx.N_cur = y_2d.shape[0]
        ctx.y_dtype = y_2d.dtype
        ctx.xinit_dtype = x_init_2d.dtype if x_init_2d is not None else final_acc.dtype
        ctx.weighted = weighted
        ctx.residual = residual
        ctx.is_first_round = is_first_round
        return final_acc, next_x

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_final_out: Tensor | None,
        grad_next_x: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        y_saved, w_ref, orig_c, next_c = ctx.saved_tensors
        need_gy = ctx.needs_input_grad[0]
        need_gw = ctx.weighted and ctx.needs_input_grad[1]
        need_gxinit = ctx.residual and ctx.is_first_round and ctx.needs_input_grad[2]
        need_gfinal_in = ctx.needs_input_grad[3]

        grad_y, grad_w, _, _ = _run_step_dispatch_bwd(
            y_saved,
            w_ref,
            orig_c,
            next_c,
            grad_final_out,
            grad_next_x,
            ctx.N_cur,
            ctx.T_total,
            ctx.H,
            ctx.y_dtype,
            ctx.xinit_dtype,
            need_gy=need_gy,
            need_gw=need_gw,
            write_gxinit=False,
            zero_dfinal_in=False,
            weighted=ctx.weighted,
        )
        grad_x_init = grad_final_out if need_gxinit else None
        grad_final_in = grad_final_out if need_gfinal_in else None
        return (grad_y, grad_w, grad_x_init, grad_final_in) + (None,) * 7


class _FusedStepDispatchStandalone(torch.autograd.Function):
    """Self-contained out-of-place single-step dispatch with exact per-row gradients for ``x_init`` and ``final_in``."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        y_2d: Tensor,
        weights_flat: Tensor,
        x_init_2d: Tensor | None,
        final_in: Tensor,
        orig_idx: Tensor,
        next_pos: Tensor,
        n_next: int,
        zero_init_next: bool,
        weighted: bool,
        residual: bool,
    ) -> tuple[Tensor, Tensor]:
        assert not residual or x_init_2d is not None, "residual=True requires x_init_2d"
        w_ref = weights_flat.contiguous()
        orig_c = orig_idx.contiguous()
        next_c = next_pos.contiguous()
        final_out = final_in.clone()
        next_x = _run_step_dispatch_fwd(
            y_2d, w_ref, x_init_2d, final_out, orig_c, next_c, n_next, zero_init_next, weighted, residual
        )
        ctx.save_for_backward(
            y_2d if (weighted and ctx.needs_input_grad[1]) else torch.empty(0, device=y_2d.device),
            w_ref,
            orig_c,
            next_c,
        )
        ctx.T_total = final_out.shape[0]
        ctx.H = y_2d.shape[1]
        ctx.N_cur = y_2d.shape[0]
        ctx.y_dtype = y_2d.dtype
        ctx.xinit_dtype = x_init_2d.dtype if x_init_2d is not None else final_out.dtype
        ctx.weighted = weighted
        ctx.residual = residual
        return final_out, next_x

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_final_out: Tensor | None,
        grad_next_x: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        y_saved, w_ref, orig_c, next_c = ctx.saved_tensors
        need_gy = ctx.needs_input_grad[0]
        need_gw = ctx.weighted and ctx.needs_input_grad[1]
        need_gxinit = ctx.residual and ctx.needs_input_grad[2]
        need_gfinal_in = ctx.needs_input_grad[3]

        grad_y, grad_w, grad_xinit, grad_final_in = _run_step_dispatch_bwd(
            y_saved,
            w_ref,
            orig_c,
            next_c,
            grad_final_out,
            grad_next_x,
            ctx.N_cur,
            ctx.T_total,
            ctx.H,
            ctx.y_dtype,
            ctx.xinit_dtype,
            need_gy=need_gy,
            need_gw=need_gw,
            write_gxinit=need_gxinit,
            zero_dfinal_in=need_gfinal_in,
            weighted=ctx.weighted,
        )
        return (grad_y, grad_w, grad_xinit, grad_final_in) + (None,) * 6


def _step_dispatch_loop(
    y_2d: Tensor,
    weights_flat: Tensor,
    x_init_2d: Tensor | None,
    final_acc: Tensor,
    orig_idx: Tensor,
    next_pos: Tensor,
    n_next: int,
    *,
    zero_init_next: bool = False,
    weighted: bool = True,
    residual: bool = True,
    is_first_round: bool = False,
) -> tuple[Tensor, Tensor]:
    """Internal zero-copy multi-round step dispatch for ``token_choice_loop_flat`` and ``token_choice_loop_batched``."""
    return _FusedStepDispatchLoop.apply(
        y_2d,
        weights_flat if weighted else weights_flat.detach(),
        x_init_2d if residual else None,
        final_acc,
        orig_idx,
        next_pos,
        n_next,
        zero_init_next,
        weighted,
        residual,
        is_first_round,
    )


def fused_mor_step_dispatch(
    y_2d: Tensor,
    weights_flat: Tensor,
    x_init_2d: Tensor | None,
    final_in: Tensor,
    orig_idx: Tensor,
    next_pos: Tensor,
    n_next: int,
    *,
    zero_init_next: bool = False,
    weighted: bool = True,
    residual: bool = True,
) -> tuple[Tensor, Tensor]:
    """Standalone fused step exit + direct compaction into next round's input buffer (out-of-place, exact gradients).

    Exiting tokens (``orig_idx[i] >= 0`` and ``next_pos[i] < 0``) overwrite row ``orig_idx[i]`` of a copy of
    ``final_in`` with ``(x_init_2d[orig] if residual else 0) + (weights_flat[orig] if weighted else 1) * y_2d[i]``;
    continuing tokens (``next_pos[i] >= 0``) write ``y_2d[i]`` directly into row ``next_pos[i]`` of ``next_x``.
    """
    return _FusedStepDispatchStandalone.apply(
        y_2d,
        weights_flat if weighted else weights_flat.detach(),
        x_init_2d if residual else None,
        final_in,
        orig_idx,
        next_pos,
        n_next,
        zero_init_next,
        weighted,
        residual,
    )


# --------------------------------------------------------------------------------------------- 2D metadata packing


@triton.jit
def _pack_rope_kernel(
    cos_ptr,
    sin_ptr,
    gather_s_ptr,
    active_b_ptr,
    out_cos_ptr,
    out_sin_ptr,
    B_r,
    S_r,
    D,
    sc_b,
    sc_s,
    sc_d,
    ss_b,
    ss_s,
    ss_d,
    soc_b,
    soc_s,
    soc_d,
    sos_b,
    sos_s,
    sos_d,
    BROADCAST_B: tl.constexpr,
    BD: tl.constexpr,
):
    slot = tl.program_id(0)
    rb = slot // S_r
    c = slot - rb * S_r
    s = tl.load(gather_s_ptr + slot)
    d_offs = tl.arange(0, BD)
    dmask = d_offs < D
    d_i64 = d_offs.to(tl.int64)

    out_c_ptrs = out_cos_ptr + rb.to(tl.int64) * soc_b + c.to(tl.int64) * soc_s + d_i64 * soc_d
    out_s_ptrs = out_sin_ptr + rb.to(tl.int64) * sos_b + c.to(tl.int64) * sos_s + d_i64 * sos_d

    if s < 0:
        z_c = tl.zeros((BD,), dtype=tl.float32).to(out_cos_ptr.dtype.element_ty)
        z_s = tl.zeros((BD,), dtype=tl.float32).to(out_sin_ptr.dtype.element_ty)
        tl.store(out_c_ptrs, z_c, mask=dmask)
        tl.store(out_s_ptrs, z_s, mask=dmask)
        return

    if BROADCAST_B:
        c_val = tl.load(cos_ptr + s.to(tl.int64) * sc_s + d_i64 * sc_d, mask=dmask, other=0.0)
        s_val = tl.load(sin_ptr + s.to(tl.int64) * ss_s + d_i64 * ss_d, mask=dmask, other=0.0)
    else:
        orig_b = tl.load(active_b_ptr + rb).to(tl.int64)
        c_val = tl.load(cos_ptr + orig_b * sc_b + s.to(tl.int64) * sc_s + d_i64 * sc_d, mask=dmask, other=0.0)
        s_val = tl.load(sin_ptr + orig_b * ss_b + s.to(tl.int64) * ss_s + d_i64 * ss_d, mask=dmask, other=0.0)
    tl.store(out_c_ptrs, c_val, mask=dmask)
    tl.store(out_s_ptrs, s_val, mask=dmask)


def fused_pack_rope(
    cos: Tensor, sin: Tensor, gather_s: Tensor, active_batches: Tensor
) -> tuple[Tensor, Tensor]:
    """Pack RoPE ``(cos, sin)`` of shape ``(B or 1, S, D)`` into ``(B_r, S_r, D)`` in one Triton launch."""
    B_r, S_r = gather_s.shape
    D = cos.shape[-1]
    out_cos = torch.empty((B_r, S_r, D), dtype=cos.dtype, device=cos.device)
    out_sin = torch.empty((B_r, S_r, D), dtype=sin.dtype, device=sin.device)
    if B_r == 0 or S_r == 0:
        return out_cos, out_sin
    BD = max(16, pow2(D))
    with torch.cuda.device(cos.device):
        _pack_rope_kernel[(B_r * S_r,)](
            cos,
            sin,
            gather_s.contiguous().view(-1),
            active_batches.contiguous(),
            out_cos,
            out_sin,
            B_r,
            S_r,
            D,
            cos.stride(0),
            cos.stride(1),
            cos.stride(2),
            sin.stride(0),
            sin.stride(1),
            sin.stride(2),
            out_cos.stride(0),
            out_cos.stride(1),
            out_cos.stride(2),
            out_sin.stride(0),
            out_sin.stride(1),
            out_sin.stride(2),
            BROADCAST_B=cos.shape[0] == 1,
            BD=BD,
        )
    return out_cos, out_sin


@triton.jit
def _pack_4d_mask_kernel(
    mask_ptr,
    gather_s_ptr,
    active_b_ptr,
    neg_inf_ptr,
    out_ptr,
    B_r,
    S_r,
    sm_b,
    sm_q,
    sm_k,
    so_b,
    so_q,
    so_k,
    IS_BOOL: tl.constexpr,
    BROADCAST_B: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    k_blk = tl.program_id(1)
    rb = row // S_r
    q = row - rb * S_r
    k_offs = k_blk * BK + tl.arange(0, BK)
    k_in = k_offs < S_r

    q_s = tl.load(gather_s_ptr + row)
    k_s = tl.load(gather_s_ptr + rb * S_r + k_offs, mask=k_in, other=-1)

    both_real = k_in & (q_s >= 0) & (k_s >= 0)
    if BROADCAST_B:
        in_ptrs = mask_ptr + q_s.to(tl.int64) * sm_q + k_s.to(tl.int64) * sm_k
    else:
        orig_b = tl.load(active_b_ptr + rb).to(tl.int64)
        in_ptrs = mask_ptr + orig_b * sm_b + q_s.to(tl.int64) * sm_q + k_s.to(tl.int64) * sm_k
    out_ptrs = out_ptr + rb.to(tl.int64) * so_b + q.to(tl.int64) * so_q + k_offs.to(tl.int64) * so_k

    if IS_BOOL:
        val = tl.load(in_ptrs, mask=both_real, other=0) != 0
        # Padding query attends only to itself so SDPA never produces NaN.
        res = tl.where(both_real, val, (q_s < 0) & (k_offs == q))
        tl.store(out_ptrs, res, mask=k_in)
    else:
        neg_inf = tl.load(neg_inf_ptr)
        val = tl.load(in_ptrs, mask=both_real, other=neg_inf)
        zero_val = tl.zeros((BK,), dtype=tl.float32).to(out_ptr.dtype.element_ty)
        pad_val = tl.where((q_s < 0) & (k_offs == q), zero_val, neg_inf)
        res = tl.where(both_real, val, pad_val)
        tl.store(out_ptrs, res, mask=k_in)


def fused_pack_4d_mask(mask_4d: Tensor, gather_s: Tensor, active_batches: Tensor) -> Tensor:
    """Pack a 4D attention mask ``(B or 1, 1, S, S)`` into ``(B_r, 1, S_r, S_r)`` in one Triton launch."""
    assert mask_4d.ndim == 4 and mask_4d.shape[1] == 1, f"expected (B, 1, S, S), got {tuple(mask_4d.shape)}"
    B_r, S_r = gather_s.shape
    out = torch.empty((B_r, 1, S_r, S_r), dtype=mask_4d.dtype, device=mask_4d.device)
    if B_r == 0 or S_r == 0:
        return out
    is_bool = mask_4d.dtype == torch.bool
    neg_inf_t = (
        torch.zeros((1,), dtype=torch.bool, device=mask_4d.device)
        if is_bool
        else torch.tensor([torch.finfo(mask_4d.dtype).min], dtype=mask_4d.dtype, device=mask_4d.device)
    )
    BK = min(256, max(16, pow2(S_r)))
    with torch.cuda.device(mask_4d.device):
        _pack_4d_mask_kernel[(B_r * S_r, triton.cdiv(S_r, BK))](
            mask_4d,
            gather_s.contiguous().view(-1),
            active_batches.contiguous(),
            neg_inf_t,
            out,
            B_r,
            S_r,
            mask_4d.stride(0),
            mask_4d.stride(2),
            mask_4d.stride(3),
            out.stride(0),
            out.stride(2),
            out.stride(3),
            IS_BOOL=is_bool,
            BROADCAST_B=mask_4d.shape[0] == 1,
            BK=BK,
        )
    return out
