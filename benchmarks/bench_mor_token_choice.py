"""Benchmark MoR token-choice routing (forward + backward, bf16, CUDA):
1. Pure routing + aux balancing loss + z-loss: PyTorch vs Fused Triton.
2. Full token-choice compaction + dispatch overhead (2D batched and 1D flat):
   Naive official-MoR PyTorch (per-batch torch.where + pad_sequence + scatter_add)
   vs Vectorised PyTorch (`backend="pytorch"`)
   vs Fused Triton (`backend="triton"`).

python benchmarks/bench_mor_token_choice.py [--batch 8] [--seq 2048] [--hidden 2560] [--recursions 3]
"""

import argparse
import time

import torch
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils

from shared_delta_moe import (
    TokenChoiceRouter,
    token_choice_loop_batched,
    token_choice_loop_flat,
)
from shared_delta_moe.models.mor import token_choice_route_pytorch
from shared_delta_moe.triton_kernels.mor import fused_token_choice_route


def _naive_official_mor_batched(x: torch.Tensor, router: TokenChoiceRouter, cos: torch.Tensor, sin: torch.Tensor):
    """Reproduces the compaction/scatter pattern of raymin0223/mixture_of_recursions token_choice_router.py
    (per-batch torch.where + rnn_utils.pad_sequence + per-batch scatter_add/scatter), with the batch_idx bug fixed."""
    B, S, H = x.shape
    N_r = router.num_recursions
    logits = router.logits(x)
    probs = F.softmax(logits.float(), dim=-1) * router.alpha
    _, top_idx = torch.topk(probs, 1, dim=-1, sorted=False)
    weights = torch.gather(probs, dim=-1, index=top_idx)  # (B, S, 1)
    top_idx = top_idx.squeeze(-1)  # (B, S)

    final_x = x.clone()
    cur_x = x.clone()
    for r in range(N_r):
        batched_x, sel_b, sel_s = [], [], []
        for b in range(B):
            idx = torch.where(top_idx[b] >= r)[0]
            if idx.numel() == 0:
                continue
            sel_b.append(b)
            sel_s.append(idx)
            batched_x.append(cur_x[b, idx])
        if not batched_x:
            break
        packed = rnn_utils.pad_sequence(batched_x, batch_first=True, padding_value=0.0)
        new_b, new_s, _ = packed.shape
        D = cos.shape[-1]
        new_cos = torch.zeros((new_b, new_s, D), dtype=cos.dtype, device=cos.device)
        new_sin = torch.zeros((new_b, new_s, D), dtype=sin.dtype, device=sin.device)
        for i, b in enumerate(sel_b):
            ind = sel_s[i]
            s_len = ind.numel()
            new_cos[i, :s_len] = cos[b, ind]
            new_sin[i, :s_len] = sin[b, ind]

        # Identity stack (isolates pure MoR routing + compaction + RoPE + dispatch overhead)
        y = packed + 0.0 * new_cos[..., :1] + 0.0 * new_sin[..., :1]

        updates = cur_x.clone()
        for i, b in enumerate(sel_b):
            ind = sel_s[i]
            unpad_y = y[i, : ind.numel()]
            proc_d = top_idx[b, ind]
            fin = torch.where(proc_d == r)[0]
            if fin.numel() > 0:
                fin_tot = ind[fin]
                fin_src = (unpad_y[fin].float() * weights[b, fin_tot]).to(x.dtype)
                final_x[b] = torch.scatter_add(final_x[b], 0, fin_tot.view(-1, 1).expand(-1, H), fin_src)
            if r < N_r - 1:
                unfin = torch.where(proc_d > r)[0]
                if unfin.numel() > 0:
                    unfin_tot = ind[unfin]
                    updates[b] = torch.scatter(
                        cur_x[b], 0, unfin_tot.view(-1, 1).expand(-1, H), unpad_y[unfin].to(x.dtype)
                    )
        cur_x = updates

    P_i = probs.sum(dim=(0, 1)) / (B * S)
    ratio = torch.bincount(top_idx.reshape(-1), minlength=N_r).float() / (B * S)
    bal_loss = (N_r * ratio * P_i).sum()
    z_loss = torch.logsumexp(logits.float(), dim=-1).square().mean()
    return final_x, bal_loss, z_loss


def bench(fn, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_mb = (torch.cuda.max_memory_allocated() - base) / 1024**2
    return ms, peak_mb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--hidden", type=int, default=2560)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--recursions", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    print(f"{torch.cuda.get_device_name()}, B={a.batch}, S={a.seq}, H={a.hidden}, N_r={a.recursions}, bf16")

    # 1. Pure routing + aux losses + z-loss
    print("\n[1] Token-choice routing + balancing_loss + z_loss (fwd + bwd):")
    for T in (4096, 16384, 65536):
        logits = torch.randn(T, a.recursions, device=device, dtype=dtype, requires_grad=True)
        gw = torch.randn(T, device=device, dtype=torch.float32)

        def run_pt():
            logits.grad = None
            _, w, _, _, b, z = token_choice_route_pytorch(logits, compute_bal=True, compute_z=True)
            ((w * gw).sum() + 0.1 * b + 1e-5 * z).backward()

        def run_tr():
            logits.grad = None
            _, w, _, _, b, z = fused_token_choice_route(logits, compute_bal=True, compute_z=True)
            ((w * gw).sum() + 0.1 * b + 1e-5 * z).backward()

        ms_pt, mb_pt = bench(run_pt, iters=a.iters)
        ms_tr, mb_tr = bench(run_tr, iters=a.iters)
        print(f"  T={T:>6}: PyTorch {ms_pt:6.3f} ms ({mb_pt:6.1f} MB) | Triton {ms_tr:6.3f} ms ({mb_tr:6.1f} MB) | {ms_pt / ms_tr:5.2f}x")

    # 2. Full compaction + RoPE + dispatch + exit (fwd + bwd)
    print("\n[2] Full MoR routing + compaction + RoPE + step dispatch (fwd + bwd, identity stack):")
    x = torch.randn(a.batch, a.seq, a.hidden, device=device, dtype=dtype, requires_grad=True)
    dy = torch.randn_like(x)
    cos = torch.randn(a.batch, a.seq, a.head_dim, device=device, dtype=dtype)
    sin = torch.randn(a.batch, a.seq, a.head_dim, device=device, dtype=dtype)
    router = TokenChoiceRouter(a.hidden, a.recursions, device=device, dtype=torch.float32)

    def run_naive():
        x.grad = None
        router.zero_grad(set_to_none=True)
        y, b, z = _naive_official_mor_batched(x, router, cos, sin)
        loss = (y * dy).sum() + 0.1 * b + 1e-5 * z
        loss.backward()

    def run_bat_pt():
        x.grad = None
        router.zero_grad(set_to_none=True)
        out = token_choice_loop_batched(
            lambda h, r, ctx: h, x, router, position_embeddings=(cos, sin), backend="pytorch"
        )
        ((out.hidden_states * dy).sum() + 0.1 * out.route.balancing_loss + 1e-5 * out.route.z_loss).backward()

    def run_bat_tr():
        x.grad = None
        router.zero_grad(set_to_none=True)
        out = token_choice_loop_batched(
            lambda h, r, ctx: h, x, router, position_embeddings=(cos, sin), backend="triton"
        )
        ((out.hidden_states * dy).sum() + 0.1 * out.route.balancing_loss + 1e-5 * out.route.z_loss).backward()

    def run_flat_pt():
        x.grad = None
        router.zero_grad(set_to_none=True)
        out = token_choice_loop_flat(lambda h, r, ctx: h, x, router, backend="pytorch")
        ((out.hidden_states * dy).sum() + 0.1 * out.route.balancing_loss + 1e-5 * out.route.z_loss).backward()

    def run_flat_tr():
        x.grad = None
        router.zero_grad(set_to_none=True)
        out = token_choice_loop_flat(lambda h, r, ctx: h, x, router, backend="triton")
        ((out.hidden_states * dy).sum() + 0.1 * out.route.balancing_loss + 1e-5 * out.route.z_loss).backward()

    ms_nv, mb_nv = bench(run_naive, warmup=3, iters=a.iters)
    ms_bp, mb_bp = bench(run_bat_pt, iters=a.iters)
    ms_bt, mb_bt = bench(run_bat_tr, iters=a.iters)
    ms_fp, mb_fp = bench(run_flat_pt, iters=a.iters)
    ms_ft, mb_ft = bench(run_flat_tr, iters=a.iters)

    print(f"  Naive MoR (official style) : {ms_nv:7.3f} ms ({mb_nv:7.1f} MB) |  1.00x")
    print(f"  Batched 2D PyTorch         : {ms_bp:7.3f} ms ({mb_bp:7.1f} MB) | {ms_nv / ms_bp:5.2f}x vs naive")
    print(f"  Batched 2D Fused Triton    : {ms_bt:7.3f} ms ({mb_bt:7.1f} MB) | {ms_nv / ms_bt:5.2f}x vs naive ({ms_bp / ms_bt:4.2f}x vs PT)")
    print(f"  Flat 1D PyTorch            : {ms_fp:7.3f} ms ({mb_fp:7.1f} MB) | {ms_nv / ms_fp:5.2f}x vs naive")
    print(f"  Flat 1D Fused Triton       : {ms_ft:7.3f} ms ({mb_ft:7.1f} MB) | {ms_nv / ms_ft:5.2f}x vs naive ({ms_fp / ms_ft:4.2f}x vs PT)")


if __name__ == "__main__":
    main()
