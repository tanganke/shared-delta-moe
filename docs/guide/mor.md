# Mixture-of-Recursions (MoR) Token-Choice Routing

`models/mor.py`, `triton_kernels/mor.py`, and `models/qwen3_5/mor.py` implement **token-choice routing** from
[*Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation*](https://arxiv.org/abs/2507.10524)
(Bae et al., 2025), with both a pure PyTorch reference implementation and fused Triton CUDA operators.

## Algorithm

Each token $t$ is routed **once** at the start of the recursive block from its initial hidden state $\mathcal{H}_t^1$:

$$
z_t = \frac{1}{\tau} R(\mathcal{H}_t^1), \qquad
g_t = \alpha \, \mathcal{G}(z_t) \in \mathbb{R}^{N_r}, \qquad
d_t = \arg\max_{j \in \{0, \dots, N_r - 1\}} (g_{t, j} + b_j), \qquad
w_t = g_{t, d_t}
$$

- **Router architectures (`router_type`)**: `"linear"` (default), `"mlp"` ($2H$ hidden, GELU), `"wide_mlp"` ($4H$ hidden, GELU).
- **Activation (`router_func`)**: `"softmax"` (default $\alpha = 1.0$) or `"sigmoid"` (default $\alpha = 0.1$).
- **Depth execution**: Token $t$ traverses the shared stack $f$ for $d_t + 1$ recursion steps (active at every round $r \le d_t$), continuing unweighted at intermediate steps and exiting at $r = d_t$:

$$
\mathcal{H}_t^{(r+1)} = f(\mathcal{H}_t^{(r)}) \quad (r < d_t), \qquad
\mathcal{H}_t^{\text{final}} = \mathcal{H}_t^1 + w_t \, f(\mathcal{H}_t^{(d_t)})
$$

- **Load balancing (`balancing`)**:
  - `"loss"`: Switch-style balancing loss $\mathcal{L}_{\text{bal}} = N_r \sum_i \mathrm{ratio}_i P_i$ (for `"sigmoid"`, probabilities are normalised across depths inside $\mathcal{L}_{\text{bal}}$ so load is redistributed instead of driving logits to $-\infty$).
  - `"loss_free"`: DeepSeek-V3 bias balancing ($b_i \leftarrow b_i + u\,\mathrm{sign}(1/N_r - \mathrm{ratio}_i)$ via `router.update_bias(ratio)`); $b$ affects depth selection only and stays in `float32` even under `.to(torch.bfloat16)`.
  - `"none"`: No auxiliary balancing.
- **Router z-loss (`z_loss=True`)**: $\mathcal{L}_z = \frac{1}{T_{\text{valid}}} \sum_t (\log \sum_j e^{z_{t,j}})^2$.
- **Metrics**: `max_vio(balancing_ratio)` and `routing_entropy(balancing_ratio)` (Appendix F.2 of the paper).

## Usage

### Token-wise / `DeltaMoE` / `HierDeltaMoE` stacks (1D ragged flat mode, 0% padding waste)

```python
from shared_delta_moe import DeltaMoE, TokenChoiceRecursionBlock

blk = TokenChoiceRecursionBlock(
    delta_moe, hidden=2560, num_recursions=3,
    mode="flat", router_func="softmax", balancing="loss", z_loss=True, backend="auto",
)
out = blk(x, valid_mask=attention_mask)
loss = task_loss(out.hidden_states) + 0.1 * out.route.balancing_loss + 1e-5 * out.route.z_loss
```

### Qwen3.5 integration (2D batched mode + recursion-wise selective KV caching)

```python
from shared_delta_moe.models.qwen3_5.mor import mor_token_choice_layers

mor_token_choice_layers(model, start=28, size=4, num_recursions=3, balancing="loss", z_loss=True)
out = model(input_ids, attention_mask=attention_mask)
loss = out.loss + 0.1 * model.model.mor_aux + 1e-5 * model.model.mor_z_loss
```

For `batch_size == 1`, `model.generate(use_cache=True)` and chunked prefill perform exact recursion-wise selective KV
and linear-attention caching: round $r$ caches only tokens with $d_t \ge r$ and matches the full forward pass.

## Optimised Triton operators (`triton_kernels/mor.py`)

`backend="auto"` (default) dispatches to fused Triton kernels on CUDA ($N_r \le 64$) and pure PyTorch otherwise (`backend="pytorch"` / `"triton"` select explicitly):

1. **`fused_token_choice_route`**: Single-pass forward + recomputing backward over `(T, N_r)` logits (activation, bias, top-1, unbiased weight, masked Switch loss, masked z-loss, histogram) without materialising `(T, N_r)` probabilities in HBM.
2. **Vectorised / Triton routing-plan builders (`build_mor_plan_flat`, `build_mor_plan_batched`)**: Replace per-batch `torch.where` + `pad_sequence` loops ($3 B N_r$ CUDA syncs) with a single tiny $(N_r,)$ host read.
3. **Direct exit-or-compact step dispatch (`_step_dispatch_loop`, `fused_mor_step_dispatch`)**: Routes exiting tokens directly into `final_x` (zero atomics) and continuing tokens directly into round $r + 1$'s compacted input buffer (eliminating the full-sequence `updates` scatter-then-gather round-trip); backward computes $\partial L / \partial w_t$ in float32 registers with zero atomics.
4. **`fused_pack_rope` / `fused_pack_4d_mask`**: Single-launch 2D RoPE and causal-mask compaction.

### H200 benchmark (`benchmarks/bench_mor_token_choice.py`, bf16, forward + backward)

Routing + compaction + RoPE + step dispatch overhead (identity stack):

| Config | Naive MoR (official style) | Batched 2D PyTorch | Batched 2D Triton | Flat 1D PyTorch | Flat 1D Triton |
|---|---:|---:|---:|---:|---:|
| `B=8, S=2048, H=2560, N_r=3` | 21.97 ms (663 MB) | 4.89 ms (694 MB) | **1.73 ms (400 MB)** · 12.7x | 4.23 ms (615 MB) | **1.51 ms (400 MB)** · 14.6x |
| `B=16, S=2048, H=4096, N_r=4` | 116.53 ms (2088 MB) | 12.47 ms (2248 MB) | **3.92 ms (1299 MB)** · 29.7x | 10.75 ms (1862 MB) | **3.73 ms (1282 MB)** · 31.3x |
