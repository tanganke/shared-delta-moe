r"""Token-choice routing from *Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level
Computation* (Bae et al., 2025, arXiv:2507.10524).

Each token :math:`t` is scored once at the start of the recursive block from its initial hidden state
:math:`\mathcal{H}_t^1`:

.. math::

   z_t = \frac{1}{\tau}\, R(\mathcal{H}_t^1), \qquad
   g_t = \alpha\, \mathcal{G}(z_t) \in \mathbb{R}^{N_r}, \qquad
   d_t = \arg\max_{j \in \{0, \dots, N_r - 1\}} (g_{t, j} + b_j), \qquad
   w_t = g_{t, d_t},

where :math:`\mathcal{G}` is ``softmax`` (default :math:`\alpha = 1.0`) or ``sigmoid`` (default :math:`\alpha = 0.1`),
and :math:`b` is the non-gradient bias used only for depth selection under DeepSeek-V3 loss-free balancing
(``balancing="loss_free"``). Token :math:`t` runs through the shared recursion stack :math:`f` for :math:`d_t + 1`
steps (active at every round :math:`r \le d_t`) and exits upon completing round :math:`r = d_t`:

.. math::

   \mathcal{H}_t^{(r+1)} = f(\mathcal{H}_t^{(r)}), \quad r < d_t, \qquad
   \mathcal{H}_t^{\text{final}} = \mathcal{H}_t^1 + w_t \, f(\mathcal{H}_t^{(d_t)}),

with optional unweighted exit (:math:`w_t \equiv 1`) and optional omission of the outer residual
(:math:`\text{residual=False}`).

Two implementations share the exact same mathematical specification and API:

- ``backend="pytorch"``: vectorised pure PyTorch reference (CPU or CUDA, arbitrary :math:`N_r`).
- ``backend="triton"``: fused Triton kernels (``triton_kernels/mor.py``) for routing (single-pass forward + recomputing
  backward), direct exit-or-compact step dispatch (eliminating the intermediate full-sequence ``updates`` buffer and
  scatter-then-gather round-trip, zero atomics in forward and backward), and 2D RoPE / mask packing.
- ``backend="auto"`` (default): selects ``"triton"`` on CUDA when Triton is available and :math:`N_r \le 64`, else
  ``"pytorch"``.
"""

from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..constants import HAS_TRITON
from ..ops import replay

ROUTER_TYPES = ("linear", "mlp", "wide_mlp")
ROUTER_FUNCS = ("softmax", "sigmoid")
BALANCING_MODES = ("loss", "loss_free", "none")
GATING_MODES = ("weighted", "unweighted")
BACKENDS = ("auto", "pytorch", "triton")
MAX_TRITON_RECURSIONS = 64


class TokenChoiceRouteResult(NamedTuple):
    """Output of token-choice routing for one forward pass.

    Attributes:
        depths: ``(...,)`` int64 assigned recursion depth in ``0 .. num_recursions - 1`` (0 = 1 recursion pass).
        weights: ``(...,)`` float32 unbiased gating weight :math:`w_t = g_{t, d_t}`.
        counts: ``(N_r,)`` int64 valid token count per assigned depth.
        balancing_ratio: ``(N_r,)`` float32 empirical fraction of valid tokens per assigned depth.
        balancing_loss: Scalar float32 Switch-style balancing loss :math:`N_r \\sum_i \\text{ratio}_i P_i`, or None.
        z_loss: Scalar float32 ST-MoE router z-loss :math:`\\frac{1}{T} \\sum_t (\\log\\sum_j e^{z_{t,j}})^2`, or None.
    """

    depths: Tensor
    weights: Tensor
    counts: Tensor
    balancing_ratio: Tensor
    balancing_loss: Tensor | None
    z_loss: Tensor | None


class TokenChoiceOutput(NamedTuple):
    """Output of a token-choice recursive loop."""

    hidden_states: Tensor
    route: TokenChoiceRouteResult


class FlatStepContext(NamedTuple):
    """Metadata passed to ``stack(h_active, round_idx, ctx)`` in 1D ragged (flat) mode."""

    round_idx: int
    orig_indices: Tensor  # (T_r,) int32 original flat token positions
    cu_seqlens: Tensor | None  # (B + 1,) int32 cumulative sequence lengths when input was 3D (B, S, H)


class BatchedStepContext(NamedTuple):
    """Compacted metadata passed to ``stack(h_packed, round_idx, ctx)`` in 2D padded (batched) mode."""

    round_idx: int
    active_batches: Tensor  # (B_r,) int32 original batch indices
    seq_lens: Tensor  # (B_r,) int32 valid token count per active batch row
    gather_s: Tensor  # (B_r, S_r) int32 original sequence positions (-1 for padding)
    attention_mask: Tensor | None
    position_embeddings: tuple[Tensor, Tensor] | None
    position_ids: Tensor | None
    cache_position: Tensor | None


# --------------------------------------------------------------------------------------------- metrics


def max_vio(balancing_ratio: Tensor) -> Tensor:
    r"""Maximum load violation (Appendix F.2 of MoR / Wang et al., 2024):

    .. math::

       \mathrm{MaxVio} = \frac{\max_i \mathrm{ratio}_i - 1 / N_r}{1 / N_r} = N_r \max_i \mathrm{ratio}_i - 1.

    Returns 0 when perfectly balanced.
    """
    n_r = balancing_ratio.shape[-1]
    return float(n_r) * balancing_ratio.float().max() - 1.0


def routing_entropy(balancing_ratio: Tensor, eps: float = 1e-10) -> Tensor:
    r"""Shannon entropy of the depth assignment distribution:
    :math:`H = -\sum_{i=1}^{N_r} \bar{p}_i \log(\bar{p}_i + \epsilon)`."""
    p = balancing_ratio.float()
    return -(p * torch.log(p + eps)).sum()


# --------------------------------------------------------------------------------------------- backend selection


def _resolve_backend(backend: str, x: Tensor, num_recursions: int) -> Literal["pytorch", "triton"]:
    assert backend in BACKENDS, f"backend must be one of {BACKENDS}, got {backend!r}"
    if backend == "pytorch":
        return "pytorch"
    if backend == "triton":
        assert x.is_cuda, "triton backend requires a CUDA tensor"
        assert HAS_TRITON, "triton backend requires triton to be installed"
        assert num_recursions <= MAX_TRITON_RECURSIONS, (
            f"triton backend supports num_recursions <= {MAX_TRITON_RECURSIONS}, got {num_recursions}"
        )
        return "triton"
    if x.is_cuda and HAS_TRITON and num_recursions <= MAX_TRITON_RECURSIONS:
        return "triton"
    return "pytorch"


# --------------------------------------------------------------------------------------------- PyTorch routing


def token_choice_route_pytorch(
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
    """Pure PyTorch reference implementation of MoR token-choice routing over flattened ``logits`` ``(T, N_r)``."""
    assert logits.ndim == 2
    T, N_r = logits.shape
    device = logits.device
    z = logits.float() / temp

    mask_bool: Tensor | None = None
    if valid_mask is not None:
        mask_bool = valid_mask.reshape(-1).ne(0).to(device=device)
        assert mask_bool.shape[0] == T, f"valid_mask length {mask_bool.shape[0]} != tokens {T}"
        # Sanitise masked-out logits upfront so NaN/Inf padding never leaks into weights, bal_loss, z_loss, or grads.
        z = torch.where(mask_bool.unsqueeze(-1), z, torch.zeros((), dtype=z.dtype, device=device))

    if router_func == "sigmoid":
        sig = torch.sigmoid(z)
        probs = sig * alpha
    else:
        sig = None
        probs = F.softmax(z, dim=-1) * alpha

    if replay_depths is not None:
        depths = replay_depths.reshape(-1).to(dtype=torch.int64, device=device)
        assert depths.shape[0] == T, f"replay_depths length {depths.shape[0]} != tokens {T}"
    elif force_max_depth:
        depths = torch.full((T,), N_r - 1, dtype=torch.int64, device=device)
        if mask_bool is not None:
            depths = torch.where(mask_bool, depths, torch.zeros_like(depths))
    else:
        if bias is not None:
            bias_f = bias.reshape(-1).to(device=device, dtype=torch.float32)
            assert bias_f.shape[0] == N_r, f"bias length {bias_f.shape[0]} != num_recursions {N_r}"
            scores = probs + bias_f.unsqueeze(0)
        else:
            scores = probs
        depths = scores.argmax(dim=-1)
        if mask_bool is not None:
            depths = torch.where(mask_bool, depths, torch.zeros_like(depths))

    weights = probs.gather(-1, depths.unsqueeze(-1)).squeeze(-1)

    if mask_bool is None:
        counts = torch.bincount(depths, minlength=N_r).to(torch.int64)
        denom = torch.tensor(max(T, 1), dtype=torch.float32, device=device)
        ratio = counts.float() / denom
        bal_loss: Tensor | None = None
        if compute_bal:
            if sig is not None:
                # Normalise across depths so Switch balancing redistributes load instead of pushing all logits to -inf.
                p_bal = sig / sig.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            else:
                p_bal = probs
            p_mean = p_bal.sum(dim=0) / denom
            bal_loss = float(N_r) * (ratio.detach() * p_mean).sum()
        z_loss: Tensor | None = None
        if compute_z:
            lse = torch.logsumexp(z, dim=-1)
            z_loss = lse.square().sum() / denom
    else:
        denom = mask_bool.float().sum().clamp_min(1.0)
        oh = F.one_hot(depths, N_r).to(torch.int64)
        counts = (oh * mask_bool.to(torch.int64).unsqueeze(-1)).sum(dim=0)
        ratio = counts.float() / denom
        bal_loss = None
        if compute_bal:
            if sig is not None:
                p_bal = sig / sig.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            else:
                p_bal = probs
            p_mean = torch.where(mask_bool.unsqueeze(-1), p_bal, torch.zeros((), dtype=p_bal.dtype, device=device)).sum(dim=0) / denom
            bal_loss = float(N_r) * (ratio.detach() * p_mean).sum()
        z_loss = None
        if compute_z:
            lse = torch.logsumexp(z, dim=-1)
            z_loss = torch.where(mask_bool, lse.square(), torch.zeros((), dtype=lse.dtype, device=device)).sum() / denom

    return depths, weights, counts, ratio, bal_loss, z_loss


# --------------------------------------------------------------------------------------------- Router module


class TokenChoiceRouter(nn.Module):
    r"""MoR token-choice router predicting each token's recursion depth from its initial hidden state.

    Args:
        hidden: Hidden size :math:`H`.
        num_recursions: Number of recursion depths :math:`N_r \ge 1`.
        router_type: ``"linear"`` (default), ``"mlp"`` (hidden :math:`2H`, GELU), or ``"wide_mlp"`` (hidden :math:`4H`, GELU).
        router_hidden: Optional explicit hidden width for ``"mlp"`` / ``"wide_mlp"``.
        router_func: ``"softmax"`` (default) or ``"sigmoid"``.
        alpha: Post-activation scaling factor (defaults to ``1.0`` for softmax, ``0.1`` for sigmoid).
        temp: Logit temperature :math:`\tau > 0` (default ``1.0``).
        balancing: ``"loss"`` (Switch balancing loss), ``"loss_free"`` (DeepSeek-V3 bias), or ``"none"``.
        z_loss: Whether to compute ST-MoE router z-loss (default ``True``).
        gating: ``"weighted"`` (multiply exit state by :math:`w_t`) or ``"unweighted"``.
        residual: Whether to add the initial loop input :math:`\mathcal{H}_t^1` at exit (default ``True``, paper Eq. 2.2).
        bias: Bias term on router linear layers (default ``False``).
        router_norm_eps: Optional RMSNorm epsilon applied to router input (``None`` = unnormalised, as in the paper).
        bias_update_rate: Bias step size :math:`u` for ``balancing="loss_free"`` (default ``0.001``).
        init_std: Gaussian initialisation std for router weights (default ``0.02``).
        device: Parameter device.
        dtype: Parameter dtype (default float32 for stable routing).
    """

    router_bias: Tensor | None

    def __init__(
        self,
        hidden: int,
        num_recursions: int,
        *,
        router_type: str = "linear",
        router_hidden: int | None = None,
        router_func: str = "softmax",
        alpha: float | None = None,
        temp: float = 1.0,
        balancing: str = "loss",
        z_loss: bool = True,
        gating: str = "weighted",
        residual: bool = True,
        anchor_residual: bool = False,
        residual_scale_init: float = 0.02,
        bias: bool = False,
        router_norm_eps: float | None = None,
        bias_update_rate: float = 0.001,
        init_std: float = 0.02,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        assert num_recursions >= 1, f"num_recursions must be >= 1, got {num_recursions}"
        assert router_type in ROUTER_TYPES, f"router_type must be in {ROUTER_TYPES}"
        assert router_func in ROUTER_FUNCS, f"router_func must be in {ROUTER_FUNCS}"
        assert balancing in BALANCING_MODES, f"balancing must be in {BALANCING_MODES}"
        assert gating in GATING_MODES, f"gating must be in {GATING_MODES}"
        assert temp > 0, f"temp must be > 0, got {temp}"

        self.hidden = hidden
        self.num_recursions = num_recursions
        self.router_type = router_type
        self.router_func = router_func
        self.alpha = (1.0 if router_func == "softmax" else 0.1) if alpha is None else float(alpha)
        self.temp = float(temp)
        self.balancing = balancing
        self.use_z_loss = z_loss
        self.gating = gating
        self.residual = residual
        self.anchor_residual = bool(anchor_residual)
        self.residual_scale_init = float(residual_scale_init)
        self.router_norm_eps = router_norm_eps
        self.bias_update_rate = float(bias_update_rate)

        kw: dict[str, Any] = {"device": device, "dtype": dtype}
        if router_type == "linear":
            self.net: nn.Module = nn.Linear(hidden, num_recursions, bias=bias, **kw)
        else:
            mult = 2 if router_type == "mlp" else 4
            mid = router_hidden if router_hidden is not None else hidden * mult
            self.net = nn.Sequential(
                nn.Linear(hidden, mid, bias=bias, **kw),
                nn.GELU(),
                nn.Linear(mid, num_recursions, bias=bias, **kw),
            )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=init_std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        if balancing == "loss_free":
            self.register_buffer("router_bias", torch.zeros(num_recursions, dtype=torch.float32, device=device))
        else:
            self.register_buffer("router_bias", None)

        if self.anchor_residual and num_recursions > 1:
            self.residual_scales: nn.Parameter | None = nn.Parameter(
                torch.full((num_recursions - 1,), self.residual_scale_init, dtype=torch.float32, device=device)
            )
        else:
            self.register_parameter("residual_scales", None)

    def _apply(self, fn: Any, recurse: bool = True) -> "TokenChoiceRouter":
        super()._apply(fn, recurse=recurse)
        if self.router_bias is not None and self.router_bias.dtype != torch.float32:
            self.router_bias = self.router_bias.float()
        return self

    def _router_input(self, x: Tensor) -> Tensor:
        if self.router_norm_eps is None:
            return x
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + self.router_norm_eps)).to(x.dtype)

    def logits(self, x: Tensor) -> Tensor:
        """Compute raw router logits ``(..., N_r)`` in the router's parameter dtype."""
        w = next(self.net.parameters())
        inp = self._router_input(x).to(w.dtype)
        return self.net(inp)

    @torch.no_grad()
    def update_bias(self, balancing_ratio: Tensor, u: float | None = None) -> None:
        r"""Loss-free balancing bias update (Wang et al., 2024; MoR Appendix A.2):

        .. math::

           e_i = \frac{1}{N_r} - \mathrm{ratio}_i, \qquad b_i \leftarrow b_i + u \, \mathrm{sign}(e_i).

        Call after each optimiser step (on the global / accumulated ``balancing_ratio``).
        """
        if self.router_bias is None:
            return
        rate = self.bias_update_rate if u is None else float(u)
        ratio = balancing_ratio.to(device=self.router_bias.device, dtype=torch.float32)
        target = 1.0 / float(self.num_recursions)
        self.router_bias.add_(rate * torch.sign(target - ratio))

    def route_inference(
        self,
        x: Tensor,
        *,
        force_max_depth: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """CUDA-graph-safe inference-only routing returning ``(depths, weights)`` with zero host syncs."""
        prefix_shape = x.shape[:-1]
        logits = self.logits(x.reshape(-1, x.shape[-1])).float() / self.temp
        probs = (
            torch.sigmoid(logits) * self.alpha
            if self.router_func == "sigmoid"
            else F.softmax(logits, dim=-1) * self.alpha
        )
        if force_max_depth:
            depths = torch.full((logits.shape[0],), self.num_recursions - 1, dtype=torch.int64, device=x.device)
        else:
            scores = probs + self.router_bias.unsqueeze(0) if self.router_bias is not None else probs
            depths = scores.argmax(dim=-1)
        weights = probs.gather(-1, depths.unsqueeze(-1)).squeeze(-1)
        return depths.view(prefix_shape), weights.view(prefix_shape)

    def route(
        self,
        x: Tensor,
        *,
        valid_mask: Tensor | None = None,
        force_max_depth: bool = False,
        backend: str = "auto",
    ) -> TokenChoiceRouteResult:
        """Route every token in ``x`` ``(..., H)`` to a recursion depth in ``0 .. N_r - 1``."""
        prefix_shape = x.shape[:-1]
        flat_x = x.reshape(-1, x.shape[-1])
        logits_2d = self.logits(flat_x)
        mode = _resolve_backend(backend, logits_2d, self.num_recursions)

        compute_bal = self.balancing == "loss"
        compute_z = self.use_z_loss
        bias = self.router_bias if self.balancing == "loss_free" else None

        return self._route_from_logits(
            logits_2d,
            prefix_shape=prefix_shape,
            bias=bias,
            valid_mask=valid_mask,
            force_max_depth=force_max_depth,
            compute_bal=compute_bal,
            compute_z=compute_z,
            mode=mode,
        )

    def _route_from_logits(
        self,
        logits_2d: Tensor,
        *,
        prefix_shape: torch.Size,
        bias: Tensor | None,
        valid_mask: Tensor | None,
        force_max_depth: bool,
        compute_bal: bool,
        compute_z: bool,
        mode: Literal["pytorch", "triton"],
    ) -> TokenChoiceRouteResult:
        from ..ops import _checkpoint_frame

        replay_depths: Tensor | None = None
        if torch.is_grad_enabled() and _checkpoint_frame() is not None:
            def _pick() -> Tensor:
                z = logits_2d.detach().float() / self.temp
                p = torch.sigmoid(z) * self.alpha if self.router_func == "sigmoid" else F.softmax(z, dim=-1) * self.alpha
                if force_max_depth:
                    d = torch.full((logits_2d.shape[0],), self.num_recursions - 1, dtype=torch.int64, device=logits_2d.device)
                else:
                    s = p + bias.float().unsqueeze(0) if bias is not None else p
                    d = s.argmax(dim=-1)
                if valid_mask is not None:
                    m = valid_mask.reshape(-1).ne(0).to(device=logits_2d.device)
                    d = torch.where(m, d, torch.zeros_like(d))
                return d

            replay_depths = replay(self, logits_2d, _pick)

        if mode == "triton":
            from ..triton_kernels.mor import fused_token_choice_route

            depths, weights, counts, ratio, bal_loss, z_loss = fused_token_choice_route(
                logits_2d,
                bias=bias,
                valid_mask=valid_mask,
                replay_depths=replay_depths,
                temp=self.temp,
                alpha=self.alpha,
                router_func=self.router_func,
                compute_bal=compute_bal,
                compute_z=compute_z,
                force_max_depth=force_max_depth,
            )
        else:
            depths, weights, counts, ratio, bal_loss, z_loss = token_choice_route_pytorch(
                logits_2d,
                bias=bias,
                valid_mask=valid_mask,
                replay_depths=replay_depths,
                temp=self.temp,
                alpha=self.alpha,
                router_func=self.router_func,
                compute_bal=compute_bal,
                compute_z=compute_z,
                force_max_depth=force_max_depth,
            )

        return TokenChoiceRouteResult(
            depths=depths.view(prefix_shape),
            weights=weights.view(prefix_shape),
            counts=counts,
            balancing_ratio=ratio,
            balancing_loss=bal_loss,
            z_loss=z_loss,
        )


# --------------------------------------------------------------------------------------------- PyTorch compaction / dispatch


def _pack_rope_pytorch(
    cos: Tensor, sin: Tensor, gather_s: Tensor, active_batches: Tensor
) -> tuple[Tensor, Tensor]:
    B_r, S_r = gather_s.shape
    D = cos.shape[-1]
    safe_s = gather_s.clamp_min(0).long()
    valid = (gather_s >= 0).unsqueeze(-1)
    if cos.shape[0] == 1:
        c = cos[0].index_select(0, safe_s.reshape(-1)).view(B_r, S_r, D)
        s = sin[0].index_select(0, safe_s.reshape(-1)).view(B_r, S_r, D)
    else:
        b = active_batches.long().unsqueeze(1).expand(B_r, S_r)
        c = cos[b, safe_s]
        s = sin[b, safe_s]
    zero_c = torch.zeros((), dtype=cos.dtype, device=cos.device)
    zero_s = torch.zeros((), dtype=sin.dtype, device=sin.device)
    return torch.where(valid, c, zero_c), torch.where(valid, s, zero_s)


def _pack_2d_mask_pytorch(mask_2d: Tensor, gather_s: Tensor, active_batches: Tensor) -> Tensor:
    B_r, S_r = gather_s.shape
    safe_s = gather_s.clamp_min(0).long()
    valid = gather_s >= 0
    if mask_2d.shape[0] == 1:
        gathered = mask_2d[0].index_select(0, safe_s.reshape(-1)).view(B_r, S_r)
    else:
        b = active_batches.long().unsqueeze(1).expand(B_r, S_r)
        gathered = mask_2d[b, safe_s]
    zero = torch.zeros((), dtype=mask_2d.dtype, device=mask_2d.device)
    return torch.where(valid, gathered, zero)


def _pack_4d_mask_pytorch(mask_4d: Tensor, gather_s: Tensor, active_batches: Tensor) -> Tensor:
    assert mask_4d.ndim == 4 and mask_4d.shape[1] == 1, f"expected (B, 1, S, S), got {tuple(mask_4d.shape)}"
    B_r, S_r = gather_s.shape
    safe_s = gather_s.clamp_min(0).long()
    q_valid = gather_s >= 0  # (B_r, S_r)
    both_valid = q_valid.unsqueeze(2) & q_valid.unsqueeze(1)  # (B_r, S_r, S_r)
    q_idx = safe_s.unsqueeze(2).expand(B_r, S_r, S_r)
    k_idx = safe_s.unsqueeze(1).expand(B_r, S_r, S_r)
    if mask_4d.shape[0] == 1:
        gathered = mask_4d[0, 0][q_idx, k_idx]
    else:
        b_idx = active_batches.long().view(B_r, 1, 1).expand(B_r, S_r, S_r)
        gathered = mask_4d[b_idx, 0, q_idx, k_idx]
    diag = torch.eye(S_r, dtype=torch.bool, device=mask_4d.device).unsqueeze(0)
    pad_diag = (~q_valid).unsqueeze(2) & diag
    if mask_4d.dtype == torch.bool:
        out = torch.where(both_valid, gathered, pad_diag)
    else:
        neg_inf = torch.tensor(torch.finfo(mask_4d.dtype).min, dtype=mask_4d.dtype, device=mask_4d.device)
        zero = torch.zeros((), dtype=mask_4d.dtype, device=mask_4d.device)
        pad_val = torch.where(pad_diag, zero, neg_inf)
        out = torch.where(both_valid, gathered, pad_val)
    return out.unsqueeze(1)


def _pack_pos_or_cache_pytorch(t: Tensor, gather_s: Tensor, active_batches: Tensor) -> Tensor:
    B_r, S_r = gather_s.shape
    safe_s = gather_s.clamp_min(0).long()
    valid = gather_s >= 0
    if t.ndim == 1:
        gathered = t.index_select(0, safe_s.reshape(-1)).view(B_r, S_r)
    elif t.ndim == 2:
        if t.shape[0] == 1:
            gathered = t[0].index_select(0, safe_s.reshape(-1)).view(B_r, S_r)
        else:
            b = active_batches.long().unsqueeze(1).expand(B_r, S_r)
            gathered = t[b, safe_s]
    elif t.ndim == 3:
        # e.g. Qwen3.5 3D mRoPE position_ids (3 or 4, B, S)
        K = t.shape[0]
        if t.shape[1] == 1:
            gathered = t[:, 0].index_select(1, safe_s.reshape(-1)).view(K, B_r, S_r)
        else:
            b = active_batches.long().view(1, B_r, 1).expand(K, B_r, S_r)
            gathered = t[torch.arange(K, device=t.device).view(K, 1, 1), b, safe_s.unsqueeze(0).expand(K, B_r, S_r)]
        return torch.where(valid.unsqueeze(0), gathered, torch.zeros((), dtype=t.dtype, device=t.device))
    else:
        raise ValueError(f"Unsupported position/cache tensor ndim={t.ndim}")
    return torch.where(valid, gathered, torch.zeros((), dtype=t.dtype, device=t.device))


# --------------------------------------------------------------------------------------------- Flat 1D loop


def token_choice_loop_flat(
    stack: Callable[[Tensor, int, FlatStepContext], Tensor],
    x: Tensor,
    router: TokenChoiceRouter,
    *,
    valid_mask: Tensor | None = None,
    force_max_depth: bool = False,
    backend: str = "auto",
) -> TokenChoiceOutput:
    r"""Run MoR token-choice routing in 1D ragged (flat) mode with zero padding waste.

    Ideal for token-wise stacks (``DeltaMoE``, ``HierDeltaMoE``, MLPs) or variable-length FlashAttention (when ``x`` is
    3D ``(B, S, H)``, ``ctx.cu_seqlens`` provides per-round cumulative sequence lengths).

    Args:
        stack: ``stack(h_active, round_idx, ctx)`` mapping ``(T_r, H) -> (T_r, H)``.
        x: Input hidden states ``(T, H)`` or ``(B, S, H)``.
        router: ``TokenChoiceRouter`` deciding each token's depth.
        valid_mask: Optional ``(...,)`` mask (nonzero = real token, 0 = padding).
        force_max_depth: If True, assign every valid token to ``num_recursions - 1`` (warmup).
        backend: ``"auto"``, ``"pytorch"``, or ``"triton"``.

    Returns:
        ``TokenChoiceOutput(hidden_states, route)`` with ``hidden_states`` matching ``x.shape``.
    """
    orig_shape = x.shape
    H = orig_shape[-1]
    batch_shape = (orig_shape[0], orig_shape[1]) if x.ndim == 3 else None
    x_flat = x.reshape(-1, H)
    T = x_flat.shape[0]
    mode = _resolve_backend(backend, x_flat, router.num_recursions)

    route = router.route(x, valid_mask=valid_mask, force_max_depth=force_max_depth, backend=mode)
    if T == 0:
        return TokenChoiceOutput(hidden_states=x.clone(), route=route)

    depths_flat = route.depths.reshape(-1)
    weights_flat = route.weights.reshape(-1)
    weighted = router.gating == "weighted"
    residual = router.residual

    if mode == "triton":
        from ..triton_kernels.mor import _step_dispatch_loop, build_mor_plan_flat

        plan = build_mor_plan_flat(depths_flat, router.num_recursions, counts=route.counts, batch_shape=batch_shape)
        final_acc = torch.empty_like(x_flat)
        cur_x = x_flat
        num_active = len(plan.orig_indices)
        for r in range(num_active):
            ctx = FlatStepContext(
                round_idx=r,
                orig_indices=plan.orig_indices[r],
                cu_seqlens=plan.cu_seqlens[r] if plan.cu_seqlens is not None else None,
            )
            y_r = stack(cur_x, r, ctx)
            n_next = plan.active_counts[r + 1] if (r + 1) < num_active else 0
            final_acc, cur_x = _step_dispatch_loop(
                y_r,
                weights_flat,
                x_flat,
                final_acc,
                plan.orig_indices[r],
                plan.next_positions[r],
                n_next,
                zero_init_next=False,
                weighted=weighted,
                residual=residual,
                is_first_round=(r == 0),
            )
        return TokenChoiceOutput(hidden_states=final_acc.view(orig_shape), route=route)

    # Pure PyTorch reference path (vectorised, zero per-batch Python loops, clean autograd without in-place mutation).
    device = x_flat.device
    counts = route.counts
    active_counts = counts.flip(0).cumsum(0).flip(0).tolist()
    if active_counts:
        active_counts[0] = T  # invalid masked tokens have depth 0 and always exit at round 0
    cu_all: list[Tensor] | None = None
    if batch_shape is not None:
        B, S = batch_shape
        d2 = depths_flat.view(B, S)
        cu_all = []
        for r in range(router.num_recursions):
            if active_counts[r] == 0:
                break
            lens = (d2 >= r).sum(dim=1, dtype=torch.int32)
            cu = torch.zeros(B + 1, dtype=torch.int32, device=device)
            cu[1:] = torch.cumsum(lens, dim=0)
            cu_all.append(cu)

    final_x = x_flat.clone() if residual else torch.zeros_like(x_flat)
    cur_x = x_flat
    cur_orig = torch.arange(T, dtype=torch.int64, device=device)
    cur_depths = depths_flat

    for r in range(router.num_recursions):
        if active_counts[r] == 0:
            break
        ctx = FlatStepContext(
            round_idx=r,
            orig_indices=cur_orig.to(torch.int32),
            cu_seqlens=cu_all[r] if cu_all is not None else None,
        )
        y_r = stack(cur_x, r, ctx)

        exiting = cur_depths == r
        if exiting.any():
            exit_orig = cur_orig[exiting]
            exit_y = y_r[exiting]
            if weighted:
                exit_w = weights_flat[exit_orig].unsqueeze(-1)
                exit_src = (exit_y.float() * exit_w).to(x_flat.dtype)
            else:
                exit_src = exit_y.to(x_flat.dtype)
            final_x = final_x.index_add(0, exit_orig, exit_src)

        if r + 1 < router.num_recursions and active_counts[r + 1] > 0:
            cont = cur_depths > r
            cur_x = y_r[cont]
            cur_orig = cur_orig[cont]
            cur_depths = cur_depths[cont]
        else:
            break

    return TokenChoiceOutput(hidden_states=final_x.view(orig_shape), route=route)


# --------------------------------------------------------------------------------------------- Batched 2D loop


def token_choice_loop_batched(
    stack: Callable[[Tensor, int, BatchedStepContext], Tensor],
    x: Tensor,
    router: TokenChoiceRouter,
    *,
    attention_mask: Tensor | None = None,
    position_embeddings: tuple[Tensor, Tensor] | None = None,
    position_ids: Tensor | None = None,
    cache_position: Tensor | None = None,
    valid_mask: Tensor | None = None,
    force_max_depth: bool = False,
    drop_empty_batches: bool = True,
    backend: str = "auto",
) -> TokenChoiceOutput:
    r"""Run MoR token-choice routing in 2D padded (batched) mode for standard Transformer stacks.

    Round 0 runs directly on ``x`` ``(B, S, H)`` with the original masks and position embeddings (zero compaction
    overhead). Each later round :math:`r \ge 1` compacts active tokens (:math:`d_t \ge r`) into ``(B_r, S_r, H)`` along
    with matching compacted ``attention_mask``, ``position_embeddings``, ``position_ids``, and ``cache_position``.

    Args:
        stack: ``stack(h_packed, round_idx, ctx)`` mapping ``(B_r, S_r, H) -> (B_r, S_r, H)``.
        x: Input hidden states ``(B, S, H)``.
        router: ``TokenChoiceRouter`` deciding each token's depth.
        attention_mask: Optional 2D ``(B, S)`` or 4D ``(B or 1, 1, S, S)`` mask.
        position_embeddings: Optional RoPE ``(cos, sin)`` tuple of shape ``(B or 1, S, D)``.
        position_ids: Optional ``(B, S)``, ``(1, S)``, or ``(K, B, S)`` tensor.
        cache_position: Optional ``(S,)`` or ``(B, S)`` tensor.
        valid_mask: Optional ``(B, S)`` mask (nonzero = real token, 0 = padding).
        force_max_depth: If True, assign every valid token to ``num_recursions - 1``.
        drop_empty_batches: If True (default), drop batch rows with 0 active tokens at round :math:`r \ge 1`. Set
            False when KV cache requires a fixed batch dimension.
        backend: ``"auto"``, ``"pytorch"``, or ``"triton"``.

    Returns:
        ``TokenChoiceOutput(hidden_states, route)`` with ``hidden_states`` of shape ``(B, S, H)``.
    """
    assert x.ndim == 3, f"token_choice_loop_batched expects 3D (B, S, H) input, got {tuple(x.shape)}"
    B, S, H = x.shape
    device = x.device
    mode = _resolve_backend(backend, x, router.num_recursions)

    route = router.route(x, valid_mask=valid_mask, force_max_depth=force_max_depth, backend=mode)
    if B == 0 or S == 0:
        return TokenChoiceOutput(hidden_states=x.clone(), route=route)

    depths_2d = route.depths
    weights_flat = route.weights.reshape(-1)
    x_flat = x.reshape(B * S, H)
    weighted = router.gating == "weighted"
    residual = router.residual

    def _build_step_ctx(
        r: int,
        ab: Tensor,
        sl: Tensor,
        gs: Tensor,
        use_triton_meta: bool,
    ) -> BatchedStepContext:
        if r == 0:
            return BatchedStepContext(
                round_idx=0,
                active_batches=ab,
                seq_lens=sl,
                gather_s=gs,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache_position=cache_position,
            )
        # Compact attention_mask
        mask_r: Tensor | None = None
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                mask_r = _pack_2d_mask_pytorch(attention_mask, gs, ab)
            elif attention_mask.ndim == 4 and attention_mask.shape[2] == S and attention_mask.shape[3] == S:
                if use_triton_meta:
                    from ..triton_kernels.mor import fused_pack_4d_mask

                    mask_r = fused_pack_4d_mask(attention_mask, gs, ab)
                else:
                    mask_r = _pack_4d_mask_pytorch(attention_mask, gs, ab)
            else:
                # Non-square 4D mask (e.g. KV-cached decode/chunk): caller builds per-round mask from ctx.gather_s / seq_lens.
                mask_r = None
        else:
            # No input mask, but 2D padding inside the compacted batch may exist when B_r > 1 -> build valid mask without sync.
            B_r, S_r = gs.shape
            if B_r > 1 and (S_r > 1 or not drop_empty_batches):
                mask_r = (gs >= 0).to(dtype=torch.long)

        # Compact RoPE (cos, sin)
        pe_r: tuple[Tensor, Tensor] | None = None
        if position_embeddings is not None:
            cos, sin = position_embeddings
            if use_triton_meta and cos.ndim == 3 and sin.ndim == 3:
                from ..triton_kernels.mor import fused_pack_rope

                pe_r = fused_pack_rope(cos, sin, gs, ab)
            else:
                pe_r = _pack_rope_pytorch(cos, sin, gs, ab)

        pid_r = _pack_pos_or_cache_pytorch(position_ids, gs, ab) if position_ids is not None else None
        cp_r = _pack_pos_or_cache_pytorch(cache_position, gs, ab) if cache_position is not None else None
        return BatchedStepContext(
            round_idx=r,
            active_batches=ab,
            seq_lens=sl,
            gather_s=gs,
            attention_mask=mask_r,
            position_embeddings=pe_r,
            position_ids=pid_r,
            cache_position=cp_r,
        )

    if mode == "triton":
        from ..triton_kernels.mor import _step_dispatch_loop, build_mor_plan_batched

        plan = build_mor_plan_batched(depths_2d, router.num_recursions, drop_empty_batches=drop_empty_batches)
        final_acc = torch.empty_like(x_flat)
        cur_x_3d = x
        for r in range(plan.num_active_rounds):
            ctx = _build_step_ctx(r, plan.active_batches[r], plan.seq_lens[r], plan.gather_s[r], use_triton_meta=True)
            y_3d = stack(cur_x_3d, r, ctx)
            has_next = (r + 1) < plan.num_active_rounds
            b_next = plan.batch_sizes[r + 1] if has_next else 0
            s_next = plan.seq_lens_max[r + 1] if has_next else 0
            final_acc, next_flat = _step_dispatch_loop(
                y_3d.reshape(-1, H),
                weights_flat,
                x_flat,
                final_acc,
                plan.orig_flat[r],
                plan.next_positions[r],
                b_next * s_next,
                zero_init_next=True,
                weighted=weighted,
                residual=residual,
                is_first_round=(r == 0),
            )
            if has_next:
                cur_x_3d = next_flat.view(b_next, s_next, H)
        return TokenChoiceOutput(hidden_states=final_acc.view(B, S, H), route=route)

    # Pure PyTorch reference path (vectorised across the batch, clean autograd without in-place mutation).
    final_x = x_flat.clone() if residual else torch.zeros_like(x_flat)
    cur_x_3d = x
    cur_ab = torch.arange(B, dtype=torch.int32, device=device)
    cur_sl = torch.full((B,), S, dtype=torch.int32, device=device)
    cur_gs = torch.arange(S, dtype=torch.int32, device=device).unsqueeze(0).expand(B, S).contiguous()
    cur_orig_flat = torch.arange(B * S, dtype=torch.int64, device=device)
    depths_flat = depths_2d.reshape(-1)

    for r in range(router.num_recursions):
        ctx = _build_step_ctx(r, cur_ab, cur_sl, cur_gs, use_triton_meta=False)
        y_3d = stack(cur_x_3d, r, ctx)
        y_flat = y_3d.reshape(-1, H)

        real = cur_orig_flat >= 0
        real_slots = torch.nonzero(real, as_tuple=False).squeeze(-1)
        real_orig = cur_orig_flat[real_slots]
        real_depths = depths_flat[real_orig]

        exiting_mask = real_depths == r
        if exiting_mask.any():
            ex_slots = real_slots[exiting_mask]
            ex_orig = real_orig[exiting_mask]
            ex_y = y_flat[ex_slots]
            if weighted:
                ex_w = weights_flat[ex_orig].unsqueeze(-1)
                ex_src = (ex_y.float() * ex_w).to(x_flat.dtype)
            else:
                ex_src = ex_y.to(x_flat.dtype)
            final_x = final_x.index_add(0, ex_orig, ex_src)

        if r + 1 >= router.num_recursions:
            break
        cont_mask = real_depths > r
        if not cont_mask.any():
            break

        # Build next round's compacted 2D batch directly from continuing tokens.
        next_act = depths_2d >= (r + 1)
        next_lens = next_act.sum(dim=1, dtype=torch.int32)
        s_next = int(next_lens.max().item())
        if s_next == 0:
            break
        if drop_empty_batches:
            next_ab = torch.nonzero(next_lens > 0, as_tuple=False).squeeze(-1).to(torch.int32)
            b_next = int(next_ab.shape[0])
            b_to_rb = torch.full((B,), -1, dtype=torch.int64, device=device)
            b_to_rb[next_ab.long()] = torch.arange(b_next, dtype=torch.int64, device=device)
            next_sl = next_lens[next_ab.long()]
        else:
            next_ab = torch.arange(B, dtype=torch.int32, device=device)
            b_next = B
            b_to_rb = next_ab.long()
            next_sl = next_lens

        next_col = (torch.cumsum(next_act.to(torch.int64), dim=1) - 1).reshape(-1)
        c_slots = real_slots[cont_mask]
        c_orig = real_orig[cont_mask]
        c_b = c_orig // S
        c_s = c_orig - c_b * S
        c_rb = b_to_rb[c_b]
        c_col = next_col[c_orig]
        c_dst = c_rb * s_next + c_col

        next_x_flat = torch.zeros((b_next * s_next, H), dtype=x_flat.dtype, device=device)
        next_x_flat = next_x_flat.index_copy(0, c_dst, y_flat[c_slots].to(x_flat.dtype))

        next_gs_flat = torch.full((b_next * s_next,), -1, dtype=torch.int32, device=device)
        next_gs_flat[c_dst] = c_s.to(torch.int32)
        next_orig_flat = torch.full((b_next * s_next,), -1, dtype=torch.int64, device=device)
        next_orig_flat[c_dst] = c_orig

        cur_x_3d = next_x_flat.view(b_next, s_next, H)
        cur_ab = next_ab
        cur_sl = next_sl
        cur_gs = next_gs_flat.view(b_next, s_next)
        cur_orig_flat = next_orig_flat

    return TokenChoiceOutput(hidden_states=final_x.view(B, S, H), route=route)


# --------------------------------------------------------------------------------------------- Full-context (KV-sharing) loop


def token_choice_loop_full_context(
    stack: Callable[[Tensor, int], Tensor],
    x: Tensor,
    router: TokenChoiceRouter,
    *,
    valid_mask: Tensor | None = None,
    force_max_depth: bool = False,
    backend: str = "auto",
) -> TokenChoiceOutput:
    r"""Run MoR token-choice routing in full-context (KV-sharing) mode (Paper Section 2.2.2 & Section 4.3).

    Every recursion round :math:`r` runs ``stack(cur_x, r)`` over the full sequence (preserving aligned KV /
    linear-attention states so deeper tokens can attend to earlier tokens that exited early). Exiting tokens
    (:math:`d_t = r`) write :math:`\mathcal{H}_t^1 + w_t y_t^{(r)}` to ``final_x``; continuing tokens
    (:math:`d_t > r`) advance ``cur_x`` to :math:`y_t^{(r)}` while exited tokens stay frozen. Matches vLLM
    ``_run_vllm_mor`` (CUDA-graph & continuous-batching compatible) bit-for-bit.
    """
    orig_shape = x.shape
    H = orig_shape[-1]
    mode = _resolve_backend(backend, x.reshape(-1, H), router.num_recursions)
    route = router.route(x, valid_mask=valid_mask, force_max_depth=force_max_depth, backend=mode)
    if x.numel() == 0:
        return TokenChoiceOutput(hidden_states=x.clone(), route=route)

    depths = route.depths
    weights = route.weights.unsqueeze(-1)
    weighted = router.gating == "weighted"
    residual = router.residual

    if router.anchor_residual:
        h_0 = stack(x, 0).to(x.dtype)
        final_x = h_0
        cur_x = h_0
        scales = router.residual_scales
        for r in range(1, router.num_recursions):
            y_r = stack(cur_x, r).to(x.dtype)
            delta = y_r.float() - cur_x.float()
            assert scales is not None
            s_r = scales[r - 1].float()
            step_delta = (delta * weights * s_r) if weighted else (delta * s_r)
            nxt = (cur_x.float() + step_delta).to(x.dtype)
            active = (depths >= r).unsqueeze(-1)
            cur_x = torch.where(active, nxt, cur_x)
            final_x = torch.where(active, nxt, final_x)
    else:
        final_x = x.clone() if residual else torch.zeros_like(x)
        cur_x = x
        for r in range(router.num_recursions):
            y_r = stack(cur_x, r)
            exiting = (depths == r).unsqueeze(-1)
            exit_val = (y_r.float() * weights).to(x.dtype) if weighted else y_r.to(x.dtype)
            if residual:
                exit_val = x + exit_val
            final_x = torch.where(exiting, exit_val, final_x)
            if r + 1 < router.num_recursions:
                cont = (depths > r).unsqueeze(-1)
                cur_x = torch.where(cont, y_r.to(x.dtype), cur_x)

    return TokenChoiceOutput(hidden_states=final_x, route=route)


# --------------------------------------------------------------------------------------------- High-level block


class TokenChoiceRecursionBlock(nn.Module):
    r"""Self-contained MoR token-choice recursive block wrapping a shared module (or stack of modules) and a
    ``TokenChoiceRouter``.

    Works out of the box with token-wise blocks (``DeltaMoE``, ``HierDeltaMoE``, MLPs via ``mode="flat"``) as well as
    batched sequence blocks (``mode="batched"``).

    Args:
        block: A single ``nn.Module`` or ``nn.ModuleList`` of layers applied sequentially on each recursion step.
        hidden: Hidden dimension :math:`H`.
        num_recursions: Maximum recursion depth :math:`N_r \ge 1`.
        mode: ``"flat"`` (1D ragged, zero padding waste) or ``"batched"`` (2D padded).
        backend: Default backend (``"auto"``, ``"pytorch"``, or ``"triton"``).
        **router_kwargs: Forwarded to ``TokenChoiceRouter``.
    """

    def __init__(
        self,
        block: nn.Module | nn.ModuleList,
        hidden: int,
        num_recursions: int,
        *,
        mode: Literal["flat", "batched"] = "flat",
        backend: str = "auto",
        **router_kwargs: Any,
    ) -> None:
        super().__init__()
        assert mode in ("flat", "batched")
        self.block = block
        self.mode = mode
        self.backend = backend
        self.router = TokenChoiceRouter(hidden, num_recursions, **router_kwargs)

    def _run_block(self, h: Tensor, r: int, ctx: Any) -> Tensor:
        if isinstance(self.block, nn.ModuleList):
            for layer in self.block:
                h = layer(h)
            return h
        return self.block(h)

    def forward(
        self,
        x: Tensor,
        *,
        valid_mask: Tensor | None = None,
        force_max_depth: bool = False,
        backend: str | None = None,
        attention_mask: Tensor | None = None,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        position_ids: Tensor | None = None,
        cache_position: Tensor | None = None,
    ) -> TokenChoiceOutput:
        b = self.backend if backend is None else backend
        if self.mode == "flat":
            return token_choice_loop_flat(
                self._run_block,
                x,
                self.router,
                valid_mask=valid_mask,
                force_max_depth=force_max_depth,
                backend=b,
            )
        return token_choice_loop_batched(
            self._run_block,
            x,
            self.router,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            cache_position=cache_position,
            valid_mask=valid_mask,
            force_max_depth=force_max_depth,
            backend=b,
        )
