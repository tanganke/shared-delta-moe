r"""Looped stacks: a stack of layers run several times on one carried state, the loop of qihuangz's
Mixture-of-Loop (MoL).

Round 0 runs the stack :math:`f` on its input, the anchor :math:`a`. Every later round runs it on the anchor plus a
low-rank feedback of the state and moves the state part of the way to the result:

.. math::

   h_0 = f(a), \qquad v_r = f\bigl(a + U D\,\mathrm{rms}(h_{r-1})\bigr), \qquad
   h_r = h_{r-1} + \sigma(u)\,(v_r - h_{r-1}),

with :math:`U` zero at init (so at init every round repeats round 0 and the loop is the plain stack) and
:math:`\sigma(u)` = ``update_init`` (0.1) at init.

MoE blocks in the stack (made ``loopable``) route each round (``"dynamic"``) or reuse round 0's indices and weights
in every later round (``"fixed"``; the weights keep their gradient to the router). The reuse is keyed by block and
router, so
a layer's routed attention deltas (``routed_linear``, routed through ``moe.topk(x, delta_router)``) are fixed with
it. Under activation checkpointing, wrap each checkpointed function of the stack in ``keep_routing``: the recompute
(during backward, after ``loop`` returned) then routes as that round did, replaying round 0's routing in later rounds
under fixed routing (and ``ops.replay`` keeps round 0's own picks).
"""

import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .delta_moe import DeltaMoE
from .hier import HierDeltaMoE

ROUTINGS = ("fixed", "dynamic", "fixed_group")


class LoopUpdate(nn.Module):
    r"""The feedback :math:`U D\,\mathrm{rms}(h)` and the update gate :math:`\sigma(u)` of a loop, in float32.

    Args:
        hidden: H, the state width.
        rank: Rank of the feedback.
        eps: RMS norm epsilon (the model's).
        update_init: :math:`\sigma(u)` at init, in (0, 1).
        device: Device of the parameters.
    """

    def __init__(self, hidden: int, rank: int, eps: float, update_init: float = 0.1,
                 device: torch.device | str | None = None) -> None:  # fmt: skip
        super().__init__()
        assert 0 < update_init < 1 and rank > 0
        self.eps = eps
        self.down = nn.Linear(hidden, rank, bias=False, device=device, dtype=torch.float32)  # kaiming uniform
        self.up = nn.Linear(rank, hidden, bias=False, device=device, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)
        self.update_logit = nn.Parameter(torch.tensor(math.log(update_init / (1 - update_init)), device=device))

    def feedback(self, h: Tensor) -> Tensor:
        """(..., H) -> (..., H) in h's dtype: only the new branch is normalised."""
        f = h.float()
        return self.up(self.down(f * torch.rsqrt(f.square().mean(-1, keepdim=True) + self.eps))).to(h.dtype)

    def blend(self, h: Tensor, value: Tensor) -> Tensor:
        r""":math:`h + \sigma(u)(v - h)`: exactly h when v == h."""
        return h + self.update_logit.sigmoid().to(h.dtype) * (value - h)


class _Routes:
    def __init__(
        self,
        routing: str,
        aux: list[Tensor] | None,
        valid_mask: Tensor | None = None,
        anchor_kl: list[Tensor] | None = None,
    ) -> None:
        self.routing = routing
        self.aux = aux
        self.compute_aux = aux is not None
        self.anchor_kl = anchor_kl
        self.compute_kl = anchor_kl is not None
        self.valid_mask = valid_mask
        self.replay = False
        self.recompute = False
        self.saved: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
        self.saved_groups: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}


def _mask_weights(valid_mask: Tensor | None, n_tokens: int, device: torch.device) -> tuple[Tensor | None, Tensor | None]:
    if valid_mask is None:
        return None, None
    w = valid_mask.reshape(-1).ne(0).to(dtype=torch.float, device=device)
    assert w.shape[0] == n_tokens, f"valid_mask length {w.shape[0]} != tokens {n_tokens}"
    return w, w.sum().clamp_min(1.0)


def balance_loss(moe: DeltaMoE, x: Tensor, idx: Tensor, valid_mask: Tensor | None = None) -> Tensor:
    r"""Switch balance loss of one routing call, :math:`E \sum_e f_e P_e` over the router's E rows (f: share of
    slots, stop-gradient; P: mean softmax). Flat DeltaMoE routers only (use ``hier_balance_loss`` for HierDeltaMoE).

    Args:
        moe: The block.
        x: (T, H) its input.
        idx: (T, K) the router indices ``topk`` picked.
        valid_mask: Optional (...,) mask (1 = real token, 0 = padding); padded tokens are excluded when given.

    Returns:
        Scalar, float32; 1 when balanced.
    """
    assert not isinstance(moe, HierDeltaMoE), "balance_loss: flat routers only (use hier_balance_loss)"
    p = moe.router(moe._router_input(x)).softmax(-1, dtype=torch.float)
    oh = F.one_hot(idx, p.shape[-1]).float().mean(1)
    w, denom = _mask_weights(valid_mask, p.shape[0], x.device)
    if w is None or denom is None:
        f = oh.mean(0)
        avg = p.mean(0)
    else:
        f = (oh * w[:, None]).sum(0) / denom
        avg = (p * w[:, None]).sum(0) / denom
    return p.shape[-1] * (f.detach() * avg).sum()


def hier_balance_loss(
    moe: HierDeltaMoE,
    x: Tensor,
    valid_mask: Tensor | None = None,
    group_weight: float = 1.0,
    expert_weight: float = 1.0,
    group_indices: Tensor | None = None,
) -> Tensor:
    r"""Two-level Switch balance loss for a ``HierDeltaMoE``: weighted sum of the outer group Switch loss (when
    ``group_top_k`` is set) and the mean within-group expert Switch loss conditioned on tokens routed to each group."""
    assert isinstance(moe, HierDeltaMoE), "hier_balance_loss: HierDeltaMoE only"
    x = x.reshape(-1, x.shape[-1])
    logits = moe.router(moe._router_input(x)).float()
    G = len(moe.group_sizes)
    T = logits.shape[0]
    w, denom = _mask_weights(valid_mask, T, x.device)

    total = logits.new_zeros(())
    weight_sum = 0.0
    gi: Tensor | None = group_indices
    if moe.group_top_k is not None:
        if gi is None:
            gi = logits[:, :G].detach().topk(moe.group_top_k, dim=-1).indices
        if group_weight > 0:
            h = logits[:, :G].softmax(-1)
            oh_g = F.one_hot(gi, G).float().mean(1)
            if w is None or denom is None:
                fg, avg_h = oh_g.mean(0), h.mean(0)
            else:
                fg = (oh_g * w[:, None]).sum(0) / denom
                avg_h = (h * w[:, None]).sum(0) / denom
            total = total + group_weight * (G * (fg.detach() * avg_h).sum())
            weight_sum += group_weight

    if expert_weight > 0:
        off = G
        exp_sum = logits.new_zeros(())
        active_groups = logits.new_zeros(())
        for g_idx, (g_sz, z_sz) in enumerate(zip(moe.group_sizes, moe.group_zeros)):
            width = g_sz + z_sz
            gl = logits[:, off:off + width]
            pg = gl.softmax(-1)
            k_eff = min(moe.k1, width)
            pj = gl.detach().topk(k_eff, dim=-1).indices
            oh_e = F.one_hot(pj, width).float().mean(1)
            gw = w
            if gi is not None:
                in_g = (gi == g_idx).any(-1).float()
                gw = in_g if gw is None else (gw * in_g)
            if gw is None:
                fe, avg_p = oh_e.mean(0), pg.mean(0)
                exp_sum = exp_sum + width * (fe.detach() * avg_p).sum()
                active_groups = active_groups + 1.0
            else:
                cnt = gw.sum()
                has_tok = (cnt > 0).float()
                gdenom = cnt.clamp_min(1.0)
                fe = (oh_e * gw[:, None]).sum(0) / gdenom
                avg_p = (pg * gw[:, None]).sum(0) / gdenom
                exp_sum = exp_sum + has_tok * (width * (fe.detach() * avg_p).sum())
                active_groups = active_groups + has_tok
            off += width
        total = total + expert_weight * (exp_sum / active_groups.clamp_min(1.0))
        weight_sum += expert_weight
    return total / weight_sum if weight_sum > 0 else total


def router_kl_anchor_loss(
    moe: DeltaMoE,
    x: Tensor,
    ref_weight: Tensor,
    valid_mask: Tensor | None = None,
    include_groups: bool = True,
    group_weight: float = 1.0,
) -> Tensor:
    r"""KL divergence :math:`\mathrm{KL}(p_{\text{ref}} \| p_\theta)` keeping a router close to a frozen
    pretrained anchor ``ref_weight``. For ``HierDeltaMoE``, combines outer group KL and mean inner-group KL with
    relative weight ``group_weight`` (default 50/50 when ``include_groups=True``)."""
    x = x.reshape(-1, x.shape[-1])
    inp = moe._router_input(x)
    cur = moe.router(inp).float()
    with torch.no_grad():
        ref = F.linear(inp.detach(), ref_weight.to(device=inp.device, dtype=inp.dtype)).float()
    if isinstance(moe, HierDeltaMoE):
        G = len(moe.group_sizes)
        off = G
        inner_kls = []
        for g_sz, z_sz in zip(moe.group_sizes, moe.group_zeros):
            width = g_sz + z_sz
            inner_kls.append(
                F.kl_div(
                    cur[:, off:off + width].log_softmax(-1),
                    ref[:, off:off + width].log_softmax(-1),
                    log_target=True,
                    reduction="none",
                ).sum(-1)
            )
            off += width
        inner_kl = torch.stack(inner_kls).mean(0)
        if include_groups and group_weight > 0:
            outer_kl = F.kl_div(
                cur[:, :G].log_softmax(-1),
                ref[:, :G].log_softmax(-1),
                log_target=True,
                reduction="none",
            ).sum(-1)
            tok_kl = (group_weight * outer_kl + inner_kl) / (group_weight + 1.0)
        else:
            tok_kl = inner_kl
    else:
        tok_kl = F.kl_div(cur.log_softmax(-1), ref.log_softmax(-1), log_target=True, reduction="none").sum(-1)
    w, denom = _mask_weights(valid_mask, cur.shape[0], x.device)
    if w is None or denom is None:
        return tok_kl.mean()
    return (tok_kl * w).sum() / denom


@torch.no_grad()
def set_router_anchor(model: nn.Module) -> int:
    """Snapshot each ``DeltaMoE`` / ``HierDeltaMoE`` router weight as a non-persistent ``_router_anchor`` buffer
    for ``router_kl_anchor_loss``. Returns the number of blocks anchored."""
    count = 0
    for m in model.modules():
        if isinstance(m, DeltaMoE):
            m.register_buffer("_router_anchor", m.router.weight.detach().clone(), persistent=False)
            count += 1
    return count


def clear_router_anchor(model: nn.Module) -> None:
    """Remove ``_router_anchor`` buffers created by ``set_router_anchor``."""
    for m in model.modules():
        if isinstance(m, DeltaMoE) and "_router_anchor" in m._buffers:
            delattr(m, "_router_anchor")


class _LoopRouting:
    """Mixin (``loopable``): ``topk`` as the class's, except inside ``loop`` (``_loop_routes`` set)."""

    _loop_routes: _Routes | None = None

    def _record_losses(
        self, s: _Routes, x: Tensor, idx: Tensor, router: nn.Module | None, group_indices: Tensor | None = None
    ) -> None:
        if router is not None:
            return
        inner_only = s.replay and s.routing == "fixed_group"
        if s.compute_aux:
            if isinstance(self, HierDeltaMoE):
                b = hier_balance_loss(
                    self, x, s.valid_mask, group_weight=0.0 if inner_only else 1.0, group_indices=group_indices
                )
            else:
                b = balance_loss(self, x, idx, s.valid_mask)  # type: ignore[arg-type]
            if not s.recompute and s.aux is not None:
                s.aux.append(b)
        if s.compute_kl:
            ref = getattr(self, "_router_anchor", None)
            if ref is not None:
                kl = router_kl_anchor_loss(self, x, ref, s.valid_mask, include_groups=not inner_only)  # type: ignore[arg-type]
                if not s.recompute and s.anchor_kl is not None:
                    s.anchor_kl.append(kl)

    def topk(self, x: Tensor, router: nn.Module | None = None) -> tuple[Tensor, Tensor]:
        s = self._loop_routes
        if s is None:
            return super().topk(x, router)  # type: ignore[misc]
        key = id(self), id(router)  # one loop holds several blocks; None = the block's own router
        if s.replay:
            if s.routing == "fixed":
                return s.saved[key]
            # fixed_group: keep round 0's outer groups (gi, hg), re-route inner experts on current x
            gi = s.saved_groups[key][0]
            idx, w, _ = super().topk_with_groups(x, router, fixed_groups=s.saved_groups[key])  # type: ignore[misc]
            self._record_losses(s, x, idx, router, group_indices=gi)
            return idx, w
        if s.routing == "fixed_group":
            idx, w, grp = super().topk_with_groups(x, router)  # type: ignore[misc]
            if not s.recompute:
                s.saved_groups[key] = grp
            out = (idx, w)
        else:
            out = super().topk(x, router)  # type: ignore[misc]
            if s.routing == "fixed" and not s.recompute:
                s.saved[key] = out
        self._record_losses(s, x, out[0], router)
        return out


_LOOPABLE: dict[type, type] = {}


def loopable(moe: DeltaMoE) -> DeltaMoE:
    """Let ``loop`` fix and collect ``moe``'s routing: its class becomes a subclass with ``_LoopRouting`` (in place,
    idempotent; nothing changes outside a loop).

    Args:
        moe: Any DeltaMoE (HierDeltaMoE, packed formats).

    Returns:
        moe.
    """
    cls = type(moe)
    if not issubclass(cls, _LoopRouting):
        if cls not in _LOOPABLE:
            _LOOPABLE[cls] = type(f"Looped{cls.__name__}", (_LoopRouting, cls), {})
        moe.__class__ = _LOOPABLE[cls]
    return moe


def keep_routing(fn: Callable[..., Any], moes: Iterable[Any]) -> Callable[..., Any]:
    """``fn`` run with the routing state of the loop round that is current now, also when called later: wrap the
    function an activation checkpoint inside ``stack`` recomputes. Outside a loop, ``fn`` itself.

    Args:
        fn: The checkpointed function (one or more layers of the stack).
        moes: The loop's ``loopable`` blocks (as passed to ``loop``).

    Returns:
        The wrapped function.
    """
    moes = list(moes)
    s = next((m._loop_routes for m in moes if m._loop_routes is not None), None)
    if s is None:
        return fn
    replay = s.replay
    ran = False

    def run(*args: Any, **kwargs: Any) -> Any:
        nonlocal ran
        recompute = ran
        ran = True
        prev, was_replay, was_recompute = [m._loop_routes for m in moes], s.replay, s.recompute
        for m in moes:
            m._loop_routes = s
        s.replay = replay
        s.recompute = was_recompute or recompute
        try:
            return fn(*args, **kwargs)
        finally:
            s.replay, s.recompute = was_replay, was_recompute
            for m, p in zip(moes, prev):
                m._loop_routes = p

    return run


def loop(stack: Callable[[Tensor, int], Tensor], x: Tensor, update: LoopUpdate | None, repeats: int,
         moes: Iterable[Any] = (), routing: str = "fixed", aux: list[Tensor] | None = None,
         valid_mask: Tensor | None = None, anchor_kl: list[Tensor] | None = None) -> Tensor:  # fmt: skip
    """Run ``stack`` ``repeats`` times on ``x`` as the module docstring says.

    Args:
        stack: ``stack(h, r)`` runs the layers once in round r (r picks per-round caches).
        x: The anchor, the stack's input.
        update: The loop's ``LoopUpdate``; None only for ``repeats`` 1.
        repeats: Rounds, >= 1.
        moes: The ``loopable`` MoE blocks of the stack.
        routing: ``"fixed"``, ``"dynamic"``, or ``"fixed_group"`` (``HierDeltaMoE`` only: fixed outer groups,
            dynamic within-group experts).
        aux: A list to append the balance loss of every routing call to (fixed: round 0 only); None = none. Checkpoint
            recomputes during backward do not append again.
        valid_mask: Optional mask (1 = real token, 0 = padding) forwarded to ``balance_loss`` / ``router_kl_anchor_loss``.
        anchor_kl: Optional list to append ``router_kl_anchor_loss`` for blocks with ``_router_anchor`` set.

    Returns:
        The state after the last round.
    """
    assert routing in ROUTINGS and repeats >= 1 and (update is not None or repeats == 1)
    moes = list(moes)
    assert all(isinstance(m, _LoopRouting) for m in moes), "loopable(moe) first"
    if routing == "fixed_group":
        assert all(isinstance(m, HierDeltaMoE) for m in moes), "fixed_group routing requires HierDeltaMoE blocks"
    s = _Routes(routing, aux, valid_mask, anchor_kl)
    for m in moes:
        m._loop_routes = s
    try:
        h = stack(x, 0)
        s.replay = routing in ("fixed", "fixed_group")
        for r in range(1, repeats):
            h = update.blend(h, stack(x + update.feedback(h), r))  # type: ignore[union-attr]
    finally:
        # Release list references so keep_routing closures never form an autograd cycle with unused loop_aux/loop_kl.
        s.aux = None
        s.anchor_kl = None
        for m in moes:
            m._loop_routes = None
    return h
