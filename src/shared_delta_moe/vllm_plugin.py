r"""vLLM plugin: dense Qwen3.5 / Qwen3.8 checkpoints with ``hier_delta_moe`` in the text config (the layout of
``models/qwen3_5/qwen3_5_hier_delta_moe``, written by its ``convert.py``) run every decoder MLP as a HierDeltaMoE on
the fused Triton kernel, with tensor parallelism. With ``routed_deltas`` (2-bit grids) the attention, linear-attention
and ``lm_head`` projections also get their routed per-expert (or per-set) deltas (``models/routed_linear.py``).

It is registered as a vLLM general plugin (entry point ``vllm.general_plugins`` in ``pyproject.toml``), so vLLM loads
it in every process, workers included. ``register`` patches vLLM's ``Qwen3_5DecoderLayer`` as ``modeling.py`` patches
transformers', and ``Qwen3_5ForCausalLMBase`` for ``lm_head``.

Tensor parallelism splits the intermediate dimension, as vLLM's own MLP does:

- :math:`W_g`, :math:`W_u` and their deltas by rows, :math:`W_d` and its deltas by columns (grid MLP deltas: codes,
  steps and lowest levels along the same dimension; the group must divide each rank's share of I).
- The router is replicated, so every rank routes alike.
- An all-reduce sums the partial down projections.

Routed deltas ride on vLLM's own projections (``qkv_proj``, ``o_proj``, ``in_proj_qkvz``, ``in_proj_ba``,
``out_proj``, ``lm_head``). Each gets ``codes`` / ``steps`` / ``lows`` with the expert dimension in front, loaded by
the projection's own weight loader, so they are sharded exactly as its weight (merged shards, vocabulary padding
included). Its ``quant_method.apply`` adds :math:`\sum_i r_i \Delta_{e_i} x` for this rank's shard, before any
all-reduce or gather. The block's replicated ``delta_router`` routes the block input in its first projection, which
copies the routing into the block's ``route_idx`` / ``route_r`` buffers for the others.

The MLP and the routed deltas are fused Triton kernels, registered custom ops under torch.compile.
"""

import copy
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn

from .models.grid import GridHierDeltaMoE, code_bits
from .models.hier import HierDeltaMoE
from .models.looped import ROUTINGS, LoopUpdate
from .models.mor import TokenChoiceRouter
from .models.routed_linear import set_table, to_sets

# name -> dimension sharded over the tensor-parallel ranks (the intermediate one); others are replicated
SHARD_DIM = {"gate": 0, "up": 0, "down": 1, "d_gate": 1, "d_up": 1, "d_down": 2}
GRID_SHARD_DIM = {"gate": 0, "up": 0, "down": 1} | {f"{t}_{p}": 2 if p == "down" else 1 for t in "csz"
                                                     for p in ("gate", "up", "down")}  # fmt: skip
# attention block -> (projections that read the block input and route it, the output projection)
ROUTED = {"self_attn": (("qkv_proj",), "o_proj"), "linear_attn": (("in_proj_qkvz", "in_proj_ba"), "out_proj")}


def _load_shard(param: Tensor, loaded: Tensor, dim: int, rank: int, tp: int) -> None:
    n = param.shape[dim]
    assert loaded.shape[dim] == n * tp, f"checkpoint {tuple(loaded.shape)} vs {tp} shards of {tuple(param.shape)}"
    param.data.copy_(loaded.narrow(dim, rank * n, n))


def _tp() -> tuple[int, int]:
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    return get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()


class _VllmBlock:
    """The forward of both blocks: route, the fused kernel on this rank's slice (grids at decode sizes: the CUDA
    matrix kernel), all-reduce. When part of a looped stack, round 0 also writes its routing (or outer groups for
    ``fixed_group``) into pre-allocated buffers read by ``_LoopAliasMLP`` in later rounds (CUDA-graph safe)."""

    grid = False
    _loop_mode: str | None = None

    def _run_kernel(self, x: Tensor, idx: Tensor, r: Tensor, shape: torch.Size) -> Tensor:
        from vllm.distributed import tensor_model_parallel_all_reduce

        from .triton_kernels import fused_moe
        from .triton_kernels.fused import grid_moe_any

        base, deltas = (self.gate, self.up, self.down), self._kernel_deltas()  # type: ignore[attr-defined]
        y = (grid_moe_any if self.grid else fused_moe)(x, idx, r, self.n_delta, base, deltas)  # type: ignore[attr-defined]
        if self.tp > 1:  # type: ignore[attr-defined]
            y = tensor_model_parallel_all_reduce(y)
        return y.view(shape)

    def forward(self, x: Tensor) -> Tensor:
        shape = x.shape
        xs = x.reshape(-1, shape[-1])
        mode = self._loop_mode
        if mode == "fixed":
            idx, r = self.topk(xs)  # type: ignore[attr-defined]
            T = xs.shape[0]
            self._loop_idx[:T].copy_(idx)  # type: ignore[attr-defined]
            self._loop_r[:T].copy_(r)  # type: ignore[attr-defined]
        elif mode == "fixed_group":
            idx, r, (gi, hg) = self.topk_with_groups(xs)  # type: ignore[attr-defined]
            T = xs.shape[0]
            self._loop_gi[:T].copy_(gi)  # type: ignore[attr-defined]
            self._loop_hg[:T].copy_(hg)  # type: ignore[attr-defined]
        else:
            idx, r = self.topk(xs)  # type: ignore[attr-defined]
        return self._run_kernel(xs, idx, r, shape)


class _LoopAliasMLP(nn.Module):
    """Round > 0 MLP alias for a looped ``_VllmBlock``: shares all weights with ``orig`` (not a submodule, so no
    duplicate parameters) and reads round 0's routing / group buffers under ``fixed`` / ``fixed_group``."""

    def __init__(self, orig: _VllmBlock, mode: str) -> None:
        super().__init__()
        self.__dict__["_orig"] = orig
        self._mode = mode

    def forward(self, x: Tensor) -> Tensor:
        orig = self._orig
        shape = x.shape
        xs = x.reshape(-1, shape[-1])
        T = xs.shape[0]
        if self._mode == "fixed":
            idx, r = orig._loop_idx[:T], orig._loop_r[:T]
        elif self._mode == "fixed_group":
            idx, r, _ = orig.topk_with_groups(xs, fixed_groups=(orig._loop_gi[:T], orig._loop_hg[:T]))
        else:
            idx, r = orig.topk(xs)
        return orig._run_kernel(xs, idx, r, shape)


class VllmHierDeltaMoeBlock(_VllmBlock, HierDeltaMoE):
    """The decoder MLP in vLLM: this rank's slice of a HierDeltaMoE (dense deltas).

    Args:
        config: a text config with ``hidden_size``, ``intermediate_size`` (divisible by the tensor-parallel size)
            and the ``hier_delta_moe`` dict (see ``Qwen3_5HierDeltaMoeBlock``).
    """

    def __init__(self, config: Any) -> None:
        tp, rank = _tp()
        c, inter = config.hier_delta_moe, config.intermediate_size
        assert inter % tp == 0, f"intermediate_size {inter} does not split over {tp} ranks"
        HierDeltaMoE.__init__(self, config.hidden_size, inter // tp, c["group_sizes"], c["group_zeros"], c["top_k"],
                              c.get("group_top_k"))  # fmt: skip
        self.tp, self.force = tp, c.get("force")  # [g, e]: forced routing (DeltaMoE.force)
        self.router_norm_eps = c.get("router_norm_eps")
        for name, dim in SHARD_DIM.items():
            getattr(self, name).weight_loader = partial(_load_shard, dim=dim, rank=rank, tp=tp)
        self._tables(self.gate.device)  # built now, not while vLLM traces the forward


class VllmGridHierDeltaMoeBlock(_VllmBlock, GridHierDeltaMoE):
    """The decoder MLP in vLLM with grid deltas (``hier_delta_moe.levels``, 2-bit): this rank's slice of a
    GridHierDeltaMoE, on the fused kernel's mode 3.

    Args:
        config: as ``VllmHierDeltaMoeBlock``; ``intermediate_size / tp`` divisible by the grid group.
    """

    def __init__(self, config: Any) -> None:
        tp, rank = _tp()
        c, inter = config.hier_delta_moe, config.intermediate_size
        g = c.get("group", 128)
        assert inter % tp == 0 and inter // tp % g == 0, f"intermediate_size {inter} over {tp} ranks, group {g}"
        GridHierDeltaMoE.__init__(self, config.hidden_size, inter // tp, c["group_sizes"], c["group_zeros"],
                                  c["top_k"], c.get("group_top_k"), levels=c["levels"], group=g,
                                  symmetric=c.get("symmetric", False))  # fmt: skip
        assert self.kernel_ok(), "vllm_plugin: grid MLP deltas need 2-bit codes and a power-of-2 group"
        self.tp, self.grid, self.force = tp, True, c.get("force")
        self.router_norm_eps = c.get("router_norm_eps")
        for name, dim in GRID_SHARD_DIM.items():
            if hasattr(self, name):  # symmetric grids have no z_
                getattr(self, name).weight_loader = partial(_load_shard, dim=dim, rank=rank, tp=tp)
        self._tables(self.gate.device)


def _grids(lin: nn.Module, n: int, c: dict[str, Any], dim: str, loader: Any) -> None:
    """Add zero ``codes`` / ``steps`` / ``lows`` for n deltas of this rank's (R, C) shard of ``lin.weight``, marked
    for ``loader`` (``output_dim`` / ``input_dim`` shifted by the expert dimension in front)."""
    w = lin.weight
    R, C = w.shape
    g = c.get("group", 128)
    assert code_bits(c["levels"]) == 2 and g & (g - 1) == 0, "vllm_plugin: routed deltas need 2-bit grids"
    assert C % g == 0, f"{type(lin).__name__}: {C} input columns per rank, group {g}"
    shapes = {"codes": ((n, R, C // 16), torch.int32), "steps": ((n, R, C // g), w.dtype)}
    if not c.get("symmetric", False):
        shapes["lows"] = shapes["steps"]
    for name, (shape, dtype) in shapes.items():
        p = nn.Parameter(torch.zeros(shape, dtype=dtype, device=w.device), requires_grad=False)
        setattr(p, dim, 2 if dim == "input_dim" else 1)
        p.weight_loader = loader
        lin.register_parameter(name, p)


def _route_into(lin: nn.Module, owner: nn.Module | None, route: Any, c: dict[str, Any], n: int) -> None:
    """Wrap ``lin.quant_method.apply``: the base product plus this shard's routed deltas. ``route`` routes x (the
    block's first projection: also into ``owner``'s ``route_idx`` / ``route_r`` buffers, by in-place copies, which
    torch.compile and CUDA graphs keep, unlike Python state); None reads the first T rows of those buffers."""
    from .triton_kernels.fused import Delta, routed_deltas_any

    inner, L, g, sym = lin.quant_method.apply, c["levels"], c.get("group", 128), c.get("symmetric", False)

    def apply(layer: nn.Module, x: Tensor, bias: Tensor | None = None) -> Tensor:
        y = inner(layer, x, bias)
        if layer is not lin:  # a quant method shared with another layer
            return y
        xs = x.reshape(-1, x.shape[-1])
        T = xs.shape[0]
        if route is not None:
            idx, r = route(xs)
            if owner is not None:
                owner.route_idx[:T].copy_(idx)
                owner.route_r[:T].copy_(r)
        else:
            idx, r = owner.route_idx[:T], owner.route_r[:T]  # type: ignore[union-attr,index]
        z = -lin.steps * ((L - 1) / 2) if sym else lin.lows
        return y + routed_deltas_any(xs, idx, r, n, Delta(3, lin.codes, lin.steps, z, g)).view(y.shape)

    lin.quant_method.apply = apply


def _router(layer: Any, owner: nn.Module, c: dict[str, Any]) -> tuple[Any, int]:
    """Add ``owner.delta_router`` (replicated, shaped like the layer's MoE router); return the routing (the MoE's
    ``topk`` with that router, slots mapped to sets when ``c`` has them) and the delta count."""
    w, n_delta, sets = layer.mlp.router.weight, layer.mlp.n_delta, c.get("sets")
    owner.delta_router = nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
    table = None if sets is None else set_table(sets, w.device)
    n = n_delta if sets is None else len(sets)

    def route(x: Tensor) -> tuple[Tensor, Tensor]:
        idx, r = layer.mlp.topk(x, owner.delta_router)
        return (idx, r) if table is None else (to_sets(idx, n_delta, table, n), r)

    return route, n


def _routed_attention(layer: Any, c: dict[str, Any], max_tokens: int) -> None:
    for block, (entries, out) in ROUTED.items():
        attn = getattr(layer, block, None)
        if attn is None:
            continue
        route, n = _router(layer, attn, c)
        dev, k = attn.delta_router.weight.device, layer.mlp.top_k
        attn.register_buffer("route_idx", torch.zeros(max_tokens, k, dtype=torch.long, device=dev), persistent=False)
        attn.register_buffer("route_r", torch.zeros(max_tokens, k, dtype=torch.float32, device=dev), persistent=False)
        for name in (*entries, out):
            lin = getattr(attn, name)
            _grids(lin, n, c, "input_dim" if name == out else "output_dim", lin.weight_loader)  # v1: plain params
            _route_into(lin, attn, route if name == entries[0] else None, c, n)


def _routed_lm_head(model: Any, c: dict[str, Any]) -> None:
    lm = model.lm_head
    route, n = _router(model.model.layers[-1], lm, c)

    def load(param: Tensor, loaded: Tensor) -> None:  # this rank's vocabulary rows; padding rows stay zero
        si = lm.shard_indices
        size = si.org_vocab_end_index - si.org_vocab_start_index
        param.data[:, :size].copy_(loaded.narrow(1, si.org_vocab_start_index, size))

    _grids(lm, n, c, "output_dim", load)
    _route_into(lm, None, route, c, n)


def register() -> None:
    """Patch vLLM's ``Qwen3_5DecoderLayer.__init__`` (idempotent): decoder layers whose text config has
    ``hier_delta_moe`` get a ``VllmHierDeltaMoeBlock`` (``VllmGridHierDeltaMoeBlock`` with ``levels``) as ``mlp``,
    and with ``routed_deltas`` routed deltas on their attention projections. Others keep vLLM's MLP, and so do the
    MTP layers (prefix ``mtp.layers.N``, built from the same class), whose MLP ``convert.py`` keeps dense.
    ``Qwen3_5ForCausalLMBase.__init__`` adds ``lm_head``'s routed deltas."""
    import vllm.model_executor.models.qwen3_5 as M

    if getattr(M.Qwen3_5DecoderLayer, "_hier_delta_moe", False):
        return
    init, lm_init = M.Qwen3_5DecoderLayer.__init__, M.Qwen3_5ForCausalLMBase.__init__

    def _init(self: Any, vllm_config: Any, layer_type: str, prefix: str = "") -> None:
        init(self, vllm_config, layer_type, prefix)
        config = vllm_config.model_config.hf_text_config
        c, rd = getattr(config, "hier_delta_moe", None), getattr(config, "routed_deltas", None)
        if c is None or "mtp" in prefix.split("."):
            return
        self.mlp = (VllmHierDeltaMoeBlock if c.get("levels") is None else VllmGridHierDeltaMoeBlock)(config)
        if rd is not None:
            assert rd.get("levels") is not None, "vllm_plugin: dense routed deltas not supported (--routed-levels)"
            _routed_attention(self, rd, vllm_config.scheduler_config.max_num_batched_tokens)

    def _lm_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        lm_init(self, vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        rd = getattr(config, "routed_deltas", None)
        if rd is not None and getattr(config, "hier_delta_moe", None) is not None and hasattr(self.lm_head, "weight"):
            assert not config.tie_word_embeddings, "vllm_plugin: routed lm_head deltas need an untied lm_head"
            hd = getattr(vllm_config.model_config, "head_dtype", None)
            # another head dtype bypasses lm_head.quant_method.apply (LogitsProcessor._apply_head), and the deltas
            assert hd is None or hd == vllm_config.model_config.dtype, "vllm_plugin: routed lm_head needs head_dtype unset"
            _routed_lm_head(self, rd)

    model_init, model_forward = M.Qwen3_5Model.__init__, M.Qwen3_5Model.forward

    def _model_init(self: Any, *, vllm_config: Any, prefix: str = "") -> None:
        model_init(self, vllm_config=vllm_config, prefix=prefix)
        _setup_vllm_loop(self, vllm_config, prefix)
        _setup_vllm_mor(self, vllm_config, prefix)

    def _model_forward(
        self: Any,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: Tensor | None = None,
    ) -> Any:
        if getattr(self, "_loop_cfg", None) is not None:
            return _run_vllm_loop(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        if getattr(self, "_mor_cfg", None) is not None:
            return _run_vllm_mor(self, input_ids, positions, intermediate_tensors, inputs_embeds)
        return model_forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)

    M.Qwen3_5DecoderLayer.__init__ = _init  # type: ignore[method-assign]
    M.Qwen3_5ForCausalLMBase.__init__ = _lm_init  # type: ignore[method-assign]
    M.Qwen3_5Model.__init__ = _model_init  # type: ignore[method-assign]
    M.Qwen3_5Model.forward = _model_forward  # type: ignore[method-assign]
    M.Qwen3_5DecoderLayer._hier_delta_moe = True  # type: ignore[attr-defined]


def _setup_vllm_loop(model: Any, vllm_config: Any, prefix: str) -> None:
    """Wire ``config.loop`` into vLLM's ``Qwen3_5Model``: adds ``loop_update`` (loaded from the checkpoint),
    allocates per-round KV / GatedDeltaNet cache aliases sharing all weights, and pre-allocates CUDA-graph-safe
    routing buffers on looped ``_VllmBlock`` MLPs."""
    from vllm.distributed import get_pp_group
    from vllm.model_executor.layers.attention import Attention

    config = model.config
    c = getattr(config, "loop", None)
    if c is None or c.get("repeats", 1) <= 1:
        model.__dict__["_loop_cfg"] = None
        return

    assert get_pp_group().world_size == 1, "vllm_plugin: looped layers require pipeline_parallel_size == 1"
    a, size, repeats, routing = int(c["start"]), int(c["size"]), int(c["repeats"]), str(c["routing"])
    b, n = a + size, config.num_hidden_layers
    assert 0 <= a < b <= n and repeats >= 2 and routing in ROUTINGS, f"invalid loop config: {c}"
    assert getattr(config, "routed_deltas", None) is None, "vllm_plugin: loop + routed_deltas not supported together"

    dev = model.embed_tokens.weight.device
    model.loop_update = LoopUpdate(
        config.hidden_size, int(c["feedback_rank"]), config.rms_norm_eps, float(c.get("update_init", 0.1)), dev
    )

    def _clone_module(mod: nn.Module) -> Any:
        # Copy _modules/_parameters/_buffers dicts so mutating alias submodules never clobbers round 0.
        m = copy.copy(mod)
        m._modules = mod._modules.copy()
        m._parameters = mod._parameters.copy()
        m._buffers = mod._buffers.copy()
        return m

    kv_dtype = getattr(vllm_config.cache_config, "cache_dtype", "auto")
    assert kv_dtype in ("auto", "bfloat16", "float16"), (
        f"vllm_plugin: looped aliases do not yet support quantized kv_cache_dtype={kv_dtype!r}"
    )
    cg_sizes = getattr(vllm_config.compilation_config, "cudagraph_capture_sizes", None) or [0]
    max_tokens = max(int(vllm_config.scheduler_config.max_num_batched_tokens), int(max(cg_sizes)))
    static_ctx = vllm_config.compilation_config.static_forward_context
    for i in range(a, b):
        mlp = model.layers[i].mlp
        if isinstance(mlp, _VllmBlock):
            mlp._loop_mode = routing
            if routing == "fixed":
                mlp.register_buffer("_loop_idx", torch.zeros(max_tokens, mlp.top_k, dtype=torch.long, device=dev), persistent=False)
                mlp.register_buffer("_loop_r", torch.zeros(max_tokens, mlp.top_k, dtype=torch.float32, device=dev), persistent=False)
            elif routing == "fixed_group":
                assert isinstance(mlp, HierDeltaMoE), "fixed_group requires HierDeltaMoE blocks"
                S = len(mlp.group_sizes) if mlp.group_top_k is None else mlp.group_top_k
                mlp.register_buffer("_loop_gi", torch.zeros(max_tokens, S, dtype=torch.long, device=dev), persistent=False)
                mlp.register_buffer("_loop_hg", torch.zeros(max_tokens, S, dtype=torch.float32, device=dev), persistent=False)

    aliases: list[list[Any]] = [[model.layers[i] for i in range(a, b)]]
    for r in range(1, repeats):
        round_layers = []
        for j in range(size):
            orig = model.layers[a + j]
            slot = n + (r - 1) * size + j
            alias_prefix = f"{prefix}.layers.{slot}" if prefix else f"layers.{slot}"
            layer_alias = _clone_module(orig)
            layer_alias.layer_idx = slot
            if orig.layer_type == "full_attention":
                sa = orig.self_attn
                sa_alias = _clone_module(sa)
                sa_alias.attn = Attention(
                    sa.num_heads,
                    sa.head_dim,
                    sa.scaling,
                    num_kv_heads=sa.num_kv_heads,
                    cache_config=vllm_config.cache_config,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{alias_prefix}.self_attn.attn",
                    **(
                        {"layer_idx": slot, "dual_chunk_attention_config": sa.dual_chunk_attention_config}
                        if getattr(sa, "dual_chunk_attention_config", None)
                        else {}
                    ),
                )
                layer_alias.self_attn = sa_alias
            elif orig.layer_type == "linear_attention":
                gdn = orig.linear_attn
                gdn_alias = _clone_module(gdn)
                gdn_alias.prefix = f"{alias_prefix}.linear_attn"
                gdn_alias.layer_idx = slot
                if "kv_cache" in gdn.__dict__:
                    gdn_alias.kv_cache = [torch.tensor([]) for _ in gdn.kv_cache]
                if gdn_alias.prefix in static_ctx:
                    raise ValueError(f"Duplicate layer name: {gdn_alias.prefix}")
                static_ctx[gdn_alias.prefix] = gdn_alias
                layer_alias.linear_attn = gdn_alias
            else:
                raise ValueError(f"Invalid layer_type {orig.layer_type}")
            if isinstance(orig.mlp, _VllmBlock):
                layer_alias.mlp = _LoopAliasMLP(orig.mlp, routing)
            round_layers.append(layer_alias)
        aliases.append(round_layers)
    model.__dict__["_loop_cfg"] = (a, b, repeats)
    model.__dict__["_loop_aliases"] = aliases


def _run_vllm_loop(
    model: Any,
    input_ids: Tensor | None,
    positions: Tensor,
    intermediate_tensors: Any,
    inputs_embeds: Tensor | None,
) -> Any:
    hidden_states = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
    residual: Tensor | None = None
    aux_hidden_states = model._maybe_add_hidden_state([], 0, hidden_states, residual)

    a, b, repeats = model._loop_cfg
    for layer_idx in range(a):
        hidden_states, residual = model.layers[layer_idx](
            positions=positions, hidden_states=hidden_states, residual=residual
        )
        model._maybe_add_hidden_state(aux_hidden_states, layer_idx + 1, hidden_states, residual)

    anchor = hidden_states if residual is None else (hidden_states + residual)

    def run_stack(x: Tensor, round_layers: list[Any]) -> Tensor:
        # Clone x so vLLM's fused RMSNorm in-place residual add never mutates the loop anchor.
        hs, res = x.clone(), None
        for layer in round_layers:
            hs, res = layer(positions=positions, hidden_states=hs, residual=res)
        return hs if res is None else (hs + res)

    aliases = model._loop_aliases
    h = run_stack(anchor, aliases[0])
    for r in range(1, repeats):
        h = model.loop_update.blend(h, run_stack(anchor + model.loop_update.feedback(h), aliases[r]))

    hidden_states, residual = h, None
    model._maybe_add_hidden_state(aux_hidden_states, b, hidden_states, residual)

    for layer_idx in range(b, model.end_layer):
        hidden_states, residual = model.layers[layer_idx](
            positions=positions, hidden_states=hidden_states, residual=residual
        )
        model._maybe_add_hidden_state(aux_hidden_states, layer_idx + 1, hidden_states, residual)

    if residual is None:
        hidden_states = model.norm(hidden_states)
    else:
        hidden_states, _ = model.norm(hidden_states, residual)
    if aux_hidden_states:
        return hidden_states, aux_hidden_states
    return hidden_states



def _setup_vllm_mor(model: Any, vllm_config: Any, prefix: str) -> None:
    """Wire ``config.mor`` (token-choice routing, ``kv_sharing=True``) into vLLM's ``Qwen3_5Model``: adds
    ``mor_router`` (loaded from the checkpoint) and per-round KV / GatedDeltaNet cache aliases sharing all layer
    weights, 100% CUDA-graph and continuous-batching compatible."""
    from vllm.distributed import get_pp_group
    from vllm.model_executor.layers.attention import Attention

    config = model.config
    c = getattr(config, "mor", None)
    if c is None or int(c.get("num_recursions", 1)) <= 1:
        model.__dict__["_mor_cfg"] = None
        return

    assert getattr(model, "_loop_cfg", None) is None, "vllm_plugin: config.loop and config.mor cannot both be set"
    assert c.get("routing", "token_choice") == "token_choice", f"vllm_plugin: unsupported mor routing {c.get('routing')!r}"
    assert get_pp_group().world_size == 1, "vllm_plugin: MoR layers require pipeline_parallel_size == 1"
    a, size, num_recursions = int(c["start"]), int(c["size"]), int(c["num_recursions"])
    b, n = a + size, config.num_hidden_layers
    assert 0 <= a < b <= n and num_recursions >= 2, f"invalid mor config: {c}"

    dev = model.embed_tokens.weight.device
    router = TokenChoiceRouter(
        config.hidden_size,
        num_recursions,
        router_type=str(c.get("router_type", "linear")),
        router_hidden=c.get("router_hidden"),
        router_func=str(c.get("router_func", "softmax")),
        alpha=c.get("alpha"),
        temp=float(c.get("temp", 1.0)),
        balancing=str(c.get("balancing", "loss")),
        z_loss=False,
        gating=str(c.get("gating", "weighted")),
        residual=bool(c.get("residual", True)),
        anchor_residual=bool(c.get("anchor_residual", False)),
        residual_scale_init=float(c.get("residual_scale_init", 0.02)),
        router_norm_eps=c.get("router_norm_eps"),
        device=dev,
        dtype=torch.float32,
    )
    if router.router_bias is not None:
        # Expose router_bias as a non-grad Parameter so vLLM's named_parameters() weight loader loads it automatically.
        bias_t = router.router_bias.detach().clone()
        del router._buffers["router_bias"]
        router.register_parameter("router_bias", nn.Parameter(bias_t, requires_grad=False))
    model.mor_router = router

    def _clone_module(mod: nn.Module) -> Any:
        m = copy.copy(mod)
        m._modules = mod._modules.copy()
        m._parameters = mod._parameters.copy()
        m._buffers = mod._buffers.copy()
        return m

    kv_dtype = getattr(vllm_config.cache_config, "cache_dtype", "auto")
    assert kv_dtype in ("auto", "bfloat16", "float16"), (
        f"vllm_plugin: MoR aliases do not yet support quantized kv_cache_dtype={kv_dtype!r}"
    )
    static_ctx = vllm_config.compilation_config.static_forward_context
    aliases: list[list[Any]] = [[model.layers[i] for i in range(a, b)]]
    for r in range(1, num_recursions):
        round_layers = []
        for j in range(size):
            orig = model.layers[a + j]
            slot = n + (r - 1) * size + j
            alias_prefix = f"{prefix}.layers.{slot}" if prefix else f"layers.{slot}"
            layer_alias = _clone_module(orig)
            layer_alias.layer_idx = slot
            if orig.layer_type == "full_attention":
                sa = orig.self_attn
                sa_alias = _clone_module(sa)
                sa_alias.attn = Attention(
                    sa.num_heads,
                    sa.head_dim,
                    sa.scaling,
                    num_kv_heads=sa.num_kv_heads,
                    cache_config=vllm_config.cache_config,
                    quant_config=vllm_config.quant_config,
                    prefix=f"{alias_prefix}.self_attn.attn",
                    **(
                        {"layer_idx": slot, "dual_chunk_attention_config": sa.dual_chunk_attention_config}
                        if getattr(sa, "dual_chunk_attention_config", None)
                        else {}
                    ),
                )
                layer_alias.self_attn = sa_alias
            elif orig.layer_type == "linear_attention":
                gdn = orig.linear_attn
                gdn_alias = _clone_module(gdn)
                gdn_alias.prefix = f"{alias_prefix}.linear_attn"
                gdn_alias.layer_idx = slot
                if "kv_cache" in gdn.__dict__:
                    gdn_alias.kv_cache = [torch.tensor([]) for _ in gdn.kv_cache]
                if gdn_alias.prefix in static_ctx:
                    raise ValueError(f"Duplicate layer name: {gdn_alias.prefix}")
                static_ctx[gdn_alias.prefix] = gdn_alias
                layer_alias.linear_attn = gdn_alias
            else:
                raise ValueError(f"Invalid layer_type {orig.layer_type}")
            round_layers.append(layer_alias)
        aliases.append(round_layers)
    model.__dict__["_mor_cfg"] = (a, b, num_recursions, bool(c.get("force_max_depth", False)))
    model.__dict__["_mor_aliases"] = aliases


def _run_vllm_mor(
    model: Any,
    input_ids: Tensor | None,
    positions: Tensor,
    intermediate_tensors: Any,
    inputs_embeds: Tensor | None,
) -> Any:
    hidden_states = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
    residual: Tensor | None = None
    aux_hidden_states = model._maybe_add_hidden_state([], 0, hidden_states, residual)

    a, b, num_recursions, force_max_depth = model._mor_cfg
    for layer_idx in range(a):
        hidden_states, residual = model.layers[layer_idx](
            positions=positions, hidden_states=hidden_states, residual=residual
        )
        model._maybe_add_hidden_state(aux_hidden_states, layer_idx + 1, hidden_states, residual)

    x0 = hidden_states if residual is None else (hidden_states + residual)
    router: TokenChoiceRouter = model.mor_router
    depths, weights = router.route_inference(x0, force_max_depth=force_max_depth)
    w_col = weights.unsqueeze(-1)
    weighted = router.gating == "weighted"
    use_res = router.residual

    def run_stack(x_in: Tensor, round_layers: list[Any]) -> Tensor:
        hs, res = x_in.clone(), None
        for layer in round_layers:
            hs, res = layer(positions=positions, hidden_states=hs, residual=res)
        return hs if res is None else (hs + res)

    aliases = model._mor_aliases
    if router.anchor_residual:
        h_0 = run_stack(x0, aliases[0]).to(x0.dtype)
        final_x = h_0
        cur_x = h_0
        scales = router.residual_scales
        for r in range(1, num_recursions):
            y_r = run_stack(cur_x, aliases[r]).to(x0.dtype)
            delta = y_r.float() - cur_x.float()
            assert scales is not None
            s_r = scales[r - 1].float()
            step_delta = (delta * w_col * s_r) if weighted else (delta * s_r)
            nxt = (cur_x.float() + step_delta).to(x0.dtype)
            active = (depths >= r).unsqueeze(-1)
            cur_x = torch.where(active, nxt, cur_x)
            final_x = torch.where(active, nxt, final_x)
    else:
        final_x = x0.clone() if use_res else torch.zeros_like(x0)
        cur_x = x0
        for r in range(num_recursions):
            y_r = run_stack(cur_x, aliases[r])
            exiting = (depths == r).unsqueeze(-1)
            exit_val = (y_r.float() * w_col).to(x0.dtype) if weighted else y_r.to(x0.dtype)
            if use_res:
                exit_val = x0 + exit_val
            final_x = torch.where(exiting, exit_val, final_x)
            if r + 1 < num_recursions:
                cont = (depths > r).unsqueeze(-1)
                cur_x = torch.where(cont, y_r.to(x0.dtype), cur_x)

    hidden_states, residual = final_x, None
    model._maybe_add_hidden_state(aux_hidden_states, b, hidden_states, residual)

    for layer_idx in range(b, model.end_layer):
        hidden_states, residual = model.layers[layer_idx](
            positions=positions, hidden_states=hidden_states, residual=residual
        )
        model._maybe_add_hidden_state(aux_hidden_states, layer_idx + 1, hidden_states, residual)

    if residual is None:
        hidden_states = model.norm(hidden_states)
    else:
        hidden_states, _ = model.norm(hidden_states, residual)
    if aux_hidden_states:
        return hidden_states, aux_hidden_states
    return hidden_states
