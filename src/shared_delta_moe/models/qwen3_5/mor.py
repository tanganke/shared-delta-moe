r"""transformers' Qwen3.5 / Qwen3.8 text model with decoder layers ``[start, start + size)`` run under Mixture-of-Recursions
(MoR) token-choice routing (``models/mor.py``), with recursion-wise selective KV / linear-attention caching.

``mor_token_choice_layers(model, start, size, num_recursions, ...)`` modifies a loaded Qwen3.5 model in place:

- Layers ``[start, start + size)`` form the shared recursive stack (Middle-Cycle sharing).
- Round 0 uses the layers' own cache slots; round :math:`r > 0` of layer ``start + j`` uses slot
  ``num_hidden_layers + (r - 1) * size + j`` through an alias sharing every parameter and differing only in its
  attention's ``layer_idx``. ``config.layer_types`` gets those slots' types appended so ``DynamicCache`` allocates
  per-round KV caches and linear-attention recurrent states automatically.
- At round :math:`r`, only tokens with assigned depth :math:`d_t \ge r` enter the stack and update round :math:`r`'s
  KV cache / linear-attention state (recursion-wise selective caching, Section 2.2.2 of the MoR paper). For ``B == 1``,
  autoregressive ``generate(use_cache=True)`` and chunked prefill match the full forward pass exactly.
- After each forward, ``text.mor_route`` holds the ``TokenChoiceRouteResult``; in training mode, ``text.mor_aux`` and
  ``text.mor_z_loss`` expose the balancing loss and z-loss directly.
"""

from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5 import modeling_qwen3_5 as M

from ..mor import (
    BACKENDS,
    BatchedStepContext,
    TokenChoiceRouter,
    TokenChoiceRouteResult,
    token_choice_loop_batched,
    token_choice_loop_full_context,
)
from .looped import _alias, _sync_alias_training, text_model


def mor_token_choice_layers(
    model: nn.Module,
    start: int,
    size: int,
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
    router_norm_eps: float | None = None,
    bias_update_rate: float = 0.001,
    init_std: float = 0.02,
    kv_sharing: bool = False,
    force_max_depth: bool = False,
    backend: str = "auto",
) -> nn.Module:
    r"""Convert layers ``[start, start + size)`` of a loaded Qwen3.5 model into a MoR token-choice recursive block
    (in place).

    Args:
        model: ``Qwen3_5ForCausalLM``, ``Qwen3_5ForConditionalGeneration`` or ``Qwen3_5TextModel``.
        start: First layer index of the recursive stack.
        size: Number of layers per recursion step.
        num_recursions: Maximum recursion depth :math:`N_r \ge 1`.
        router_type: ``"linear"``, ``"mlp"``, or ``"wide_mlp"``.
        router_hidden: Optional hidden width for MLP routers.
        router_func: ``"softmax"`` or ``"sigmoid"``.
        alpha: Post-activation router scale (default 1.0 for softmax, 0.1 for sigmoid).
        temp: Router logit temperature.
        balancing: ``"loss"``, ``"loss_free"``, or ``"none"``.
        z_loss: Whether to compute ST-MoE router z-loss.
        gating: ``"weighted"`` or ``"unweighted"``.
        residual: Whether to add the initial input :math:`\mathcal{H}_t^1` at exit.
        router_norm_eps: Optional RMSNorm epsilon on router inputs.
        bias_update_rate: Loss-free bias update rate :math:`u`.
        init_std: Router weight initialisation std.
        backend: ``"auto"``, ``"pytorch"``, or ``"triton"``.

    Returns:
        ``model`` (modified in place).
    """
    text: Any = text_model(model)
    cfg: Any = text.config
    n = int(cfg.num_hidden_layers)
    assert getattr(cfg, "loop", None) is None, "model already has loop_layers applied"
    assert getattr(cfg, "mor", None) is None, "model already has mor_token_choice_layers applied"
    assert 0 <= start and size >= 1 and start + size <= n and num_recursions >= 1
    assert backend in BACKENDS, f"backend must be in {BACKENDS}"

    stack: list[nn.Module] = list(text.layers[start : start + size])
    text.__dict__["_mor_aliases"] = [
        [_alias(layer, n + (r - 1) * size + j) for j, layer in enumerate(stack)]
        for r in range(1, num_recursions)
    ]
    base_types: list[str] = list(cfg.layer_types[:n])
    types = base_types + [base_types[start + j] for _ in range(1, num_recursions) for j in range(size)]
    eff_alpha = (1.0 if router_func == "softmax" else 0.1) if alpha is None else float(alpha)
    mor_cfg: dict[str, Any] = dict(
        routing="token_choice",
        start=start,
        size=size,
        num_recursions=num_recursions,
        router_type=router_type,
        router_hidden=router_hidden,
        router_func=router_func,
        alpha=eff_alpha,
        temp=float(temp),
        balancing=balancing,
        z_loss=z_loss,
        gating=gating,
        residual=residual,
        anchor_residual=bool(anchor_residual),
        residual_scale_init=float(residual_scale_init),
        router_norm_eps=router_norm_eps,
        bias_update_rate=float(bias_update_rate),
        kv_sharing=bool(kv_sharing),
        force_max_depth=bool(force_max_depth),
        backend=backend,
    )
    model_cfg: Any = getattr(model, "config")
    text_cfg = model_cfg.get_text_config()
    for c in {id(cfg): cfg, id(text_cfg): text_cfg}.values():
        c.layer_types = types
        c.mor = mor_cfg

    ref: Tensor = getattr(stack[0], "input_layernorm").weight
    text.mor_router = TokenChoiceRouter(
        cfg.hidden_size,
        num_recursions,
        router_type=router_type,
        router_hidden=router_hidden,
        router_func=router_func,
        alpha=eff_alpha,
        temp=temp,
        balancing=balancing,
        z_loss=z_loss,
        gating=gating,
        residual=residual,
        anchor_residual=bool(anchor_residual),
        residual_scale_init=float(residual_scale_init),
        router_norm_eps=router_norm_eps,
        bias_update_rate=bias_update_rate,
        init_std=init_std,
        device=ref.device,
        dtype=torch.float32,
    )
    text.mor_route = None
    text.mor_aux = None
    text.mor_z_loss = None
    text.__class__ = MoRQwen3_5TextModel
    return model


class MoRQwen3_5TextModel(M.Qwen3_5TextModel):
    """``Qwen3_5TextModel`` whose layers ``[start, start + size)`` run under MoR token-choice routing."""

    mor_router: TokenChoiceRouter
    mor_route: TokenChoiceRouteResult | None
    mor_aux: Tensor | None
    mor_z_loss: Tensor | None

    def train(self, mode: bool = True) -> "MoRQwen3_5TextModel":
        super().train(mode)
        _sync_alias_training(self.__dict__.get("_mor_aliases", []), mode)
        return self

    @M.merge_with_config_defaults
    @M.capture_outputs
    def forward(  # type: ignore[override]
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | dict[str, Any] | None = None,
        position_ids: Tensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> M.Qwen3_5ModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        embeds: Tensor = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        cfg_ref: Any = self.config
        c_mor: dict[str, Any] = cfg_ref.mor
        kv_sharing = bool(c_mor.get("kv_sharing", False))
        if (not kv_sharing) and past_key_values is not None and embeds.shape[0] > 1 and int(c_mor["num_recursions"]) > 1:
            raise NotImplementedError(
                "MoRQwen3_5TextModel recursion-wise KV caching requires batch_size == 1 "
                "(or num_recursions == 1, or kv_sharing=True); batched selective caching requires continuous depth-wise batching."
            )
        if use_cache and past_key_values is None:
            if (not kv_sharing) and embeds.shape[0] > 1 and int(c_mor["num_recursions"]) > 1:
                # Default config.use_cache=True on a plain B > 1 forward: skip allocating a broken rectangular cache.
                use_cache = False
            else:
                past_key_values = M.DynamicCache(config=self.config)
        pos: Tensor
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            pos = torch.arange(embeds.shape[1], device=embeds.device) + past_seen_tokens
            pos = pos.view(1, 1, -1).expand(4, embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            pos = position_ids[None, ...].expand(4, position_ids.shape[0], -1)
        else:
            pos = position_ids
        if pos.ndim == 3 and pos.shape[0] == 4:
            text_position_ids: Tensor | None = pos[0]
            rope_position_ids: Tensor = pos[1:]
        else:
            text_position_ids = None
            rope_position_ids = pos

        raw_mask: Tensor | None = None if isinstance(attention_mask, dict) else attention_mask
        masks: dict[str, Any]
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": text_position_ids,
            }
            lin_mask = (
                M.create_recurrent_attention_mask(**mask_kwargs)
                if hasattr(M, "create_recurrent_attention_mask")
                else getattr(self, "_update_linear_attn_mask")(attention_mask, past_key_values)
            )
            masks = {"full_attention": M.create_causal_mask(**mask_kwargs), "linear_attention": lin_mask}

        position_embeddings: tuple[Tensor, Tensor] = self.rotary_emb(embeds, rope_position_ids)
        n = int(cfg_ref.num_hidden_layers)
        a, b = int(c_mor["start"]), int(c_mor["start"]) + int(c_mor["size"])
        layer_types: list[str] = list(cfg_ref.layer_types)

        def call(
            layer: nn.Module,
            h_in: Tensor,
            i: int,
            run: Any,
            *,
            pe: tuple[Tensor, Tensor] = position_embeddings,
            layer_masks: dict[str, Any] = masks,
            pos_ids: Tensor | None = text_position_ids,
        ) -> Tensor:
            return run(
                h_in,
                position_embeddings=pe,
                attention_mask=layer_masks[layer_types[i]],
                position_ids=pos_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        ckpt = bool(self.gradient_checkpointing and self.training and torch.is_grad_enabled())
        aliases: list[list[nn.Module]] = self.__dict__["_mor_aliases"]
        base_stack: list[nn.Module] = list(self.layers[a:b])
        has_past = past_key_values is not None
        first_full_j = next((j for j in range(b - a) if layer_types[a + j] == "full_attention"), None)

        def _round_masks(h_packed: Tensor, r: int, ctx: BatchedStepContext) -> dict[str, Any]:
            if r == 0:
                return masks
            B_r, S_r, _ = h_packed.shape
            valid_2d = (ctx.gather_s >= 0).to(dtype=torch.long)
            if has_past:
                # B == 1 exact recursion-wise KV caching: all tokens reaching round r >= 1 are valid (invalid tokens
                # exit at round 0). Build explicit bottom-right causal mask for S_r > 1 so both SDPA (avoiding
                # transformers' q_length < kv_length key truncation) and eager attention remain strictly causal.
                lin_r: Tensor | None = None
                if S_r == 1:
                    full_r: Any = None
                else:
                    past_r = 0
                    if first_full_j is not None:
                        slot_r = n + (r - 1) * (b - a) + first_full_j
                        past_r = int(past_key_values.get_seq_length(slot_r))
                    kv_len = past_r + S_r
                    full_r = torch.triu(
                        torch.full(
                            (1, 1, S_r, kv_len),
                            torch.finfo(h_packed.dtype).min,
                            dtype=h_packed.dtype,
                            device=h_packed.device,
                        ),
                        diagonal=past_r + 1,
                    )
            elif B_r == 1:
                lin_r = None
                if ctx.attention_mask is not None and ctx.attention_mask.ndim == 4:
                    full_r = ctx.attention_mask
                elif S_r == 1:
                    full_r = None
                else:
                    full_r = M.create_causal_mask(
                        config=cfg_ref,
                        inputs_embeds=h_packed,
                        attention_mask=None,
                        past_key_values=None,
                        position_ids=None,
                    )
            else:
                lin_r = valid_2d
                if ctx.attention_mask is not None and ctx.attention_mask.ndim == 4:
                    full_r = ctx.attention_mask
                else:
                    full_r = M.create_causal_mask(
                        config=cfg_ref,
                        inputs_embeds=h_packed,
                        attention_mask=valid_2d,
                        past_key_values=None,
                        position_ids=None,
                    )
            return {"full_attention": full_r, "linear_attention": lin_r}

        def stack_fn(h_packed: Tensor, r: int, ctx: BatchedStepContext) -> Tensor:
            layers = base_stack if r == 0 else aliases[r - 1]
            r_masks = _round_masks(h_packed, r, ctx)
            r_pe = position_embeddings if r == 0 else ctx.position_embeddings
            r_pos = text_position_ids if r == 0 else ctx.position_ids
            assert r_pe is not None
            for j, layer in enumerate(layers):
                def one(
                    x_in: Tensor,
                    layer: nn.Module = layer,
                    i: int = a + j,
                    pe: tuple[Tensor, Tensor] = r_pe,
                    lm: dict[str, Any] = r_masks,
                    pid: Tensor | None = r_pos,
                ) -> Tensor:
                    return call(
                        layer,
                        x_in,
                        i,
                        lambda *y, **k: nn.Module.__call__(layer, *y, **k),
                        pe=pe,
                        layer_masks=lm,
                        pos_ids=pid,
                    )

                h_packed = checkpoint(one, h_packed, use_reentrant=False) if ckpt else one(h_packed)
            return h_packed

        valid_mask = (
            raw_mask[:, raw_mask.shape[1] - embeds.shape[1] :]
            if isinstance(raw_mask, Tensor)
            and raw_mask.ndim == 2
            and raw_mask.shape[0] == embeds.shape[0]
            and raw_mask.shape[1] >= embeds.shape[1]
            else None
        )

        h = embeds
        for i in range(a):
            h = call(self.layers[i], h, i, self.layers[i])

        full_mask_in = masks["full_attention"]
        compaction_mask = (
            full_mask_in
            if isinstance(full_mask_in, Tensor) and full_mask_in.ndim == 4 and not has_past
            else None
        )
        drop_empty = (not has_past) or (embeds.shape[0] == 1)

        fmd = bool(getattr(self, "_mor_force_max_depth", c_mor.get("force_max_depth", False)))
        if kv_sharing:
            def stack_full(h_in: Tensor, r: int) -> Tensor:
                layers = base_stack if r == 0 else aliases[r - 1]
                for j, layer in enumerate(layers):
                    def one(x_in: Tensor, layer: nn.Module = layer, i: int = a + j) -> Tensor:
                        return call(layer, x_in, i, lambda *y, **k: nn.Module.__call__(layer, *y, **k))
                    h_in = checkpoint(one, h_in, use_reentrant=False) if ckpt else one(h_in)
                return h_in

            mor_out = token_choice_loop_full_context(
                stack_full,
                h,
                self.mor_router,
                valid_mask=valid_mask,
                force_max_depth=fmd,
                backend=c_mor.get("backend", "auto"),
            )
        else:
            mor_out = token_choice_loop_batched(
                stack_fn,
                h,
                self.mor_router,
                attention_mask=compaction_mask,
                position_embeddings=position_embeddings,
                position_ids=text_position_ids,
                valid_mask=valid_mask,
                force_max_depth=fmd,
                drop_empty_batches=drop_empty,
                backend=c_mor.get("backend", "auto"),
            )
        h = mor_out.hidden_states
        self.mor_route = mor_out.route
        self.mor_aux = mor_out.route.balancing_loss if self.training else None
        self.mor_z_loss = mor_out.route.z_loss if self.training else None

        for i in range(b, n):
            h = call(self.layers[i], h, i, self.layers[i])
        return M.Qwen3_5ModelOutputWithPast(last_hidden_state=self.norm(h), past_key_values=past_key_values)
