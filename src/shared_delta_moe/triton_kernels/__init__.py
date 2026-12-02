"""Fused Triton kernels for parameter aggregation and MoR token-choice routing (import needs triton)."""

from .fused import Delta, fused_moe_any as fused_moe
from .mor import (
    fused_mor_step_dispatch,
    fused_pack_4d_mask,
    fused_pack_rope,
    fused_token_choice_route,
)

__all__ = [
    "Delta",
    "fused_moe",
    "fused_mor_step_dispatch",
    "fused_pack_4d_mask",
    "fused_pack_rope",
    "fused_token_choice_route",
]
