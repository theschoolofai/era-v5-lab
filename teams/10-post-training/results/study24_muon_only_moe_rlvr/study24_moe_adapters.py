"""Parameter classification used by the original Study 11 and Study 24 runs."""
from __future__ import annotations

import torch


def classify_param(name: str, param: torch.Tensor) -> str:
    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        return "embed_head"
    if param.ndim < 2:
        return "norm_or_1d"
    if name.endswith(".mlp.gate.weight"):
        return "gate"
    if name.endswith(".mlp.shared_expert_gate.weight"):
        return "shared_gate"
    if ".mlp.shared_expert." in name:
        return "shared"
    if ".mlp.experts." in name:
        return "routed"
    if ".self_attn." in name and name.rsplit(".", 2)[1] in ("q_proj", "k_proj", "v_proj", "o_proj"):
        return "attention"
    return "other"
