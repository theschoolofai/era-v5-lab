"""Warn when AdamW trains routed MoE experts: AdamW has no idle-expert guard (#1885).

In Team 5's MoE layers every expert runs on every token (the fused path, #521), so an expert that no token chose gets an
all-zero gradient, not None. Muon skips such a matrix (`skip_zero_grad`, #875, `hybrid_optim.py`), but
`torch.optim.AdamW` skips only None: it still applies weight decay and the earlier moments, so an idle expert moves.

Team 10's three trainers keep `adamw` as their default optimizer so that dry run 2 and the bench stay comparable
(`capstone/test_adamw_default_unchanged.py`). This module does not change that default; it warns, once per optimizer
build, when the AdamW choice meets trainable routed-expert weights, so a main-run job on an MoE model passes
`--optimizer hybrid_muon` (RL: `train.optimizer: hybrid_muon`) on purpose.

Routed-expert names: harness/week2 `<layer>.moe.experts.<i>.{gate,up,down}.{weight,bias}` and the production stacks
`<layer>.W_gate`, `W_up`, `W_down` (`teams/05-architecture/production/router_mtp.py`). Shared experts and routers
are not routed experts and do not count.
"""
from __future__ import annotations

import re
import warnings
from typing import Iterable

import torch

ROUTED_EXPERT_RE = re.compile(r"(^|\.)experts\.\d+\.(gate|up|down)\.(weight|bias)$|(^|\.)W_(gate|up|down)$")


class AdamWIdleExpertWarning(UserWarning):
    """optimizer='adamw' with trainable routed-expert weights: idle experts still move under AdamW (#1885)."""


def routed_expert_names(named_params: Iterable[tuple[str, torch.Tensor]]) -> list[str]:
    """Names of trainable routed-expert tensors, sorted."""
    return sorted(n for n, p in named_params if p.requires_grad and ROUTED_EXPERT_RE.search(n))


def warn_if_adamw_on_experts(named_params: Iterable[tuple[str, torch.Tensor]], kind: str, *,
                             stacklevel: int = 2) -> int:
    """Warn (AdamWIdleExpertWarning) when `kind` is 'adamw' and any routed-expert tensor is trainable.

    Returns the number of trainable routed-expert tensors that AdamW will step (0 for any other optimizer kind)."""
    if str(kind) != "adamw":
        return 0
    names = routed_expert_names(named_params)
    if names:
        warnings.warn(
            f"optimizer='adamw' trains {len(names)} routed-expert tensors (e.g. {names[0]}): AdamW has no idle-expert "
            "guard, so an expert that no token chose still moves from weight decay and its earlier moments (#1885); "
            "Muon skips it (skip_zero_grad). For a main-run job on an MoE model pass --optimizer hybrid_muon "
            "(RL: train.optimizer: hybrid_muon). The adamw default stays for dry run 2 and bench parity.",
            AdamWIdleExpertWarning,
            stacklevel=stacklevel + 1,
        )
    return len(names)
