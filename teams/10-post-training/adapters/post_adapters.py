"""Post-training source adapters and loss reductions, each written to one line of ERA_V5_POSTTRAINING_DATA_CONTRACT (7 Dec 2026).
Pure functions on plain rows and tensors. Tested against the documented schemas with small rows; real-row runs are a separate step."""
from __future__ import annotations

from typing import Sequence

import numpy as np


# DATA-01: never use an implicit config. When2Call's default configuration is "test".
WHEN2CALL_TRAIN = {"sft": ("train_sft", "train"), "pref": ("train_pref", "train")}


def when2call_config(kind: str, config: str | None = None, split: str | None = None) -> tuple[str, str]:
    """The (config, split) to load. Refuses anything that is not the named training config and split."""
    if kind not in WHEN2CALL_TRAIN:
        raise ValueError(f"when2call kind must be one of {sorted(WHEN2CALL_TRAIN)}, not {kind!r}")
    want = WHEN2CALL_TRAIN[kind]
    got = (config or want[0], split or want[1])
    if got != want:
        raise ValueError(f"when2call {kind}: config/split {got} is not {want}; the dataset default is 'test'")
    return want


# DATA-02: rStar-Coder seed_sft positives need the literal booleans verified=True and is_passed=True.
def rstar_seed_sft_positive(row: dict) -> bool:
    return row.get("verified") is True and row.get("is_passed") is True


# DATA-03: problem family derived from the question text, never from an invented parent field.
def problem_family(question: str) -> str:
    import hashlib
    norm = " ".join(question.split()).casefold()
    return "pf:" + hashlib.sha256(norm.encode("utf-8")).hexdigest()[:20]


# PREF-03 / PREF-04: HelpSteer3 overall_preference: negative selects response1, positive selects response2, zero is a tie.
def helpsteer3_pair(row: dict) -> dict | None:
    """chosen/rejected from overall_preference. A tie returns None (it is not a strict pair); identical branches also return None."""
    p = row["overall_preference"]
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise TypeError("overall_preference must be a number")
    r1, r2 = row["response1"], row["response2"]
    if p == 0 or r1 == r2:
        return None
    chosen, rejected = (r1, r2) if p < 0 else (r2, r1)
    return {"prompt": row["context"], "chosen": chosen, "rejected": rejected, "strength": abs(p)}


# PREF-05: vanilla sigmoid DPO: sum of continuation log-probs per branch (prompt and padding excluded), then the pair loss.
def branch_logp(token_logps: np.ndarray, target_mask: np.ndarray) -> float:
    if token_logps.shape != target_mask.shape:
        raise ValueError("token_logps and target_mask must have the same shape")
    return float((token_logps * (target_mask != 0)).sum())


def dpo_loss(pol_chosen: float, pol_rejected: float, ref_chosen: float, ref_rejected: float, beta: float = 0.1) -> float:
    z = beta * ((pol_chosen - ref_chosen) - (pol_rejected - ref_rejected))
    return float(np.logaddexp(0.0, -z))  # -log sigmoid(z), stable


# SFT-05 / LOSS-01: the token-weighted SFT loss: sum of eligible token losses over the whole effective step / eligible token count.
def sft_step_loss(microbatches: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[float, int]:
    """microbatches: (per-token losses, 0/1 mask). Returns (loss, eligible tokens). Zero eligible tokens returns (0.0, 0): the caller must skip the update."""
    total, n = 0.0, 0
    for loss, mask in microbatches:
        m = mask != 0
        total += float(loss[m].sum())
        n += int(m.sum())
    return (total / n if n else 0.0), n
