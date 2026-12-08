"""Checkpoint-only numerical diagnostics for Study 18 stored FP32 weights and eval tokens."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import sys

import torch

_S16_DIR = Path(__file__).resolve().parent.parent / "study16_sst_vs_fullft_mlp"
if str(_S16_DIR) not in sys.path:
    sys.path.insert(0, str(_S16_DIR))
from sst_projector import complements, project_two_sided  # noqa: E402


ZERO_GEOMETRY = {
    "weight_fro": 0.0,
    "spectral_r90_leak": 0.0,
    "spectral_r90_leak_study16_norm_ratio": 0.0,
    "delta_stable_rank_mean": 0.0,
    "delta_effective_rank_mean": 0.0,
    "nonzero_delta_matrices": 0,
}


class SpectralReference:
    """Reuse one Study 16 FP64 reference from the original, unadapted checkpoint."""

    @torch.no_grad()
    def __init__(self, weights):
        by_shape = defaultdict(list)
        for name, weight in weights.items():
            if weight.ndim != 2 or weight.dtype != torch.float32:
                raise ValueError("expected FP32 matrix master weights")
            by_shape[tuple(weight.shape)].append(name)
        self.groups = []
        errors = []
        for names in by_shape.values():
            for offset in range(0, len(names), 16):
                chunk = names[offset:offset + 16]
                anchor = torch.stack([weights[name] for name in chunk]).double()
                basis = complements(anchor, 0.90)
                self.groups.append((chunk, anchor, basis))
                for matrix in basis:
                    eye = torch.eye(matrix.shape[-1], dtype=matrix.dtype, device=matrix.device)
                    errors.append(((matrix.mT @ matrix) - eye).abs().amax())
        self.orthogonality_error = torch.stack(errors).amax().item()
        if not self.orthogonality_error < 1e-14:
            raise ValueError("r90 complement exceeds Study 16 FP64 Gram tolerance")

    @torch.no_grad()
    def measure(self, weights):
        totals = []
        for names, anchor, basis in self.groups:
            delta = torch.stack([weights[name] for name in names]).double().sub_(anchor)
            norm_sq = delta.square().sum(dim=(-2, -1))
            retained_sq = (delta - project_two_sided(delta, *basis)).square().sum()
            values = torch.linalg.svdvals(delta)
            active = norm_sq > 0
            stable = norm_sq / torch.where(active, values[:, 0].square(), 1.0)
            kept = torch.where(values > 1e-12, values, 0.0)
            sums = kept.sum(dim=-1, keepdim=True)
            probabilities = kept / torch.where(sums > 0, sums, 1.0)
            effective = (-torch.special.xlogy(probabilities, probabilities).sum(dim=-1)).exp()
            totals.append(torch.stack((norm_sq.sum(), retained_sq, active.sum(), stable.sum(),
                                       effective.masked_fill(~active | (sums[:, 0] == 0), 0).sum(),
                                       (sums[:, 0] > 0).sum())))
        energy, protected, count, stable, effective, effective_count = torch.stack(totals).sum(0).tolist()
        if not all(map(math.isfinite, (energy, protected, stable, effective))):
            raise ValueError("nonfinite displacement diagnostics")
        if not count:
            return dict(ZERO_GEOMETRY)
        fraction = protected / energy
        return {"weight_fro": math.sqrt(energy), "spectral_r90_leak": fraction,
                "spectral_r90_leak_study16_norm_ratio": math.sqrt(fraction),
                "delta_stable_rank_mean": stable / count,
                "delta_effective_rank_mean": effective / effective_count if effective_count else 0.0,
                "nonzero_delta_matrices": int(count)}


def margin_sums(logits, labels):
    """Return the sums of margin/std, margin, and population std over the provided targets."""
    total = torch.zeros(3, device=logits.device, dtype=torch.float64)
    for block, targets in zip(logits.split(128), labels.split(128), strict=True):
        scores = block.to(dtype=torch.float64, copy=True)
        index = targets[:, None]
        target = scores.gather(1, index)[:, 0]
        scores.scatter_(1, index, -torch.inf)
        margin = target - scores.amax(dim=1)
        scores.scatter_(1, index, 0.0)
        n = scores.shape[1] - 1
        mean = scores.sum(dim=1, keepdim=True) / n
        scores.sub_(mean).scatter_(1, index, 0.0)
        std = (scores.square_().sum(dim=1) / n).sqrt()
        total += torch.stack(((margin / std).sum(), margin.sum(), std.sum()))
    return total


@torch.no_grad()
def loss_and_margin(sft, wrapper, rows, device, micro_tokens):
    nll = torch.zeros((), device=device, dtype=torch.float64)
    diagnostics = torch.zeros(3, device=device, dtype=torch.float64)
    count = 0
    for group in sft.bench.plan_microbatches(rows, micro_tokens):
        batch = sft.bench.collate(group, 0)
        selected = batch.labels != sft.bench.IGNORE
        n = int(selected.sum())
        if not n:
            continue
        attention = None if len(group) == 1 else batch.attention_mask.to(device)
        hidden = wrapper.model(input_ids=batch.input_ids.to(device), attention_mask=attention).last_hidden_state
        logits = wrapper.lm_head(hidden[:, :-1][selected.to(device)])
        labels = batch.labels[selected].to(device)
        nll += torch.nn.functional.cross_entropy(logits.float(), labels, reduction="sum")
        diagnostics += margin_sums(logits, labels)
        count += n
    if not count:
        raise ValueError("eval rows have no supervised targets")
    nll, ratio, margin, std = (torch.cat((nll[None], diagnostics)) / count).tolist()
    return {"eval_nll": nll, "eval_margin_to_spread": ratio, "eval_margin_mean": margin,
            "eval_non_target_std_mean": std, "eval_target_tokens": count, "eval_rows": len(rows)}
