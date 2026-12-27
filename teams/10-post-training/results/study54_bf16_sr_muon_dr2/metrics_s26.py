"""Collect exact top singular values from the existing batched FP64 checkpoint SVD."""
import math

import torch

from metrics_s18 import SpectralReference as Study18Reference, ZERO_GEOMETRY as STUDY18_ZERO
from sst_projector import project_two_sided


ZERO_GEOMETRY = {**STUDY18_ZERO, "delta_spectral_norm_mean": 0.0, "delta_spectral_norm_max": 0.0}


class SpectralReference(Study18Reference):
    @torch.no_grad()
    def measure(self, weights):
        totals, maxima = [], []
        for names, anchor, basis in self.groups:
            delta = torch.stack([weights[name] for name in names]).double().sub_(anchor)
            norm_sq = delta.square().sum(dim=(-2, -1))
            retained_sq = (delta - project_two_sided(delta, *basis)).square().sum()
            values = torch.linalg.svdvals(delta)
            top = values[:, 0]
            maxima.append(top.amax())
            active = norm_sq > 0
            stable = norm_sq / torch.where(active, top.square(), 1.0)
            kept = torch.where(values > 1e-12, values, 0.0)
            sums = kept.sum(dim=-1, keepdim=True)
            probabilities = kept / torch.where(sums > 0, sums, 1.0)
            effective = (-torch.special.xlogy(probabilities, probabilities).sum(dim=-1)).exp()
            totals.append(torch.stack((norm_sq.sum(), retained_sq, active.sum(), stable.sum(),
                                       effective.masked_fill(~active | (sums[:, 0] == 0), 0).sum(),
                                       (sums[:, 0] > 0).sum(), top.sum())))
        reduced = torch.stack(totals).sum(0)
        energy, protected, count, stable, effective, effective_count, spectral_sum, spectral_max = (
            torch.cat((reduced, torch.stack(maxima).amax().view(1))).tolist())
        if not all(map(math.isfinite, (energy, protected, stable, effective, spectral_sum, spectral_max))):
            raise ValueError("nonfinite displacement diagnostics")
        if not count:
            return dict(ZERO_GEOMETRY)
        fraction = protected / energy
        return {"weight_fro": math.sqrt(energy), "spectral_r90_leak": fraction,
                "spectral_r90_leak_study16_norm_ratio": math.sqrt(fraction),
                "delta_stable_rank_mean": stable / count,
                "delta_effective_rank_mean": effective / effective_count if effective_count else 0.0,
                "nonzero_delta_matrices": int(count),
                "delta_spectral_norm_mean": spectral_sum / sum(len(names) for names, _, _ in self.groups),
                "delta_spectral_norm_max": spectral_max}

