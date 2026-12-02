"""objective_v1 for quantized (or otherwise mismatched) rollouts: decoupled trust region + truncated IS, and a
first-update mask-starvation alarm.

Why (Lab 5 Design Task 4, teams/10-post-training/results/quant_rollout_tis_mbpp_20261130.md): stock objective_v1
masks a token when rho = exp(new_lp - sampler_lp) leaves [1 - eps, 1 + eps]. On the first update new_lp == old_lp,
so that mask is the sampler/trainer mismatch and nothing else. With 4-bit-class rollouts (Qwen2.5-Coder-0.5B, MBPP,
2 seeds) it removed 84 to 85% of the tokens the sampler gave probability < 0.1 and under 1% of those at >= 0.9,
and the arm lost its whole RL gain (Vq - Vb = -4.39 points, 98.33% interval -6.74 to -2.15).

The fix separates the two jobs the sampler ratio was doing:

    r_learner = exp(new_lp - old_lp)                        trust region on the learner's own step
    m         = 1 when 1 - eps <= r_learner <= 1 + eps      closed bounds, grpo.trust_region_mask
    w         = min(exp(old_lp - rollout_lp), tis_clip)     truncated IS for the sampler gap, detached
                (tis_mode="symmetric": clamp to [1/tis_clip, tis_clip])
    L         = - sum_{real tokens} m * w * A * new_lp / T  (+ kl_coef * k3 KL to ref_lp, token mean)
    T         = number of real completion tokens; a masked token adds 0 and still counts (objective_v1's T)

With rollout_lp None or equal to old_lp, w == 1.0 exactly and the loss is grpo.objective_v1_loss(new_lp, old_lp, ...)
bit for bit, loss and gradient (test_quant_objective.py checks both). On the first update r_learner == 1, so the
mask removes nothing and every rare token keeps its (bounded) gradient; on later PPO epochs the mask does its
trust-region job on the learner's drift only.

An IcePop-style option (zero the token when the sampler ratio leaves a band) is deliberately not offered: it is the
same starvation mechanism this module exists to remove.

audit_mask_starvation() is the alarm for runs that keep stock objective_v1: call it on each step's batch to measure
the share of real tokens whose sampler ratio is outside the band (= the share stock objective_v1 will mask), split
by sampler probability, and warn above WARN_MASKED_ABOVE (0.02).

WARN_MASKED_ABOVE is a warning to inspect, not a calibrated safe or hard-stop line. Measured points on Qwen2.5-Coder-0.5B
(MBPP, 8 steps, 2 seeds): 0.07% exact copy (gain separates), 1.9 to 3.2% pooled w8a16 (inconclusive, 3-point loss not
excluded; step 1 alone was 0.5 to 0.7% while steps 2 to 8 reached 1.6 to 5.2%, which is why the audit must run every
step), 6.2 to 6.5% w8a8_sim (inconclusive), 22 to 26% 4-bit (loss of 4.4 points, separates). No stop line between
6.5% and 22% is established.

All statistics are reduced on device and cross to the host in one transfer per call.
"""
from __future__ import annotations

import warnings

import torch

import grpo

BUCKETS = ("lt_0.1", "0.1_to_0.5", "0.5_to_0.9", "ge_0.9")
_EDGES = (0.1, 0.5, 0.9)
WARN_MASKED_ABOVE = 0.02
TIS_MODES = ("truncate", "symmetric")


class QuantMaskStarvationWarning(UserWarning):
    """The trust-region mask removes more than the warning threshold of real tokens."""


def _buckets(lp: torch.Tensor) -> torch.Tensor:
    """[k, T] log-probabilities -> [k, T] int64 bucket index 0..3 (p < 0.1, [0.1, 0.5), [0.5, 0.9), >= 0.9)."""
    p = lp.detach().double().exp()
    edges = torch.tensor(_EDGES, dtype=torch.float64, device=lp.device)
    return torch.bucketize(p, edges, right=True)


def _bucket_counts(bins: torch.Tensor, real: torch.Tensor, flags: list[torch.Tensor]) -> torch.Tensor:
    """[1 + len(flags), 4] counts: real tokens per bucket, then real & flag per bucket (one scatter, no loop over
    tokens). Padding adds 0 to every row because each row is ANDed with real."""
    rows = torch.stack([real] + [f & real for f in flags]).flatten(1).to(torch.int64)  # [F, N]
    out = torch.zeros(rows.shape[0], len(BUCKETS), dtype=torch.int64, device=bins.device)
    out.scatter_add_(1, bins.flatten().expand(rows.shape[0], -1), rows)
    return out


def _check_args(tr_eps, tis_clip, tis_mode):
    if not (tr_eps >= 0 and tr_eps < float("inf")):
        raise ValueError("tr_eps must be finite and >= 0")
    if tis_mode not in TIS_MODES:
        raise ValueError(f"tis_mode must be one of {TIS_MODES}")
    if tis_clip is not None and not (tis_clip >= 1.0 and tis_clip < float("inf")):
        raise ValueError("tis_clip must be finite and >= 1 (or None)")


def _core(new_lp, old_lp, rollout_lp, adv, real, tr_eps, tis_clip, tis_mode):
    """Shared by _terms and _loss: (numerator, inside, w or None, sampler ratio exp(s), tis-clipped bool, nonfinite)."""
    old64 = old_lp.detach().double()
    # learner trust region in float64 like grpo.objective_v1_terms, so boundary ratios compare as the reference does
    r_learner = torch.exp(torch.where(real, new_lp.detach().double() - old64, 0.0))
    inside = grpo.trust_region_mask(r_learner, tr_eps) & real
    bad = (~torch.isfinite(new_lp.detach()) | ~torch.isfinite(old_lp.detach()) | ~torch.isfinite(r_learner)) & real
    w, clipped = None, torch.zeros_like(real)
    if rollout_lp is None:
        ratio_s = torch.ones_like(old64)
    else:
        bad = bad | (~torch.isfinite(rollout_lp.detach()) & real)
        ratio_s = torch.exp(torch.where(real, old64 - rollout_lp.detach().double(), 0.0))  # pi_old / pi_rollout
        if tis_clip is not None:
            w64 = ratio_s
            if tis_mode == "symmetric":
                clipped = ((w64 > tis_clip) | (w64 < 1.0 / tis_clip)) & real
                w64 = w64.clamp(1.0 / tis_clip, tis_clip)
            else:
                clipped = (w64 > tis_clip) & real
                w64 = w64.clamp(max=tis_clip)
            w = torch.where(real, w64, 0.0)  # detached by construction (built from detached values)
    a = adv.to(new_lp.dtype)[:, None]
    coef = a if w is None else w.to(new_lp.dtype) * a
    num = -(torch.where(inside, new_lp, 0.0) * coef).sum()
    return num, inside, w, ratio_s, clipped, bad


def decoupled_objective_v1_terms(new_lp: torch.Tensor, old_lp: torch.Tensor, rollout_lp: torch.Tensor | None,
                                 adv: torch.Tensor, cmask: torch.Tensor, eps: float = grpo.TR_EPSILON,
                                 tis_clip: float | None = 2.0, tis_mode: str = "truncate") -> tuple[torch.Tensor, dict]:
    """Drop-in for grpo.objective_v1_terms in train.backward_objective_v1 (row chunks, batch-global T): returns the
    un-normalised numerator and device tensors only (no host sync) with objective_v1_terms' keys (tokens, inside,
    masked_pos, masked_neg, tokens_pos, tokens_neg, nonfinite; `inside` is now the LEARNER mask) plus additive
    sampler_outside, tis_clipped and tis_sum (float64), so summing chunks and groups stays exact."""
    _check_args(eps, tis_clip, tis_mode)
    real = cmask.bool()
    num, inside, w, ratio_s, clipped, bad = _core(new_lp, old_lp, rollout_lp, adv, real, eps, tis_clip, tis_mode)
    pos, neg = (adv > 0)[:, None] & real, (adv < 0)[:, None] & real
    out = ~inside & real
    s_out = ~grpo.trust_region_mask(ratio_s, eps) & real
    stats = {"tokens": real.sum(), "inside": inside.sum(), "masked_pos": (out & pos).sum(),
             "masked_neg": (out & neg).sum(), "tokens_pos": pos.sum(), "tokens_neg": neg.sum(), "nonfinite": bad.sum(),
             "sampler_outside": s_out.sum(), "tis_clipped": clipped.sum(),
             "tis_sum": (w if w is not None else real.double()).sum()}
    return num, stats


def decoupled_objective_v1_loss(new_lp: torch.Tensor, old_lp: torch.Tensor, rollout_lp: torch.Tensor | None,
                                adv: torch.Tensor, mask: torch.Tensor, *, tr_eps: float = grpo.TR_EPSILON,
                                tis_clip: float | None = 2.0, tis_mode: str = "truncate", kl_coef: float = 0.0,
                                ref_lp: torch.Tensor | None = None, warn_masked_above: float | None = WARN_MASKED_ABOVE,
                                is_first_epoch: bool = True, bucket_stats: bool = False) -> tuple[torch.Tensor, dict]:
    """new_lp (differentiable), old_lp, rollout_lp, ref_lp, mask: [k, T]; adv: [k] (kept groups only).

    Normalised by this call's real-token count T (objective_v1_loss's convention; the trainer uses
    decoupled_objective_v1_terms and its batch-global T instead). old_lp is the learner's own pre-update
    log-probability (train.py's no-grad forward), rollout_lp the sampler's (vLLM / quantized copy) or None for
    on-policy bf16 rollouts. tis_clip None means no weighting (w = 1). Returns (loss, stats); stats are Python numbers
    from one host transfer. Raises on a non-finite real token (objective_v1 contract).
    Warns QuantMaskStarvationWarning when is_first_epoch and the learner mask removes more than warn_masked_above of
    the real tokens: on the first update r_learner should be 1, so a non-zero share means old_lp is not the learner's
    own log-probability (for example the sampler's was passed), which is the starvation this objective prevents.
    """
    _check_args(tr_eps, tis_clip, tis_mode)
    real = mask.bool()
    n_real = real.sum()
    num, inside, w, ratio_s, clipped, bad = _core(new_lp, old_lp, rollout_lp, adv, real, tr_eps, tis_clip, tis_mode)
    loss = num / n_real.clamp_min(1)
    kl = torch.zeros((), device=new_lp.device, dtype=new_lp.dtype)
    if ref_lp is not None and kl_coef > 0:  # k3 to the reference, token mean (grpo.policy_loss's estimator)
        d = torch.where(real, ref_lp.detach() - new_lp, 0.0)
        kl = torch.where(real, torch.exp(d) - d - 1, 0.0).sum() / n_real.clamp_min(1)
        loss = loss + kl_coef * kl
    learner_out = ~inside & real
    s_out = ~grpo.trust_region_mask(ratio_s, tr_eps) & real
    w_eff = w if w is not None else real.double()
    scal = torch.stack([n_real.double(), learner_out.sum().double(), s_out.sum().double(), clipped.sum().double(),
                        w_eff.sum(), torch.where(real, w_eff, -float("inf")).amax(),  # -inf if no real token -> 0
                        bad.sum().double(), kl.detach().double()])
    if bucket_stats:
        bins = _buckets(rollout_lp if rollout_lp is not None else old_lp)
        scal = torch.cat([scal, _bucket_counts(bins, real, [learner_out, s_out]).double().flatten()])
    host = scal.tolist()  # the one host transfer
    tokens, l_out, s_out_n, n_clip, w_sum, w_max, n_bad, kl_v = host[:8]
    if n_bad:
        raise ValueError("non-finite log-probability or ratio on a real token (objective_v1 contract)")
    t = max(tokens, 1.0)
    stats = {"tokens": int(tokens), "learner_masked_frac": l_out / t, "sampler_outside_band_frac": s_out_n / t,
             "tis_mean": w_sum / t if tokens else 0.0, "tis_clipped_frac": n_clip / t,
             "tis_max": w_max if tokens else 0.0, "kl": kl_v}
    if bucket_stats:
        bc = [int(x) for x in host[8:]]
        stats["bucket_stats"] = {name: {"tokens": bc[i], "learner_masked": bc[4 + i], "sampler_outside": bc[8 + i]}
                                 for i, name in enumerate(BUCKETS)}
    if is_first_epoch and warn_masked_above is not None and stats["learner_masked_frac"] > warn_masked_above:
        warnings.warn(f"first-update learner mask removes {stats['learner_masked_frac']:.2%} of real tokens "
                      f"(> {warn_masked_above:.2%}); old_lp should be the learner's own pre-update log-probability",
                      QuantMaskStarvationWarning, stacklevel=2)
    return loss, stats


def audit_mask_starvation(old_lp: torch.Tensor, rollout_lp: torch.Tensor, mask: torch.Tensor, *,
                          tr_eps: float = grpo.TR_EPSILON, warn_above: float = WARN_MASKED_ABOVE,
                          warn: bool = True) -> dict:
    """Per-step audit for a stock objective_v1 run (call on every step's batch, not only step 1): the share of real
    tokens its sampler-ratio mask will remove, rho = exp(old_lp - rollout_lp) outside the closed band
    [1 - eps, 1 + eps], overall and per sampler probability bucket (p = exp(rollout_lp)), plus
    k3 = mean(exp(r) - 1 - r), r = old_lp - rollout_lp (as grpo.mismatch). Warns QuantMaskStarvationWarning when
    outside_band_frac > warn_above and warn is True (a warning to inspect, not a hard stop). One host transfer."""
    if not (tr_eps >= 0 and tr_eps < float("inf")):
        raise ValueError("tr_eps must be finite and >= 0")
    real = mask.bool()
    r = torch.where(real, old_lp.detach().double() - rollout_lp.detach().double(), 0.0)
    ratio = torch.exp(r)
    below = (ratio < 1.0 - tr_eps) & real
    above = (ratio > 1.0 + tr_eps) & real
    outside = below | above
    k3_sum = torch.where(real, torch.expm1(r) - r, 0.0).sum()
    bc = _bucket_counts(_buckets(rollout_lp), real, [outside, below, above]).double().flatten()
    host = torch.cat([torch.stack([real.sum().double(), outside.sum().double(), below.sum().double(),
                                   above.sum().double(), k3_sum]), bc]).tolist()
    tokens, n_out, n_below, n_above, k3s = host[:5]
    t = max(tokens, 1.0)
    c = [int(x) for x in host[5:]]
    res = {"tokens": int(tokens), "outside_tokens": int(n_out), "outside_band_frac": n_out / t,
           "below_frac": n_below / t, "above_frac": n_above / t, "k3": k3s / t,
           "buckets": {name: {"tokens": c[i], "outside": c[4 + i], "below": c[8 + i], "above": c[12 + i],
                              "outside_frac": c[4 + i] / c[i] if c[i] else None}
                       for i, name in enumerate(BUCKETS)}}
    res["warned"] = bool(warn and res["outside_band_frac"] > warn_above)
    if res["warned"]:
        lt = res["buckets"]["lt_0.1"]
        warnings.warn(f"stock objective_v1 would mask {res['outside_band_frac']:.2%} of real tokens "
                      f"(> {warn_above:.2%}); p < 0.1 bucket: {lt['outside']}/{lt['tokens']} masked. Use "
                      f"quant_objective.decoupled_objective_v1_loss or dr_grpo for these rollouts",
                      QuantMaskStarvationWarning, stacklevel=2)
    return res
