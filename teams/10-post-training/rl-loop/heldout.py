"""Held-out scoring with an honest error bar.

pass@1 per problem = mean reward over its k samples. The run is judged on the change in mean pass@1 between
step 0 and the end, measured on fresh samples each time (never the pass-rate filter's numbers: the filter kept
tasks whose first k samples were mixed, so re-using those numbers would bias step 0).

paired_bootstrap resamples PROBLEMS (not samples) with replacement, because the same problem is scored at both
points and problems differ far more than samples do. The 95% interval is the 2.5th to 97.5th percentile of the
resampled mean differences.

Coverage (opt-in, `train.heldout_pass_at_k`): pass@k and -log E[pass@k] on the same held-out samples, so a run can show whether a gain in pass@1 is
sharpening (pass@1 up, pass@k flat) or new capability (both up). Source: the post "How to Fit End-to-End Scaling Laws" (Cai, Roberts, Malladi,
16 Dec 2026, https://sadhikamalladi.github.io/blog/2026/12/16/end-to-end-scaling/), which tracks -log E[pass@k] for k = 1, 4 and 32 next to pass@1. pass@k per problem is the unbiased estimator 1 - C(n - c, k) / C(n, k) from n samples with c correct
(Chen et al. 2021), so it needs k <= n, the samples per held-out prompt (`train.eval_k`), and binary rewards: with a partial-credit reward "correct"
is not defined and `coverage` says so (binary: false) instead of inventing a threshold.
"""
from __future__ import annotations

import math

import torch


def paired_bootstrap(start: list[float], end: list[float], n: int = 10_000, seed: int = 0,
                     alpha: float = 0.05) -> dict:
    if len(start) != len(end) or not start:
        raise ValueError("start and end must be non-empty and score the same problems")
    s = torch.tensor(start, dtype=torch.float64)
    e = torch.tensor(end, dtype=torch.float64)
    d = e - s
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(d), (n, len(d)), generator=g)
    means = d[idx].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)).tolist()
    return {"problems": len(d), "start": round(float(s.mean()), 4), "end": round(float(e.mean()), 4),
            "diff": round(float(d.mean()), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "ci_excludes_zero": bool(lo > 0 or hi < 0), "resamples": n}


def parse_ks(spec) -> list[int]:
    """The k values of a pass@k request: a list of ints, or a comma-separated string ("1,4,32"). Sorted, unique, each a positive int."""
    if isinstance(spec, str):
        parts = [x for x in spec.replace(" ", "").split(",") if x != ""]
    else:
        parts = list(spec)
    ks = []
    for x in parts:
        if isinstance(x, bool) or (not isinstance(x, int) and not (isinstance(x, str) and x.lstrip("+").isdecimal())):
            raise ValueError(f"pass@k needs positive integers, got {x!r}")
        ks.append(int(x))
    if not ks or any(k < 1 for k in ks):
        raise ValueError("pass@k needs at least one k, each >= 1")
    return sorted(set(ks))


def check_ks(ks: list[int], n_samples: int) -> None:
    """Refuse a pass@k that the samples cannot give (k above the samples per held-out prompt), before any model loads."""
    if max(ks) > n_samples:
        raise ValueError(f"pass@k with k={max(ks)} needs at least {max(ks)} samples per held-out prompt; eval_k is {n_samples}. "
                         f"Raise eval_k to {max(ks)} or ask for a smaller k.")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k of one problem from n samples of which c are correct: 1 - C(n - c, k) / C(n, k)."""
    if not (0 <= c <= n) or not (1 <= k <= n):
        raise ValueError(f"pass_at_k needs 0 <= c <= n and 1 <= k <= n (got n={n}, c={c}, k={k})")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def correct_counts(scores: list[float], n: int) -> list[int] | None:
    """Correct samples per problem from per-problem mean rewards over n samples, or None when a reward is not 0/1
    (a mean times n that is not a whole number in [0, n] means some sample earned partial credit)."""
    out = []
    for x in scores:
        c = x * n
        r = round(c)
        if not (0 <= r <= n) or abs(c - r) > 1e-6:
            return None
        out.append(int(r))
    return out


def coverage(scores: list[float], n: int, ks: list[int], resamples: int = 2000, seed: int = 0, alpha: float = 0.05,
             rewards_binary: bool | None = None) -> dict:
    """pass@k for each k over the held-out problems, with a bootstrap interval over PROBLEMS (as paired_bootstrap).

    scores: per-problem mean reward over n samples (train.evaluate). Returns {"n", "problems", "binary", "pass_at_k": {k: {"mean", "ci_low",
    "ci_high", "neg_log"}}}; neg_log is -ln(mean), None when the mean is 0. When a reward is not 0/1 only n, problems and binary: false are returned.

    rewards_binary: what the per-SAMPLE rewards were (train.evaluate(sample_rewards=...) and the evaluation record's `binary_rewards`). False says some
    sample earned partial credit, whatever its problem's mean looks like (Team 12's review of #2319: the means [0.5, 0.5] over n=2 are whole counts
    [1, 1] and would have been read as binary); True or None still require the means to be whole counts. None means the samples are not known (a record
    written before they were kept): only the means can be checked, and a partial credit that sums to a whole number goes unseen."""
    if not scores:
        raise ValueError("coverage needs at least one problem")
    check_ks(ks, n)
    counts = None if rewards_binary is False else correct_counts(scores, n)
    base = {"n": n, "problems": len(scores)}
    if counts is None:
        return {**base, "binary": False}
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(counts), (resamples, len(counts)), generator=g)
    per_k = {}
    for k in ks:
        v = torch.tensor([pass_at_k(n, c, k) for c in counts], dtype=torch.float64)
        lo, hi = torch.quantile(v[idx].mean(1), torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)).tolist()
        mean = float(v.mean())
        per_k[str(k)] = {"mean": round(mean, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
                         "neg_log": round(-math.log(mean), 6) if mean > 0 else None}
    return {**base, "binary": True, "pass_at_k": per_k}
