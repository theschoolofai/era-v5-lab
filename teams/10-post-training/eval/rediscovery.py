"""Fresh-base redraw floor for "RL newly solved it" claims.

A problem that scored 0/k in the base screen and passes after training is not
evidence that training unlocked it: the screen selected problems by a noisy
draw, so a second base draw on the same problems also recovers some of them.
This tool compares, on the same problems, a fresh base redraw against the
trained redraw, both drawn independently of the screen.

Input is JSON (counts only, no text):

    {"k": 8, "screen_seed": 1234, "redraw_seed": 4321,
     "problems": [{"id": "...", "screen": 0, "base": 1, "trained": 2}, ...]}

`screen`, `base` and `trained` are integer success counts over k draws each.
`base` and `trained` must come from the same evaluation settings and a seed
different from the screen's. The output, per stratum (all problems, and the
problems that scored 0 in the screen):

- solved-at-least-once counts for the base redraw and the trained redraw, the
  four paired cells, and their difference in percentage points;
- a paired problem-level bootstrap interval for that difference;
- a verdict from the interval: `trained_more`, `base_more` or `inconclusive`;
- the naive "newly solved" rate a screen-only comparison would report;
- passes per draw for both arms (a separate endpoint).

The bootstrap resamples whole problems. Each problem contributes
d = [trained > 0] - [base > 0] in {-1, 0, 1}, so the mean of n resampled
problems depends only on how many of them fall in each of the three cells.
Drawing those three counts from a multinomial has the same law as resampling
problem indices, at O(replicates) cost instead of O(replicates * n).
"""
import argparse
import json
from pathlib import Path

import numpy as np

BOOTSTRAP_SEED = 2711
REPLICATES = 10_000
VERDICTS = {
    "trained_more": "more problems solved than a fresh base redraw at k attempts",
    "base_more": "fewer problems solved than a fresh base redraw at k attempts",
    "inconclusive": "interval includes 0: no excess-discovery claim for this cohort",
}


def paired_interval(delta, replicates=REPLICATES, seed=BOOTSTRAP_SEED):
    """95% percentile interval of mean(delta), delta in {-1, 0, 1}, by problem resampling."""
    delta = np.asarray(delta)
    n = delta.size
    cells = np.array([(delta == -1).sum(), (delta == 0).sum(), (delta == 1).sum()])
    samples = np.random.default_rng(seed).multinomial(n, cells / n, size=replicates)
    return np.quantile((samples[:, 2] - samples[:, 0]) / n, [0.025, 0.975])


def verdict(ci):
    lo, hi = ci
    if lo > 0:
        return "trained_more"
    if hi < 0:
        return "base_more"
    return "inconclusive"


def summarize(base, trained, k, replicates=REPLICATES, seed=BOOTSTRAP_SEED):
    base = np.asarray(base)
    trained = np.asarray(trained)
    n = base.size
    base_hit = base > 0
    trained_hit = trained > 0
    delta = trained_hit.astype(int) - base_hit.astype(int)
    ci = (100 * paired_interval(delta, replicates, seed)).round(3).tolist()
    return {"problems": n, "solved_base": int(base_hit.sum()), "solved_trained": int(trained_hit.sum()),
            "base_only": int((delta == -1).sum()), "trained_only": int((delta == 1).sum()),
            "both": int((base_hit & trained_hit).sum()), "neither": int((~base_hit & ~trained_hit).sum()),
            "delta_solved_pp": round(100 * delta.mean(), 3),
            "paired_problem_ci95_pp": ci,
            "base_passes": int(base.sum()), "trained_passes": int(trained.sum()), "draws_per_arm": k * n,
            "base_redraw_solved_pp": round(100 * base_hit.mean(), 3),
            "trained_solved_pp": round(100 * trained_hit.mean(), 3),
            "verdict": verdict(ci)}


def _check(data):
    for field in ("k", "screen_seed", "redraw_seed", "problems"):
        if field not in data:
            raise ValueError(f"Missing field: {field}")
    k = data["k"]
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if any(type(data[field]) is not int for field in ("screen_seed", "redraw_seed")):
        raise ValueError("Record both evaluation seeds as integers")
    if data["screen_seed"] == data["redraw_seed"]:
        raise ValueError("The redraw must use a seed independent of the screen")
    rows = data["problems"]
    if type(rows) is not list or not rows:
        raise ValueError("Expected a nonempty list of problems")
    ids = []
    for row in rows:
        if type(row) is not dict or "id" not in row:
            raise ValueError("Every problem needs an id")
        ids.append(row["id"])
        for name in ("screen", "base", "trained"):
            if type(row.get(name)) is not int or not 0 <= row[name] <= k:
                raise ValueError(f"Invalid success count for {name}: expected an int in [0, {k}]")
    if len(set(ids)) != len(ids):
        raise ValueError("Expected distinct problem ids")
    return k, rows


def analyze(data, replicates=REPLICATES, seed=BOOTSTRAP_SEED):
    k, rows = _check(data)
    counts = np.array([[row["screen"], row["base"], row["trained"]] for row in rows])
    out = {"k": k, "bootstrap_seed": seed, "bootstrap_replicates": replicates,
           "all_problems": summarize(counts[:, 1], counts[:, 2], k, replicates, seed)}
    zero = counts[counts[:, 0] == 0]
    if zero.size:
        sel = summarize(zero[:, 1], zero[:, 2], k, replicates, seed)
        # What a screen-only comparison would call "newly solved": every trained solve in a 0/k cohort.
        sel["naive_newly_solved_pp"] = sel["trained_solved_pp"]
        out["initial_zero"] = sel
    else:
        out["initial_zero"] = None
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("counts", type=Path, help="JSON file of per-problem success counts")
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    result = analyze(json.loads(args.counts.read_text()), args.replicates, args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
