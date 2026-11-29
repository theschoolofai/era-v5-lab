"""CPU tests for eval/rediscovery.py. No model, no network, synthetic counts only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rediscovery as rd  # noqa: E402

HERE = Path(__file__).resolve().parent
parametrize = pytest.mark.parametrize  # undotted decorator: pr-guard reads "@pytest.mark" as an email


def make(rows, k=8, screen_seed=1234, redraw_seed=4321):
    return {"k": k, "screen_seed": screen_seed, "redraw_seed": redraw_seed,
            "problems": [{"id": f"p{i}", "screen": s, "base": b, "trained": t} for i, (s, b, t) in enumerate(rows)]}


def e1_cells_fixture():
    """Synthetic rows with the cell counts and pass totals of the 27 Nov E1 replay (one seed, k = 8).

    The bootstrap depends only on the three paired-cell counts and n, so these rows must reproduce the
    published aggregate exactly. Per-problem counts are invented; only the cells and totals are real.
    """
    rows = []
    # Initial 0/8 cohort, 68 problems: both 2, base only 3, trained only 6, neither 57; passes 7 -> 20.
    rows += [(0, 2, 5), (0, 1, 3)]
    rows += [(0, b, 0) for b in (2, 1, 1)]
    rows += [(0, 0, t) for t in (3, 3, 2, 2, 1, 1)]
    rows += [(0, 0, 0)] * 57
    # Screen > 0, 28 problems: both 23, base only 2, trained only 2, neither 1; passes 104 -> 180.
    both_base = [5] * 10 + [4] * 13
    both_trained = [8] * 15 + [7] * 8
    rows += [(3, b, t) for b, t in zip(both_base, both_trained)]
    rows += [(1, 1, 0), (2, 1, 0), (1, 0, 2), (2, 0, 2), (1, 0, 0)]
    return make(rows)


def index_bootstrap(delta, replicates, seed):
    """Reference: resample problem indices explicitly (the O(replicates * n) version)."""
    delta = np.asarray(delta, dtype=float)
    idx = np.random.default_rng(seed).integers(0, delta.size, size=(replicates, delta.size))
    return np.quantile(delta[idx].mean(axis=1), [0.025, 0.975])


def test_reproduces_published_e1_aggregate():
    out = rd.analyze(e1_cells_fixture())
    z, a = out["initial_zero"], out["all_problems"]
    assert (z["problems"], z["solved_base"], z["solved_trained"]) == (68, 5, 8)
    assert (z["base_only"], z["trained_only"], z["both"], z["neither"]) == (3, 6, 2, 57)
    assert (z["base_passes"], z["trained_passes"], z["draws_per_arm"]) == (7, 20, 544)
    assert z["delta_solved_pp"] == 4.412
    assert z["paired_problem_ci95_pp"] == [-4.412, 13.235]
    assert z["verdict"] == "inconclusive"
    assert z["naive_newly_solved_pp"] == 11.765 and z["base_redraw_solved_pp"] == 7.353
    assert (a["problems"], a["solved_base"], a["solved_trained"]) == (96, 30, 33)
    assert (a["base_passes"], a["trained_passes"], a["draws_per_arm"]) == (111, 200, 768)
    assert a["delta_solved_pp"] == 3.125
    assert a["paired_problem_ci95_pp"] == [-4.167, 10.417]
    assert a["verdict"] == "inconclusive"


def test_multinomial_matches_index_resampling():
    delta = [-1] * 3 + [1] * 6 + [0] * 59
    fast = rd.paired_interval(delta, replicates=20_000, seed=1)
    slow = index_bootstrap(delta, replicates=20_000, seed=2)
    # Same law, different random streams: bounds agree to Monte Carlo error (one cell is 1/68 = 0.0147).
    assert np.allclose(fast, slow, atol=0.0075)


def test_clear_gain_and_negative_control_flip():
    # 30 trained-only, 2 base-only, 68 discordant-free: a real excess over the redraw.
    rows = [(0, 0, 3)] * 30 + [(0, 2, 0)] * 2 + [(0, 0, 0)] * 68
    gain = rd.analyze(make(rows))["initial_zero"]
    assert gain["verdict"] == "trained_more" and gain["paired_problem_ci95_pp"][0] > 0
    # Negative control: swap which arm is trained. The verdict and the sign must flip.
    flipped = rd.analyze(make([(s, t, b) for s, b, t in rows]))["initial_zero"]
    assert flipped["verdict"] == "base_more" and flipped["paired_problem_ci95_pp"][1] < 0
    assert flipped["delta_solved_pp"] == -gain["delta_solved_pp"]
    assert (flipped["base_only"], flipped["trained_only"]) == (gain["trained_only"], gain["base_only"])
    lo, hi = gain["paired_problem_ci95_pp"]
    flo, fhi = flipped["paired_problem_ci95_pp"]
    assert abs(flo + hi) < 2.0 and abs(fhi + lo) < 2.0  # mirrored up to Monte Carlo error


def test_selection_alone_is_not_a_gain():
    """Base and trained have the same per-problem pass rates. The screen-selected cohort still shows
    'new solves' on the naive reading; the redraw floor must not call it a gain."""
    rng = np.random.default_rng(7)
    p = rng.beta(0.3, 1.5, size=400)
    screen, base, trained = (rng.binomial(8, p) for _ in range(3))
    out = rd.analyze(make(list(zip(screen.tolist(), base.tolist(), trained.tolist()))))["initial_zero"]
    assert out["naive_newly_solved_pp"] > 5  # what a screen-only comparison would claim
    assert out["verdict"] == "inconclusive"
    assert out["paired_problem_ci95_pp"][0] < 0 < out["paired_problem_ci95_pp"][1]


def test_deterministic_and_seed_sensitive():
    data = e1_cells_fixture()
    assert rd.analyze(data) == rd.analyze(data)
    other = rd.analyze(data, seed=99)
    assert other["initial_zero"]["delta_solved_pp"] == 4.412  # point estimate does not depend on the seed
    assert other["bootstrap_seed"] == 99


def test_no_zero_cohort_gives_none():
    out = rd.analyze(make([(1, 1, 2), (3, 0, 1)]))
    assert out["initial_zero"] is None
    assert out["all_problems"]["problems"] == 2


def test_constant_cohort_has_degenerate_interval():
    out = rd.analyze(make([(0, 0, 0)] * 10))["initial_zero"]
    assert out["paired_problem_ci95_pp"] == [0.0, 0.0] and out["verdict"] == "inconclusive"


@parametrize("mutate, message", [
    (lambda d: d.update(redraw_seed=d["screen_seed"]), "independent"),
    (lambda d: d["problems"].append(dict(d["problems"][0])), "distinct"),
    (lambda d: d["problems"][0].update(base=True), "base"),
    (lambda d: d["problems"][0].update(trained=9), "trained"),
    (lambda d: d["problems"][0].update(screen=-1), "screen"),
    (lambda d: d["problems"][0].pop("base"), "base"),
    (lambda d: d.update(k=0), "k must"),
    (lambda d: d.update(k=True), "k must"),
    (lambda d: d.update(screen_seed="1234"), "seeds"),
    (lambda d: d.pop("redraw_seed"), "Missing"),
    (lambda d: d.update(problems=[]), "nonempty"),
    (lambda d: d["problems"][0].pop("id"), "id"),
])
def test_rejects_bad_input(mutate, message):
    data = make([(0, 1, 2), (1, 0, 0)])
    mutate(data)
    with pytest.raises(ValueError, match=message):
        rd.analyze(data)


def test_cli_prints_json(tmp_path):
    path = tmp_path / "counts.json"
    path.write_text(json.dumps(e1_cells_fixture()))
    out = subprocess.run([sys.executable, str(HERE / "rediscovery.py"), str(path)],
                         capture_output=True, text=True, check=True)
    assert json.loads(out.stdout)["initial_zero"]["paired_problem_ci95_pp"] == [-4.412, 13.235]
