"""V3-PF-001: the Muon summary takes batch and sequence from the resolved overrides and flags a raw rate that does not reconcile with them."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "jobs"))
import run_dryrun2_muon_ns as r  # noqa: E402

CFG = ["run.batch_size=8", "model.block_size=2048"]


def test_later_overrides_win_over_the_fixed_config_table():
    assert r._resolved_shape(CFG, [], 8, 2048) == (8, 2048)
    assert r._resolved_shape(CFG, ["model.block_size=4096", "run.batch_size=1"], 8, 2048) == (1, 4096)


def test_the_derived_rate_uses_the_resolved_work_and_reconciles_with_the_raw_rate():
    b, t = r._resolved_shape(CFG, ["model.block_size=4096", "run.batch_size=1"], 8, 2048)
    step_ms, tps = 1000.0, 4096.0
    assert r._rates(step_ms, b, t)["positions_per_s"] == tps               # was 16384: four times the raw rate
    assert r._work_check(tps, step_ms, b, t) == ""
    assert "implies 4096" in r._work_check(tps, step_ms, 8, 2048)         # the old denominator is caught
