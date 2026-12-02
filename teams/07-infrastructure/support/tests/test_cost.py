"""Cost checks. Run: python -m pytest -q support/tests/test_cost.py"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..")]
from cost import cost_model, find_unmanaged  # noqa: E402


def test_unmanaged_and_untagged():
    inst = json.load(open(os.path.join(HERE, "fixtures", "cost", "instances.json")))
    nodes = find_unmanaged.slurm_nodes(os.path.join(HERE, "fixtures", "cost", "sinfo.txt"))
    r = find_unmanaged.check(inst, nodes, {"gpu-node-8": 8, "gpu-node-8-prev": 8})
    assert {x["id"] for x in r["unmanaged"]} == {"i-0ccc", "i-0ddd"}   # forgotten box; running but "powered down"
    assert [x["id"] for x in r["untagged"]] == ["i-0ccc"]
    assert r["node_h_per_day_at_risk"] == 48 and r["gpu_h_per_day_at_risk"] == 384   # two 8-GPU nodes, 24 h


def test_young_and_waste():
    assert round(cost_model.young(60, 775 * 60) / 60) == 39          # Session 15 worked example: 39 min
    w = cost_model.waste_share(1800, 1, 300, 600 * 3600)
    assert 0 < w < 0.01


# ----------------------------------------------------------------------------- signal lead (TSAI, review of #1091)

def test_signal_lead_check(tmp_path, capsys):
    from cost import signal_lead as sl
    from common.events import emit
    # the lead comes from the one '#SBATCH --signal' line of the real main-run script
    assert sl.lead_from_sbatch(os.path.join(HERE, "..", "..", "slurm", "mainrun.sbatch")) == 300
    two = tmp_path / "two.sbatch"
    two.write_text("#SBATCH --signal=B:USR1@300\n#SBATCH --signal=B:USR1@120\n")
    with pytest.raises(ValueError, match="found 2"):
        sl.lead_from_sbatch(str(two))
    # 70% of 300 s is 210 s: at the limit passes, just over fails
    assert sl.check(150, 300, upload_delay_s=8.6, before_save_s=51.4)["pass"]
    assert not sl.check(150, 300, upload_delay_s=8.7, before_save_s=51.4)["pass"]
    # from events: the LARGEST checkpoint counts (stall + commit latency), not the newest or the slowest small one
    ev = tmp_path / "events"
    os.environ["V5_EVENTS_DIR"] = str(ev)
    try:
        emit("checkpoint.committed", step=10, bytes=2 * 2**30, stall_s=0.1, commit_latency_s=40.0)
        emit("checkpoint.committed", step=20, bytes=900 * 2**30, stall_s=2.0, commit_latency_s=230.0)
        emit("checkpoint.committed", step=30, bytes=1 * 2**30, stall_s=0.1, commit_latency_s=250.0)
    finally:
        del os.environ["V5_EVENTS_DIR"]
    with pytest.raises(SystemExit):                                         # --before-save-s is required
        sl.main(["--events", str(ev), "--lead-s", "300"])
    assert sl.main(["--events", str(ev), "--lead-s", "300", "--before-save-s", "0"]) == 1   # 232 s > 210 s
    out = capsys.readouterr().out
    assert out.startswith("FAIL signal lead: need 232.0 s of 300 s") and "step 20" in out
    assert sl.main(["--events", str(ev), "--lead-s", "400", "--before-save-s", "0"]) == 0   # 232 s <= 280 s
    assert sl.main(["--events", str(tmp_path / "none"), "--lead-s", "300", "--before-save-s", "0"]) == 2
