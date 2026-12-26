"""Real G5/G6/G7 terminal checkpoint and fresh-process recovery, no cloud IO."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

WORKER = Path(__file__).with_name("terminal_mixture_worker.py")


def run(root, mode, case, prefetch, steps=1):
    env = dict(
        os.environ,
        TERMINAL_TEST_ROOT=str(root),
        TERMINAL_TEST_PREFETCH=str(prefetch),
        TERMINAL_TEST_STEPS=str(steps),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TMPDIR=str(root),
    )
    log = root / (case + "-" + mode + ".log")
    with log.open("w") as output:
        p = subprocess.run(
            [sys.executable, "-B", str(WORKER), mode, case],
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=float(os.environ.get("TERMINAL_TEST_TIMEOUT_S", "180")),
        )
    assert p.returncode == 0, log.read_text()[-10000:]
    if mode != "setup":
        return json.loads((root / case / (mode + "-result.json")).read_text())


@pytest.mark.parametrize("prefetch", [0, 1])
def test_terminal_final_save_and_fresh_process_restore(tmp_path, prefetch):
    run(tmp_path, "setup", "healthy", prefetch)
    healthy = run(tmp_path, "healthy", "healthy", prefetch)
    run(tmp_path, "setup", "capped-final", prefetch)
    trained = run(tmp_path, "train", "capped-final", prefetch)
    resumed = run(tmp_path, "resume", "capped-final", prefetch)
    marker = {"position": 1, "status": "exhausted", "reason": "CapReached"}
    assert trained["next_batch"] == resumed["next_batch"] == marker
    assert trained["commits"] == [0, 1]
    assert "batches" not in resumed  # no data replay at a completed checkpoint
    for key in ("model", "optimizer", "torch_rng"):
        assert trained[key] == healthy[key] == resumed[key]
    assert trained["final_sampler"] == resumed["final_sampler"]
    assert trained["totals"] == resumed["totals"] == healthy["totals"]
    assert resumed["totals"]["processed"] == resumed["totals"]["accepted"] == 8
    assert resumed["totals"]["reserved"] == 0
    assert trained["terminal_fetch_unchanged"] and resumed["terminal_fetch_unchanged"]
    store = tmp_path / "capped-final" / "store" / "r1"
    latest = json.loads((store / "latest.json").read_text())
    assert latest["step"] == 1
    manifest = json.loads((store / latest["path"] / "MANIFEST.json").read_text())
    assert manifest["next_batch"] == marker
    # Pin a specific step to prevent fallback from hiding a mismatched terminal identity.
    invalid = run(tmp_path, "resume-invalid", "capped-final", prefetch)
    assert invalid["exit_code"] == 78
    assert "next batch saved=" in invalid["restore_error"]
    assert invalid["totals"] == resumed["totals"]


@pytest.mark.parametrize("prefetch", [0, 1])
def test_midrun_exhaustion_commits_then_holds_without_replay(tmp_path, prefetch):
    run(tmp_path, "setup", "capped-midrun", prefetch, steps=2)
    # Request a rapid interval save before the second fetch in the worker.
    first = run(tmp_path, "train", "capped-midrun", prefetch, steps=2)
    resumed = run(tmp_path, "resume", "capped-midrun", prefetch, steps=2)
    assert first["exit_code"] == resumed["exit_code"] == 78
    assert first["failed_fetch_unchanged"] and resumed["failed_fetch_unchanged"]
    assert first["totals"] == resumed["totals"]
    assert resumed["totals"]["processed"] == resumed["totals"]["accepted"] == 8
    assert "batches" not in resumed
    assert first["model"] == resumed["model"]
    assert first["optimizer"] == resumed["optimizer"]


@pytest.mark.parametrize("prefetch", [0, 1])
def test_raised_caps_resume_without_replay(tmp_path, prefetch):
    run(tmp_path, "setup", "healthy", prefetch, steps=2)
    healthy = run(tmp_path, "healthy", "healthy", prefetch, steps=2)
    run(tmp_path, "setup", "capped-raised", prefetch, steps=2)
    held = run(tmp_path, "train", "capped-raised", prefetch, steps=2)
    assert held["exit_code"] == 78
    resumed = run(tmp_path, "resume-raised", "capped-raised", prefetch, steps=2)
    assert "exit_code" not in resumed
    assert [batch["position"] for batch in resumed["batches"]] == [1]
    assert resumed["model"] == healthy["model"]
    assert resumed["optimizer"] == healthy["optimizer"]
    assert resumed["totals"] == healthy["totals"]
    assert resumed["totals"]["processed"] == resumed["totals"]["accepted"] == 16
    assert resumed["totals"]["reserved"] == 0
