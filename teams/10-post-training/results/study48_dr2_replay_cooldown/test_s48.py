"""Regression tests for Study 48 committed evidence, schedule invariants, and generic hardware hygiene."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def test_verify_s48_passes_and_checks_causal_ordering():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify_s48.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STUDY_48_VERIFY_PASS" in proc.stdout
    data = json.loads((ROOT / "out" / "summary.json").read_text(encoding="utf-8"))
    assert data["hardware"] == "one cloud GPU"
    assert len(data["arms"]) == 4
    c1 = data["arms"]["Muon_SR2p5_Cool183_HCFA10_CompassW61_LR5p5e3_s1234"]["checkpoints"][-1]
    c2 = data["arms"]["Muon_SR2p5_Cool183_HCFA10_CompassW61_LR5p5e3_s4242"]["checkpoints"][-1]
    l2 = data["arms"]["Muon_SR2p5_Late183_HCFA10_CompassW61_LR5p5e3_s4242"]["checkpoints"][-1]
    assert abs(c1["max_slice"] - c2["max_slice"]) < 0.001
    assert c2["closed"] > l2["closed"]
    assert c2["max_slice"] < l2["max_slice"]
