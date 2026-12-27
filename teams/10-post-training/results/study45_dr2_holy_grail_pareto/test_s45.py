"""Regression tests for Study 45 committed evidence and generic hardware integrity."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def test_verify_s45_passes_and_checks_all_five_arms():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify_s45.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STUDY_45_VERIFY_PASS" in proc.stdout
    data = json.loads((ROOT / "out" / "summary.json").read_text(encoding="utf-8"))
    assert data["hardware"] == "one cloud GPU"
    assert len(data["arms"]) == 6
    assert data["mix_metadata"]["0.05"]["actual_replay_tok_frac"] < 0.30
    assert data["mix_metadata"]["0.1"]["actual_replay_tok_frac"] > 0.40
