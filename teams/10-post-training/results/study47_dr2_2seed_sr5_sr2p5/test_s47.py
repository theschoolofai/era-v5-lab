"""Regression tests for Study 47 committed evidence and generic hardware integrity."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def test_verify_s47_passes_and_checks_all_three_arms():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify_s47.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STUDY_47_VERIFY_PASS" in proc.stdout
    data = json.loads((ROOT / "out" / "summary.json").read_text(encoding="utf-8"))
    assert data["hardware"] == "one cloud GPU"
    assert len(data["arms"]) == 4
    assert data["mix_metadata"]["0.025"]["actual_replay_tok_frac"] < 0.16
    assert data["mix_metadata"]["0.05"]["actual_replay_tok_frac"] < 0.28
