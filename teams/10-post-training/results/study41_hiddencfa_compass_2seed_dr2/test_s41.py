"""Regression tests for Study 41 committed evidence and integrity checks."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HW_FORBIDDEN = re.compile(r"(NVIDIA|H100|H200|A100|HBM3|80GB|141GB)", re.I)


def test_verify_study41_passes_and_summary_uses_generic_hardware():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify_study41.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STUDY_41_VERIFY_PASS" in proc.stdout
    summary_text = (ROOT / "out" / "summary.json").read_text()
    assert not HW_FORBIDDEN.search(summary_text)
    data = json.loads(summary_text)
    assert data["hardware"] == "one cloud GPU"
    assert len(data["arms"]) == 5
