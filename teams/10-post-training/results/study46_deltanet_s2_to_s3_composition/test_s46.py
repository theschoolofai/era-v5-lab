"""Regression tests for Study 46 Stage 2 -> Stage 3 weight handoff and committed artifact integrity."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_s46 import (  # noqa: E402
    ARMS_46,
    load_stage2_weights_and_fresh_muon,
    snapshot_active_weights,
    stage_delta_frobenius,
)


class _DummyLearner:
    def __init__(self):
        torch.manual_seed(0)
        self.active_names = ["w0", "w1"]
        self.initial = {"w0": torch.randn(4, 4), "w1": torch.randn(4, 4)}
        self.params = [torch.nn.Parameter(self.initial[n].clone()) for n in self.active_names]
        self.masters = [torch.nn.Parameter(self.initial[n].clone()) for n in self.active_names]
        self.configure_calls = 0

    def configure(self, **kwargs):
        self.configure_calls += 1
        for n, p, m in zip(self.active_names, self.params, self.masters, strict=True):
            p.data.copy_(self.initial[n])
            m.data.copy_(self.initial[n])
        return {"ok": True, **kwargs}


def test_stage2_snapshot_and_fresh_stage3_handoff_preserves_base_initial():
    lrn = _DummyLearner()
    base_w0 = lrn.initial["w0"].clone()
    with torch.no_grad():
        lrn.masters[0].add_(0.25)
        lrn.params[0].add_(0.25)
    snap = snapshot_active_weights(lrn)
    assert stage_delta_frobenius(lrn, snap) == 0.0
    load_stage2_weights_and_fresh_muon(lrn, snap, muon_lr=1e-4, ns_steps=1)
    assert lrn.configure_calls == 1
    assert torch.equal(lrn.initial["w0"], base_w0)
    assert torch.allclose(lrn.masters[0], snap["w0"])
    with torch.no_grad():
        lrn.masters[0].add_(0.5)
    assert abs(stage_delta_frobenius(lrn, snap) - 2.0) < 1e-5
    assert len(ARMS_46) == 5


def test_verify_s46_passes_end_to_end():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify_s46.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STUDY_46_VERIFY_PASS" in proc.stdout
    run = json.loads((ROOT / "out" / "run.json").read_text(encoding="utf-8"))
    assert run["hardware"] == "one cloud GPU"
