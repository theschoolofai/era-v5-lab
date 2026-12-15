"""#2056, part 1: the SFT entry point refuses a real G5 delivery (adapter status READY) without the native block (PT-002),
as build_policy_and_codec already does for RL. Without the gate, a delivered model would train on rows re-tokenised through
tokenizer JSON, a segmentation the production encoder never wrote. Only a delivery is gated: rehearsal, fixture and stand-in
bundles keep the legacy route. Uses the tiny Team 5 stand-in of test_sft_g5_resume.py (needs Team 5's harness: skipped
without it)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
for p in (HERE, TEAM10 / "rl-loop", TEAM10 / "sft", TEAM10 / "chat-format"):
    sys.path.insert(0, str(p))
try:
    import test_sft_g5_native as nat
    import test_sft_g5_resume as base
    from test_sft_g5_native import native_standin  # noqa: F401  (fixture)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import team5_adapter as ta  # noqa: E402

PT002 = "a real G5 delivery needs the adapter config block `native`"


def labelled(monkeypatch, status):
    """Every build returns the stand-in's bundle under this adapter status."""
    real = ta.build

    def build(config, device="cpu"):
        res = real(config, device)
        res.status = status
        return res
    monkeypatch.setattr(ta, "build", build)


def test_a_delivery_without_the_native_block_is_refused_before_any_training(standin, monkeypatch):
    labelled(monkeypatch, ta.READY)
    with pytest.raises(SystemExit, match=PT002):
        base._run(standin, "refused", "full", steps=2)
    assert not (standin / "refused" / "model.safetensors").exists()


@pytest.mark.parametrize("status", [ta.REHEARSAL_READY, ta.FIXTURE_READY])
def test_a_rehearsal_or_fixture_bundle_keeps_the_legacy_route(standin, monkeypatch, status):
    labelled(monkeypatch, status)
    out = base._run(standin, "legacy", "full", steps=2)
    assert out["route"] == "legacy-tokenizer" and out["optimizer"]["optim_steps"] == 2


def test_a_delivery_with_the_native_block_trains_its_native_records(native_standin, monkeypatch):
    d, _ = native_standin
    labelled(monkeypatch, ta.READY)
    out = nat._run(d, "native", "full", steps=2)
    assert out["route"] == "native" and out["native"]["valid_vocab_size"] == nat.VALID
    assert out["optimizer"]["optim_steps"] == 2
