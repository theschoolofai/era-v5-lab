"""Unit tests for PR 2: sft_job_v1.py pre-flight guards, flag forwarding, short-circuit, and compare."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CAPSTONE = Path(__file__).resolve().parent
TEAM10 = CAPSTONE.parent
sys.path[:0] = [str(CAPSTONE), str(TEAM10 / "sft"), str(TEAM10 / "rl-loop")]

import sft_job_v1  # noqa: E402


def _base_args(tmp_path: Path, **overrides):
    ckpt = tmp_path / "checkpoint.pt"
    manifest = tmp_path / "manifest.json"
    heldout = tmp_path / "heldout.jsonl"
    pack = tmp_path / "pack.jsonl"
    for p in (ckpt, heldout, pack):
        p.write_text("x", encoding="utf-8")
    manifest.write_text(json.dumps({"config": {"model": {"block_size": 2048}}}), encoding="utf-8")
    defaults = dict(
        g5_root=tmp_path,
        run_folder=tmp_path,
        tokenizer=tmp_path / "tok.json",
        byte_table=tmp_path / "bt.npz",
        duplicate_rows=None,
        pos_dim=None,
        heldout=heldout,
        heldout_sources=None,
        eval_batch_tokens=256,
        packs=[pack],
        native_dictionary_dir=None,
        native_encoder=None,
        native_dictionary_sha=None,
        native_encoder_sha=None,
        firewall_record=sft_job_v1.sft_slice_firewall_record(),
        no_pack_check=True,
        max_tokens=2048,
        dev_rows=4,
        rl_tasks=None,
        rl_ids=None,
        rl_k=2,
        rl_max_new=64,
        rl_limit=4,
        rl_seconds=0.0,
        method="full",
        dt_targets="g5_mlp",
        dt_alpha_start=100.0,
        dt_alpha_end=1000.0,
        dt_lambda=1e-5,
        dt_eta=0.05,
        dt_prior_strength=3.0,
        dt_unseen="official",
        dt_calib_rows=8,
        lr=1e-4,
        optimizer="adamw",
        muon_lr=None,
        marker_lr=1e-3,
        steps=10,
        batch=4,
        max_train_seconds=60.0,
        deadline_minutes=0.0,
        gen_limit=4,
        gen_max_new=32,
        gen_seconds=0.0,
        seed=1,
        no_git=True,
        origin="g10_rehearsal",
        probe_file=None,
        device="cpu",
        keep_weights_dir=None,
        keep_arm=None,
        keep_canary_state_dir=None,
        grad_checkpointing=False,
        micro_tokens=None,
        exposure_budget=None,
        paid_launch=False,
        out=tmp_path / "out",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_parse_args_and_sft_cmd_forwarding(tmp_path):
    budget = tmp_path / "budget.json"
    a = sft_job_v1.parse_args([
        "--g5-root", str(tmp_path),
        "--run-folder", str(tmp_path),
        "--tokenizer", str(tmp_path / "tok.json"),
        "--byte-table", str(tmp_path / "bt.npz"),
        "--heldout", str(tmp_path / "h.jsonl"),
        "--eval-batch-tokens", "512",
        "--packs", str(tmp_path / "p.jsonl"),
        "--grad-checkpointing",
        "--micro-tokens", "1024",
        "--exposure-budget", str(budget),
        "--paid-launch",
        "--out", str(tmp_path / "out"),
    ])
    cmd = sft_job_v1.sft_cmd(a, tmp_path / "adapter.yaml", tmp_path / "a2.jsonl", tmp_path / "dev.jsonl",
                              tmp_path / "sft_a2", steps=10, no_before=False)
    assert "--grad-checkpointing" in cmd
    assert "--paid-launch" in cmd
    assert cmd[cmd.index("--micro-tokens") + 1] == "1024"
    assert cmd[cmd.index("--exposure-budget") + 1] == str(budget)

    plain = _base_args(tmp_path)
    cmd_plain = sft_job_v1.sft_cmd(plain, tmp_path / "adapter.yaml", tmp_path / "a2.jsonl", tmp_path / "dev.jsonl",
                                    tmp_path / "sft_a2", steps=10, no_before=False)
    for flag in ("--grad-checkpointing", "--micro-tokens", "--exposure-budget", "--paid-launch"):
        assert flag not in cmd_plain


def test_check_run_and_inputs_requires_heldout_and_sources(tmp_path, monkeypatch):
    import make_adapter_config  # noqa: PLC0415
    import sft_slice_v1  # noqa: PLC0415

    monkeypatch.setattr(sft_job_v1.probe, "check_pins", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(sft_job_v1, "check_run_and_inputs", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(sft_job_v1, "check_g5_sources", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(make_adapter_config, "write_config", lambda cfg, *a, **k: cfg)
    monkeypatch.setattr(sft_slice_v1, "build", lambda *a, **k: pytest.fail("must not build rows when heldout is missing"))

    out1 = tmp_path / "out1"
    out1.mkdir()
    a1 = _base_args(tmp_path, heldout=tmp_path / "missing_heldout.jsonl", out=out1)
    assert sft_job_v1.run(a1, out1) == 1
    assert "heldout" in json.loads((out1 / "inputs.json").read_text(encoding="utf-8"))["error"]

    out2 = tmp_path / "out2"
    out2.mkdir()
    a2 = _base_args(tmp_path, heldout_sources=tmp_path / "missing_sources.jsonl", out=out2)
    assert sft_job_v1.run(a2, out2) == 1
    assert "heldout_sources" in json.loads((out2 / "inputs.json").read_text(encoding="utf-8"))["error"]


def test_run_short_circuits_sft_a4_when_sft_a2_fails(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    a = _base_args(tmp_path, out=out)

    import make_adapter_config  # noqa: PLC0415
    import sft_slice_v1  # noqa: PLC0415

    monkeypatch.setattr(sft_job_v1.probe, "check_pins", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(sft_job_v1, "check_run_and_inputs", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(sft_job_v1, "check_g5_sources", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(make_adapter_config, "write_config", lambda cfg, *a, **k: cfg)
    monkeypatch.setattr(sft_slice_v1, "build", lambda *a, **k: {"ok": True})

    seen_arms = []

    def fake_run_arm(out_dir, arm, cmd, timeout=None, canary_dest=None):
        seen_arms.append(arm)
        raise RuntimeError("boom in a2")

    monkeypatch.setattr(sft_job_v1, "run_arm", fake_run_arm)
    rc = sft_job_v1.run(a, out)
    assert rc == 1
    assert seen_arms == ["a2"]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["steps"] == 3
    assert summary["failed_steps"] == ["sft_a2"]
    assert not (out / "sft_a4.json").exists()


def test_screen_metrics_empty_returns_none_and_compare_includes_base(tmp_path, monkeypatch):
    empty = sft_job_v1.screen_metrics(
        {"per_row": [["r1", 1, 1, 0, 10]]},
        {"k": 4, "prompts": 1, "skipped_too_long": 0, "per_prompt": [["p1", 2, 1, 1]]},
        gen_ids=[],
        rl_ids=[],
    )
    assert empty["format_prompts"] == 0
    assert empty["format_validity"] is None
    assert empty["closed_im_end"] is None
    assert empty["hit_budget"] is None
    assert empty["mean_gen_tokens"] is None
    assert empty["rl_prompts"] == 0
    assert empty["rl_pass_rate"] is None
    assert empty["rl_code_fence_share"] is None
    assert empty["rl_runs_share"] is None

    out = tmp_path / "out"
    out.mkdir()
    a = _base_args(tmp_path, out=out, steps=5)

    import make_adapter_config  # noqa: PLC0415
    import sft_slice_v1  # noqa: PLC0415

    monkeypatch.setattr(sft_job_v1.probe, "check_pins", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(sft_job_v1, "check_run_and_inputs", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(sft_job_v1, "check_g5_sources", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(make_adapter_config, "write_config", lambda cfg, *a, **k: cfg)
    monkeypatch.setattr(sft_slice_v1, "build", lambda *a, **k: {"ok": True})

    base_block = {
        "forgetting": {"val/bpb": 1.0},
        "generation": {"per_row": [["r1", 1, 1, 0, 5]]},  # base only reached r1!
        "rl_screen": {"k": 2, "prompts": 1, "skipped_too_long": 0, "per_prompt": [["p1", 1, 1, 1]]},
    }

    seen_steps = {}

    def fake_run_arm(out_dir, arm, cmd, timeout=None, canary_dest=None):
        seen_steps[arm] = int(cmd[cmd.index("--steps") + 1])
        arm_dir = out_dir / f"sft_{arm}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        rep = {
            "log": [{"loss": 1.0}],
            "train_seconds": 1.0,
            "after": {
                "forgetting": {"val/bpb": 1.01},
                "generation": {"per_row": [["r1", 1, 1, 0, 5], ["r2", 0, 0, 1, 8]]},
                "rl_screen": {"k": 2, "prompts": 2, "skipped_too_long": 0,
                              "per_prompt": [["p1", 2, 1, 1], ["p2", 0, 0, 0]]},
            },
        }
        (arm_dir / "sft_report.json").write_text(json.dumps(rep), encoding="utf-8")
        return {"ok": True, "steps_completed": 0 if arm == "a2" else int(cmd[cmd.index("--steps") + 1]),
                **({"before": base_block} if arm == "a2" else {})}

    monkeypatch.setattr(sft_job_v1, "run_arm", fake_run_arm)
    rc = sft_job_v1.run(a, out)
    assert rc == 0
    cmp_rep = json.loads((out / "compare.json").read_text(encoding="utf-8"))
    # Base reached 1 row/prompt while A2/A4 reached 2 -> common_prefix must be 1!
    assert cmp_rep["compared_on"] == {"format_rows": 1, "rl_prompts": 1}
    # steps_completed == 0 on a2 must forward 0 to a4, not fall back to a.steps (5)
    assert seen_steps == {"a2": 5, "a4": 0}
