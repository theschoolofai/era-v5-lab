"""Tests for prepare_199_rerun_configs.py (G10-4)."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

import prepare_199_rerun_configs as prep


def test_build_arm_configs_has_no_replace_and_matches_alpha_steps(tmp_path: Path):
    cfgs = prep.build_arm_configs(
        model_path="Qwen/Qwen2.5-0.5B-Instruct@main",
        tasks_path="/data/rl_math_omr_aops_v1.jsonl",
        train_ids="/data/train_ids.txt",
        heldout_ids="/data/heldout_ids.txt",
        instruction_file="/data/instruction.txt",
        out_root="/runs/g10_199",
        steps=60,
        max_new=1024,
        max_model_len=2048,
        seed=5678,
        dense=True,
    )
    assert set(cfgs.keys()) == {"full", "lora", "dt"}
    assert cfgs["full"]["train"]["lr"] == 5.0e-6
    assert cfgs["lora"]["train"]["lr"] == 1.0e-4
    assert cfgs["dt"]["train"]["lr"] == 3.0e-4
    assert cfgs["dt"]["train"]["dt"]["alpha_steps"] == 60
    for arm, cfg in cfgs.items():
        assert cfg["seed"] == 5678
        assert cfg["model"]["dense"] is True
        assert cfg["out_dir"] == f"/runs/g10_199/{arm}"
        assert cfg["train"]["save_trainable"] == f"/runs/g10_199/{arm}/trainable.pt"

    written = prep.write_bundle(tmp_path / "bundle", cfgs, "/runs/g10_199")
    assert (tmp_path / "bundle" / "run_all.sh").exists()
    manifest = json.loads((tmp_path / "bundle" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["pool_sha256_prefix"] == "43a7fc0e"
    for arm in ("full", "lora", "dt"):
        loaded = yaml.safe_load((tmp_path / "bundle" / f"{arm}.yaml").read_text(encoding="utf-8"))
        assert loaded == cfgs[arm]
    assert len(written) == 5
