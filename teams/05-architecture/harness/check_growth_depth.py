#!/usr/bin/env python3
"""Check all three real-size depth maps after inherited sparse upcycling.

Untrained CPU mechanics only. No optimizer, training, or checkpoint recovery.
"""

import argparse
import copy
import gc
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from check_growth_reference import sha256
from week2.config import load_runtime
from week2.growth_depth import build_depth_growth, load_depth_growth
from week2.growth_reference import state_sha256
from week2.growth_sparse import build_sparse_upcycle, load_sparse_upcycle
from week2.model import LanguageModel


MAPS = {
    "terminal_stack": [0, 1, 2, 3, 4, 5, 6, 7, 7],
    "interposed": [0, 1, 2, 3, 3, 4, 5, 6, 7],
    "interior_end": [0, 1, 2, 3, 4, 5, 6, 7, 3],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    inputs = json.loads(args.input_validation.read_text(encoding="utf-8"))
    identity = inputs["identity"]
    pinned = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
    if (identity["tokenizer_sha256"] != pinned or sha256(inputs["tokenizer_path"]) != pinned
            or sha256(inputs["table_path"]) != identity["table_file_sha256"]
            or inputs["lab_artifact_validation"] != "PASS: full vocabulary raw-byte comparison and content hash"):
        raise ValueError("Requires unchanged, fully validated frozen-p1536 artifacts")
    with np.load(inputs["table_path"], allow_pickle=False) as table:
        rows, lengths = table["bytes"].copy(), table["lengths"].copy()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1234)
    dense_spec = load_runtime(TEAM / "configs/arms/dryrun2.yaml")["model"]
    dense_spec.update(n_embd=768, n_layer=8, n_head=12, n_kv_head=4,
                      block_size=512, mtp=False, attn_pattern=["G"] * 8)
    dense_spec["moe"].update(num_experts=1, top_k=1, num_shared=0, ffn_hidden=1536)
    sparse_spec = copy.deepcopy(dense_spec)
    sparse_spec["moe"].update(num_experts=8, top_k=2, ffn_hidden=192)
    dense = LanguageModel(dense_spec, rows, lengths).eval()
    source = LanguageModel(sparse_spec, rows, lengths).eval()
    sparse_state, sparse_receipt = build_sparse_upcycle(dense, source, seed=101234)
    load_sparse_upcycle(dense, source, sparse_state, sparse_receipt, seed=101234)
    source_hash = state_sha256(source.state_dict())
    parent_hash = sparse_receipt["source_state_sha256"]
    del dense, sparse_state, sparse_receipt
    gc.collect()
    ids = torch.randint(0, 131072, (2, 8))
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[0, -3:] = False
    with torch.no_grad():
        original = source(ids, valid)
    candidates, receipts = {}, {}
    for name, mapping in MAPS.items():
        target_spec = copy.deepcopy(sparse_spec)
        target_spec.update(n_layer=9, attn_pattern=["G"] * 9)
        target = LanguageModel(target_spec, rows, lengths).eval()
        if (source.parameter_count(), target.parameter_count()) != (52671265, 57790753):
            raise ValueError("Actual depth-stage counts differ from the plan")
        rng = torch.get_rng_state().clone()
        state, receipt = build_depth_growth(source, target, layer_map=mapping)
        load_depth_growth(source, target, state, receipt, layer_map=mapping)
        if not torch.equal(rng, torch.get_rng_state()):
            raise ValueError("Depth conversion consumed training RNG")
        with torch.no_grad():
            manual = source.embedding(ids)
            for index in mapping:
                manual = source.blocks[index](manual, valid)
            manual = source.head(source.norm(manual))
            actual = target(ids, valid)
        torch.testing.assert_close(actual[valid], manual[valid], atol=1e-4, rtol=1e-4)
        if not bool(torch.isfinite(actual).all()):
            raise ValueError("Depth probe produced nonfinite logits")
        candidates[name] = {
            "status": "PASS", "layer_map_zero_based": mapping,
            "layer_map_one_based": [index + 1 for index in mapping],
            "target_parameters": target.parameter_count(), "converted_keys": len(receipt["entries"]),
            "target_state_sha256": state_sha256(target.state_dict()),
            "manual_composition_maximum_logit_error": float((actual[valid] - manual[valid]).abs().max()),
            "original_source_maximum_logit_change": float((actual[valid] - original[valid]).abs().max()),
            "head_transfer": receipt["head_transfer"],
            "new_copy_target_layers_zero_based": [layer["target_layer"] for layer in receipt["layers"] if layer["is_new_copy"]],
            "conversion_rng_preserved": True,
        }
        receipts[name] = receipt
        del state, target, receipt, actual, manual
        gc.collect()
    if source_hash != state_sha256(source.state_dict()):
        raise ValueError("Depth conversion changed source state")
    repo = TEAM.parents[1]
    files = [Path(__file__), TEAM / "harness/week2/growth_depth.py",
             TEAM / "harness/week2/growth_reference.py", TEAM / "harness/week2/growth_sparse.py",
             TEAM / "tests/test_week2_growth_depth.py", TEAM / "harness/week2/model.py",
             TEAM / "harness/week2/kas_v2.py", TEAM / "harness/week2/config.py"]
    report = {
        "status": "PASS", "scope": "Untrained CPU depth-conversion mechanics for all three planned maps",
        "source_is_trained": False, "training_tokens": 0, "optimizer_updates": 0,
        "checkpoint_resume_tested": False, "head_recovery_tested": False,
        "model_seed": 1234, "source_sparse_conversion_seed": 101234,
        "device": "cpu", "dtype": "float32", "threads": 2,
        "deterministic_algorithms": True, "torch_version": torch.__version__,
        "python_version": platform.python_version(), "platform": platform.platform(),
        "base_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "code_sha256": {str(path.relative_to(repo)).replace("\\", "/"): sha256(path) for path in files},
        "command_argv": sys.argv, "input_validation_sha256": sha256(args.input_validation),
        "artifacts": identity, "source_parameters": source.parameter_count(),
        "source_lineage": {"dense_state_sha256": parent_hash, "sparse_state_sha256": source_hash},
        "source_state_preserved": True, "synthetic_probe_valid_tokens": int(valid.sum()),
        "reference": "Independent composition of source blocks in the explicit layer-map order, then source final norm/head",
        "reference_tolerance": {"atol": 1e-4, "rtol": 1e-4}, "candidates": candidates,
        "differences": ["Destination has one extra copied block; its function differs from the original source",
                        "Layer maps differ in insertion position and source feeding the inherited head",
                        "Optimizer copy/reset intents recorded but not executed"],
        "limitations": ["No training-loss comparison, BPB, head recovery or winning-map selection",
                        "No optimizer/checkpoint/sampler/RNG migration or kill/resume test",
                        "Global-attention full-size prototype; hybrid-role guards covered by unit fixtures",
                        "No target-scale depth/width quality or eight-GPU performance claim"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("growth-depth-evidence.json", report), ("growth-depth-receipts.json", receipts)):
        (args.out / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "source_parameters": report["source_parameters"],
                      "candidates": candidates, "elapsed_seconds": report["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
