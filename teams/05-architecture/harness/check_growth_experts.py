#!/usr/bin/env python3
"""Real-size 8-to-16 expert growth and depth-then-expert composition checks."""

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
from torch.nn import functional as F

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from check_growth_depth import MAPS
from check_growth_reference import sha256
from week2.config import load_runtime
from week2.growth_depth import build_depth_growth, load_depth_growth
from week2.growth_experts import build_expert_growth, load_expert_growth
from week2.growth_reference import state_sha256
from week2.growth_sparse import build_sparse_upcycle, load_sparse_upcycle
from week2.model import LanguageModel


def case(source, rows, lengths, ids, valid, expected_parameters):
    source.eval()
    spec = copy.deepcopy(source.spec)
    spec["moe"]["num_experts"] = 16
    target = LanguageModel(spec, rows, lengths).eval()
    if target.parameter_count() != expected_parameters:
        raise ValueError("Expert-growth actual parameter count differs from plan")
    before, rng = state_sha256(source.state_dict()), torch.get_rng_state().clone()
    state, receipt = build_expert_growth(source, target, seed=201234)
    load_expert_growth(source, target, state, receipt, seed=201234)
    if not torch.equal(rng, torch.get_rng_state()):
        raise ValueError("Expert growth consumed training RNG")
    loads, hooks = {}, []

    def observe(index):
        def hook(moe, arguments):
            x, active = arguments
            scores = F.linear(x.reshape(-1, x.shape[-1]).float(), moe.router.weight.float()).softmax(-1)
            selection = scores + moe.router_bias if moe.balance_gamma != 0 else scores
            chosen = selection.topk(moe.topk, dim=-1).indices[active.reshape(-1)]
            collapsed = (chosen[:, 0] % 8 == chosen[:, 1] % 8).float().mean()
            loads[str(index)] = {
                "expert_load": torch.bincount(chosen.reshape(-1), minlength=16).tolist(),
                "fraction_tokens_selecting_one_parent_family": float(collapsed),
            }
        return hook

    try:
        for index, block in enumerate(target.blocks):
            hooks.append(block.moe.register_forward_pre_hook(observe(index)))
        with torch.no_grad():
            original, actual = source(ids, valid), target(ids, valid)
        if not bool(torch.isfinite(actual).all()):
            raise ValueError("Nonfinite expert-growth probe")
        if any(sum(value["expert_load"]) != int(valid.sum()) * 2 for value in loads.values()):
            raise ValueError("Expert-family probe counts include padding or miss selections")
    finally:
        for hook in hooks:
            hook.remove()
    if state_sha256(source.state_dict()) != before:
        raise ValueError("Expert growth changed source state")
    result = {
        "status": "PASS", "source_parameters": source.parameter_count(),
        "target_parameters": target.parameter_count(), "converted_keys": len(receipt["entries"]),
        "source_state_sha256": before, "target_state_sha256": state_sha256(target.state_dict()),
        "parent_map": receipt["parent_map"], "top_k": 2,
        "conversion_rng_preserved": True, "source_state_preserved": True,
        "synthetic_maximum_logit_change": float((actual[valid] - original[valid]).abs().max()),
        "synthetic_family_load_by_layer": loads,
    }
    return result, receipt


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
    sparse = LanguageModel(sparse_spec, rows, lengths).eval()
    state, note = build_sparse_upcycle(dense, sparse, seed=101234)
    load_sparse_upcycle(dense, sparse, state, note, seed=101234)
    dense_hash, sparse_hash = note["source_state_sha256"], state_sha256(sparse.state_dict())
    del state, note, dense
    gc.collect()
    ids = torch.randint(0, 131072, (2, 8))
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[0, -3:] = False
    expert_only, first_receipt = case(sparse, rows, lengths, ids, valid, 81031969)
    gc.collect()
    depth_spec = copy.deepcopy(sparse_spec)
    depth_spec.update(n_layer=9, attn_pattern=["G"] * 9)
    depth = LanguageModel(depth_spec, rows, lengths).eval()
    # Interposed is a composition fixture, not a quality-selected winning map.
    mapping = MAPS["interposed"]
    state, depth_receipt = build_depth_growth(sparse, depth, layer_map=mapping)
    load_depth_growth(sparse, depth, state, depth_receipt, layer_map=mapping)
    del state, sparse
    gc.collect()
    combined, second_receipt = case(depth, rows, lengths, ids, valid, 89696545)
    repo = TEAM.parents[1]
    paths = [Path(__file__), TEAM / "harness/check_growth_depth.py",
             TEAM / "harness/week2/growth_reference.py", TEAM / "harness/week2/growth_sparse.py",
             TEAM / "harness/week2/growth_depth.py", TEAM / "harness/week2/growth_experts.py",
             TEAM / "tests/test_week2_growth_experts.py", TEAM / "harness/week2/model.py"]
    report = {
        "status": "PASS", "scope": "Untrained CPU expert-family and composed-path mechanics",
        "source_is_trained": False, "training_tokens": 0, "optimizer_updates": 0,
        "checkpoint_resume_tested": False, "router_recovery_tested": False,
        "device": "cpu", "dtype": "float32", "threads": 2, "model_seed": 1234,
        "torch_version": torch.__version__, "python_version": platform.python_version(),
        "platform": platform.platform(), "deterministic_algorithms": True,
        "base_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "code_sha256": {str(path.relative_to(repo)).replace("\\", "/"): sha256(path) for path in paths},
        "command_argv": sys.argv, "input_validation_sha256": sha256(args.input_validation),
        "artifacts": identity, "lineage": {"dense_state_sha256": dense_hash,
                                           "sparse_state_sha256": sparse_hash,
                                           "composition_depth_map_zero_based": mapping,
                                           "composition_map_quality_selected": False},
        "synthetic_valid_tokens": int(valid.sum()),
        "expert_only": expert_only, "depth_then_expert": combined,
        "differences": ["Expert count doubles at fixed top-k; each target maps to parent child_id modulo 8",
                        "Experts and router rows inherit and receive seeded relative-RMS perturbations",
                        "Balance bias divided by two as a copy-only softmax-selection reference",
                        "Clones may crowd out source families; no output-equivalence claim"],
        "limitations": ["Family counts use only 13 untrained synthetic valid tokens; not router-balance or training-quality evidence",
                        "No probabilistic routing window or router recovery test",
                        "No optimizer/checkpoint migration or kill/resume evidence",
                        "Interposed depth map used only to test composition; no winning map chosen"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    receipts = {"expert_only": first_receipt, "preparation_depth": depth_receipt,
                "depth_then_expert": second_receipt}
    for name, value in (("growth-expert-evidence.json", report), ("growth-expert-receipts.json", receipts)):
        (args.out / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "expert_only_parameters": expert_only["target_parameters"],
                      "combined_parameters": combined["target_parameters"],
                      "expert_only_keys": expert_only["converted_keys"],
                      "combined_keys": combined["converted_keys"],
                      "elapsed_seconds": report["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
