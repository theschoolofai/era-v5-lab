#!/usr/bin/env python3
"""Untrained full-size sparse-conversion and finite-gradient CPU probe."""

import argparse
import copy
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
from check_growth_reference import sha256
from week2.config import load_runtime
from week2.growth_reference import state_sha256
from week2.growth_sparse import build_sparse_upcycle, load_sparse_upcycle
from week2.model import LanguageModel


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
    spec = load_runtime(TEAM / "configs/arms/dryrun2.yaml")["model"]
    spec.update(n_embd=768, n_layer=8, n_head=12, n_kv_head=4,
                block_size=512, mtp=False, attn_pattern=["G"] * 8)
    spec["moe"].update(num_experts=1, top_k=1, num_shared=0, ffn_hidden=1536)
    destination = copy.deepcopy(spec)
    destination["moe"].update(num_experts=8, top_k=2, ffn_hidden=192)
    source = LanguageModel(spec, rows, lengths).eval()
    target = LanguageModel(destination, rows, lengths).eval()
    if (source.parameter_count(), target.parameter_count()) != (52628257, 52671265):
        raise ValueError("Actual counts do not match the plan")
    settings = dict(seed=101234, perturbation_rms=0.001, router_std=0.01)
    source_hash, rng = state_sha256(source.state_dict()), torch.get_rng_state().clone()
    converted, receipt = build_sparse_upcycle(source, target, **settings)
    load_sparse_upcycle(source, target, converted, receipt, **settings)
    if not torch.equal(rng, torch.get_rng_state()):
        raise ValueError("Sparse conversion consumed training RNG")
    ratios = [entry["perturbation"]["realized_delta_rms"] / entry["perturbation"]["requested_delta_rms"]
              for entry in receipt["entries"] if "perturbation" in entry
              and entry["perturbation"]["requested_delta_rms"] > 0]
    if not ratios or max(abs(ratio - 1) for ratio in ratios) > 1e-4:
        raise ValueError("Realized perturbations differ from requested RMS by more than 1e-4 relative")
    loaded_hash = state_sha256(target.state_dict())

    # Synthetic IDs only: this is a finite-forward/backward and instrumentation
    # check, not held-out BPB, model quality or a throughput benchmark.
    ids = torch.randint(0, 131072, (2, 8))
    targets = torch.randint(0, 131072, ids.shape)
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[0, -3:] = False
    with torch.no_grad():
        original_logits = source(ids, valid)
        original_nll = F.cross_entropy(original_logits[valid], targets[valid])
    # Use the existing training-only load counter, while disabling head dropout.
    # Collect and clear pending balance counts without applying any update.
    target.train()
    target.head.eval()
    target.start_expert_load()
    sparse_logits = target(ids, valid)
    loads = target.finish_expert_load()
    target.clear_router_bias_load()
    target.eval()
    loss = F.cross_entropy(sparse_logits[valid], targets[valid])
    parameters = [(name, parameter) for name, parameter in target.blocks[0].moe.named_parameters()]
    gradients = torch.autograd.grad(loss, [parameter for _, parameter in parameters])
    if not bool(torch.isfinite(loss)) or not all(bool(torch.isfinite(g).all()) for g in gradients):
        raise ValueError("Nonfinite sparse probe or gradient")
    gradient_norms = {name: float(gradient.norm()) for (name, _), gradient in zip(parameters, gradients)}
    if gradient_norms["router.weight"] == 0:
        raise ValueError("Top-2 router did not receive a gradient in the synthetic probe")
    if any(sum(layer) != int(valid.sum()) * 2 for layer in loads):
        raise ValueError("Expert-load accounting includes padding or misses selections")
    if source_hash != state_sha256(source.state_dict()) or loaded_hash != state_sha256(target.state_dict()):
        raise ValueError("Probe changed persistent model state")

    repo = TEAM.parents[1]
    files = [Path(__file__), TEAM / "harness/check_growth_reference.py",
             TEAM / "harness/week2/growth_reference.py", TEAM / "harness/week2/growth_sparse.py",
             TEAM / "tests/test_week2_growth_sparse.py", TEAM / "harness/week2/model.py"]
    report = {
        "status": "PASS", "scope": "Untrained CPU sparse conversion and finite-gradient mechanics",
        "source_is_trained": False, "training_tokens": 0, "optimizer_updates": 0,
        "checkpoint_resume_tested": False,
        "base_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "code_sha256": {str(path.relative_to(repo)).replace("\\", "/"): sha256(path) for path in files},
        "command_argv": sys.argv, "input_validation_sha256": sha256(args.input_validation),
        "artifacts": identity, "torch_version": torch.__version__, "python_version": platform.python_version(),
        "platform": platform.platform(), "device": "cpu", "dtype": "float32", "threads": 2,
        "deterministic_algorithms": True, "model_seed": 1234, "conversion_policy": receipt["policy"],
        "source_parameters": source.parameter_count(), "target_parameters": target.parameter_count(),
        "source_state_sha256": source_hash, "target_state_sha256": loaded_hash,
        "converted_keys": len(receipt["entries"]), "expert_matrices_inherited_and_perturbed": len(ratios),
        "conversion_rng_preserved": True, "source_and_target_persistent_state_preserved": True,
        "realized_to_requested_delta_rms_range": [min(ratios), max(ratios)],
        "synthetic_probe": {"valid_tokens": int(valid.sum()), "top_k": 2,
                            "source_mean_nll": float(original_nll), "sparse_mean_nll": float(loss.detach()),
                            "nll_change": float(loss.detach() - original_nll),
                            "maximum_logit_change": float((sparse_logits[valid].detach() - original_logits[valid]).abs().max()),
                            "first_layer_gradient_norms": gradient_norms, "expert_load_per_layer": loads},
        "differences": ["Sparse top-2 routing changes source outputs; no equivalence claim",
                        "Inherited neuron partitions receive seeded RMS-scaled perturbations before down scaling",
                        "New router initialized separately; balancing bias zeroed",
                        "Unchanged input/head/attention/normalization roles copied exactly"],
        "limitations": ["No trained source, real-data BPB, recovery or architecture-quality evidence",
                        "Tiny synthetic load sample is not router-balance evidence",
                        "No optimizer/checkpoint migration, interruption or resume test",
                        "Elapsed check time is not training-throughput evidence"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("growth-sparse-receipt.json", receipt), ("growth-sparse-evidence.json", report)):
        (args.out / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "scope", "converted_keys",
                         "expert_matrices_inherited_and_perturbed", "realized_to_requested_delta_rms_range",
                         "elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    main()
