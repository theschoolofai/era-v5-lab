#!/usr/bin/env python3
"""CPU checks of the real 52.6M G5 model and all-expert copy reference.

No training, optimizer updates, perturbation, sparse-quality evaluation, or
checkpoint migration. Inputs must match the previously validated artifact report.
"""

import argparse
import copy
import hashlib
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
from week2.config import load_runtime
from week2.growth_reference import build_copy_reference, load_copy_reference, state_sha256
from week2.model import LanguageModel


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def max_abs(actual, expected):
    return float((actual - expected).abs().max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    inputs = json.loads(args.input_validation.read_text(encoding="utf-8"))
    tokenizer, table = Path(inputs["tokenizer_path"]), Path(inputs["table_path"])
    identity = inputs["identity"]
    pinned = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
    if (identity["tokenizer_sha256"] != pinned or sha256(tokenizer) != pinned
            or sha256(table) != identity["table_file_sha256"]):
        raise ValueError("Input artifacts changed or are not frozen-p1536")
    if inputs["lab_artifact_validation"] != "PASS: full vocabulary raw-byte comparison and content hash":
        raise ValueError("Requires the preceding complete lab artifact validation")
    with np.load(table, allow_pickle=False) as source_table:
        rows, lengths = source_table["bytes"].copy(), source_table["lengths"].copy()

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1234)
    model_spec = load_runtime(TEAM / "configs/arms/dryrun2.yaml")["model"]
    model_spec.update(n_embd=768, n_layer=8, n_head=12, n_kv_head=4,
                      block_size=512, mtp=False, attn_pattern=["G"] * 8)
    model_spec["moe"].update(num_experts=1, top_k=1, num_shared=0, ffn_hidden=1536)
    target_spec = copy.deepcopy(model_spec)
    target_spec["moe"].update(num_experts=8, top_k=8, ffn_hidden=192)
    source = LanguageModel(model_spec, rows, lengths).eval()
    target = LanguageModel(target_spec, rows, lengths).eval()
    if (source.parameter_count(), target.parameter_count()) != (52628257, 52671265):
        raise ValueError("Actual parameter counts differ from the frozen plan")
    before_source = state_sha256(source.state_dict())
    rng_before = torch.get_rng_state().clone()
    converted, receipt = build_copy_reference(source, target)
    load_copy_reference(source, target, converted, receipt)
    if not torch.equal(rng_before, torch.get_rng_state()):
        raise ValueError("Conversion consumed training RNG")

    ids = torch.randint(0, 131072, (2, 8))
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[0, -3:] = False
    with torch.no_grad():
        expected, actual = source(ids, valid), target(ids, valid)
    torch.testing.assert_close(actual[valid], expected[valid], atol=1e-4, rtol=1e-4)

    # Check the unchanged lab's one-expert implementation against plain SwiGLU
    # at the real prototype width, then the partitioned reference's input gradient.
    x = torch.randn(2, 8, 768, requires_grad=True)
    plain_input = x.detach().clone().requires_grad_()
    copy_input = x.detach().clone().requires_grad_()
    source_moe, target_moe = source.blocks[0].moe, target.blocks[0].moe
    plain = source_moe.experts[0](plain_input) * valid[..., None]
    dense, partitioned = source_moe(x, valid), target_moe(copy_input, valid)
    torch.testing.assert_close(dense, plain, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(partitioned, dense, atol=1e-5, rtol=1e-4)
    weights = torch.randn_like(dense)
    # autograd.grad exercises derivatives without any optimizer update.
    dense_grad = torch.autograd.grad((dense * weights).sum(), x)[0]
    plain_grad = torch.autograd.grad((plain * weights).sum(), plain_input)[0]
    copy_grad = torch.autograd.grad((partitioned * weights).sum(), copy_input)[0]
    torch.testing.assert_close(dense_grad, plain_grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(copy_grad, dense_grad, atol=1e-5, rtol=1e-4)
    if before_source != state_sha256(source.state_dict()):
        raise ValueError("Source state changed")

    repo = TEAM.parents[1]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    code_files = [Path(__file__), TEAM / "harness/check_growth_artifacts.py",
                  TEAM / "tests/test_week2_growth_reference.py", TEAM / "harness/week2/growth_reference.py",
                  TEAM / "harness/week2/model.py", TEAM / "harness/week2/kas_v2.py",
                  TEAM / "harness/week2/config.py"]
    report = {
        "status": "PASS",
        "scope": "Untrained CPU mechanics; all 8 experts active, no sparse-quality claim",
        "source_is_trained": False,
        "training_tokens": 0,
        "optimizer_updates": 0,
        "checkpoint_resume_tested": False,
        "seed": 1234,
        "device": "cpu", "dtype": "float32", "threads": 2,
        "torch_version": torch.__version__, "python_version": platform.python_version(),
        "platform": platform.platform(), "deterministic_algorithms": True,
        "base_revision": revision,
        "code_sha256": {str(p.relative_to(repo)).replace("\\", "/"): sha256(p) for p in code_files},
        "command_argv": sys.argv,
        "input_validation_sha256": sha256(args.input_validation),
        "artifacts": identity,
        "source_parameters": source.parameter_count(),
        "target_parameters": target.parameter_count(),
        "source_state_sha256": before_source,
        "target_state_sha256": state_sha256(target.state_dict()),
        "conversion_rng_preserved": True,
        "source_state_preserved": True,
        "converted_keys": len(receipt["entries"]),
        "max_absolute_errors": {
            "valid_token_logits": max_abs(actual[valid], expected[valid]),
            "dense_vs_plain_ffn": max_abs(dense, plain),
            "partitioned_vs_dense_ffn": max_abs(partitioned, dense),
            "dense_vs_plain_input_gradient": max_abs(dense_grad, plain_grad),
            "partitioned_vs_dense_input_gradient": max_abs(copy_grad, dense_grad),
        },
        "tolerances": {"valid_logits": {"atol": 1e-4, "rtol": 1e-4},
                       "ffn_and_gradients": {"atol": 1e-5, "rtol": 1e-4}},
        "reference_checks": ["One-expert MoE vs explicit lab SwiGLU, masked padding",
                             "Partitioned all-eight uniform router vs functional dense model",
                             "Strict key/dtype/shape and semantic mapped-value receipt"],
        "differences": ["Target router reset to uniform zeros",
                        "FFN neurons partitioned; target down matrices multiplied by 8",
                        "Floating-point reduction graphs differ; tolerance comparison, not bitwise equivalence",
                        "Target reference top-k=8; proposed sparse training would use top-k=2"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "growth-copy-reference-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (args.out / "growth-reference-evidence.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "scope", "source_parameters",
                         "target_parameters", "converted_keys", "max_absolute_errors", "elapsed_seconds")}, indent=2))


if __name__ == "__main__":
    main()
