"""Independent Study 59 artifact verifier (Study 59 locked design).

Recomputes SHA-256 manifest, 16 fits & 25 evals completeness, step-1 identical gradients and
Z=S / N=R first writes, immutable frozen hashes & master exports, PCG64(5999) 20,000-draw
paired bootstrap, and conjunctive promotion verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tasks_s59 import SEEDS
from study_s59 import compute_study59_bootstrap


def verify_sha256sums(out_dir: Path) -> list[str]:
    sums_path = out_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise AssertionError("Missing SHA256SUMS.txt")
    verified: list[str] = []
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        expected, _, name = line.partition("  ")
        p = out_dir / name
        if not p.is_file():
            raise AssertionError(f"Missing hashed file: {name}")
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch on {name}: {actual} != {expected}")
        verified.append(name)
    return verified


def verify(out_dir: Path, *, partial: bool = False) -> dict[str, Any]:
    files = verify_sha256sums(out_dir)
    summary = json.loads((out_dir / "run_summary.json").read_text())

    if not partial:
        assert summary["status"] == "complete", f"Expected complete status, got {summary['status']}"
        assert summary["aborted_reason"] is None, f"Unexpected abort: {summary['aborted_reason']}"
        assert summary["n_fits"] == 16 and summary["n_evals"] == 25, "Expected 16 fits and 25 evals"

    eval_base = json.loads((out_dir / "eval_base.json").read_text())
    assert len(eval_base["test_nll_per_string"]) == 512 and len(eval_base["drift_kl_per_string"]) == 512
    assert all(math.isfinite(x) for x in eval_base["test_nll_per_string"])

    fits: dict[str, Any] = {}
    evals: dict[str, Any] = {"base": eval_base}

    for sd in SEEDS:
        for arm in ("Z", "N", "R", "S"):
            fk = f"{sd}_{arm}"
            fp = out_dir / f"fit_{fk}.json"
            if not fp.is_file():
                if partial:
                    continue
                raise AssertionError(f"Missing fit file: {fp}")
            fobj = json.loads(fp.read_text())
            assert fobj["completed_steps"] == 80, f"{fk} incomplete steps: {fobj['completed_steps']}"
            assert fobj["frozen_ok"] is True, f"Frozen drift in {fk}"
            assert fobj["master_immutable_ok"] is True, f"Master mutated on export in {fk}"
            assert fobj["has_master"] == (arm in ("R", "S")), f"Unexpected master flag in {fk}"
            assert fobj["peak_reserved_gib"] <= 20.0, f"Peak VRAM > 20 GiB in {fk}"
            assert all(math.isfinite(x) for x in fobj["loss_trace"]), f"Nonfinite loss in {fk}"
            fits[fk] = fobj

        for ep in ("Z", "N", "RR", "RS", "SR", "SS"):
            ek = f"{sd}_{ep}"
            ep_p = out_dir / f"eval_{ek}.json"
            if not ep_p.is_file():
                if partial:
                    continue
                raise AssertionError(f"Missing eval file: {ep_p}")
            eobj = json.loads(ep_p.read_text())
            assert len(eobj["test_nll_per_string"]) == 512 and len(eobj["drift_kl_per_string"]) == 512
            assert all(math.isfinite(x) for x in eobj["test_nll_per_string"])
            assert all(math.isfinite(x) for x in eobj["drift_kl_per_string"])
            evals[ek] = eobj

    if partial and len(fits) < 16:
        return {"status": "partial_verified", "files": len(files), "fits": len(fits), "evals": len(evals)}

    # Verify step-1 invariants on every seed
    for sd in SEEDS:
        g_set = {fits[f"{sd}_{a}"]["step1_grad_sha256"] for a in ("Z", "N", "R", "S")}
        assert len(g_set) == 1, f"Step-1 gradients differed across arms on seed {sd}"
        assert fits[f"{sd}_Z"]["step1_weights_sha256"] == fits[f"{sd}_S"]["step1_weights_sha256"], f"Step-1 Z != S on seed {sd}"
        assert fits[f"{sd}_N"]["step1_weights_sha256"] == fits[f"{sd}_R"]["step1_weights_sha256"], f"Step-1 N != R on seed {sd}"

    # Independently recompute PCG64(5999) bootstrap & verify exact match against saved summary
    boot = compute_study59_bootstrap(evals, fits)
    saved_boot = summary["bootstrap"]
    for cname, cobj in boot["contrasts"].items():
        for field in ("mean", "ci95_lo", "ci95_hi"):
            assert abs(cobj[field] - saved_boot["contrasts"][cname][field]) <= 1e-12, f"Bootstrap mismatch {cname}.{field}"
    assert boot["promote_RS"] == saved_boot["promote_RS"], "Promotion verdict mismatch"

    return {
        "status": "STUDY59_VERIFY_PASS",
        "files": len(files),
        "fits": len(fits),
        "evals": len(evals),
        "base_test_nll": round(eval_base["test_nll_mean"], 5),
        "arm_means": boot["arm_means"],
        "contrasts": boot["contrasts"],
        "median_R_over_Z_time_ratio": boot["median_R_over_Z_time_ratio"],
        "max_R_minus_Z_vram_gib": boot["max_R_minus_Z_vram_gib"],
        "gates": boot["gates"],
        "promote_RS": boot["promote_RS"],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    res = verify(args.out_dir, partial=args.partial)
    print(json.dumps(res, indent=2, sort_keys=True))
    if res["status"] == "STUDY59_VERIFY_PASS":
        print(
            f"STUDY59_VERIFY_PASS files={res['files']} fits={res['fits']}/16 evals={res['evals']}/25 "
            f"promote_RS={res['promote_RS']}"
        )


if __name__ == "__main__":
    main()
