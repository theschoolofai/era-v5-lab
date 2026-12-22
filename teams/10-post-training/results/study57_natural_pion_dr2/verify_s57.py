"""Independent verifier for Study 57 artifacts, SHA256SUMS, fork ratios, and promotion gate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model_s57 import EXPECTED_CKPT_SHA256, EXPECTED_TOK_SHA256, sha256_file
from study_s57 import FORK_STEPS, SEEDS, run_paired_bootstrap


def verify_study57(out_dir: Path) -> dict[str, Any]:
    sums_path = out_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing {sums_path}")
    lines = [l.strip() for l in sums_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    verified_files = 0
    for line in lines:
        digest, rel = line.split("  ", 1)
        target = out_dir / rel
        if not target.is_file() or sha256_file(target) != digest:
            raise ValueError(f"SHA256 mismatch on {rel}")
        verified_files += 1

    run_meta = json.loads((out_dir / "run.json").read_text())
    if run_meta.get("status") != "DONE":
        raise ValueError(f"Run status is {run_meta.get('status')}, expected DONE")
    prov = run_meta["provenance"]
    if prov["checkpoint_sha256"] != EXPECTED_CKPT_SHA256 or prov["tokenizer_sha256"] != EXPECTED_TOK_SHA256:
        raise ValueError("Provenance hash mismatch")

    arm_reports = {}
    for s in SEEDS:
        for a in ("K", "S", "P"):
            key = f"{s}_{a}"
            rep = json.loads((out_dir / "arms" / f"{key}.json").read_text())
            if rep["status"] != "COMPLETE" or rep["signature"] != run_meta["signature"]:
                raise ValueError(f"Invalid arm report {key}")
            if not rep["frozen_sha256_pass"]:
                raise ValueError(f"Frozen hash failed on {key}")
            arm_reports[key] = rep

    # Independently recompute 20,000 paired bootstrap (PCG64(5799))
    boot = run_paired_bootstrap(arm_reports)
    saved_boot = run_meta["bootstrap"]
    for contrast in ("P_minus_K", "P_minus_S"):
        for field in ("mean_pp", "ci95_lo_pp", "ci95_hi_pp"):
            if abs(boot[contrast][field] - saved_boot[contrast][field]) > 1e-10:
                raise ValueError(f"Bootstrap mismatch on {contrast}.{field}")

    # Check fork invariants & promotion gates
    all_forks_ratio_ok = True
    fork_means_by_seed = {}
    for s in SEEDS:
        forks = arm_reports[f"{s}_K"]["forks"]
        if [f["step"] for f in forks] != list(FORK_STEPS):
            raise ValueError(f"Missing fork steps on seed {s}")
        for f in forks:
            if not (0.95 <= f["realized_F_ratio_P_over_S"] <= 1.05):
                all_forks_ratio_ok = False
        fork_means_by_seed[str(s)] = float(np.mean([f["delta_J_P_minus_S_pp"] for f in forks]))

    ret_ok = all(
        arm_reports[f"{s}_P"]["retention_bpb"] <= arm_reports[f"{s}_K"]["retention_bpb"] + 0.02
        for s in SEEDS
    )
    all_seeds_PK_pos = all(boot["per_seed"][str(s)]["P_minus_K_pp"] > 0.0 for s in SEEDS)
    all_seeds_PS_pos = all(boot["per_seed"][str(s)]["P_minus_S_pp"] > 0.0 for s in SEEDS)
    all_seeds_fork_pos = all(v > 0.0 for v in fork_means_by_seed.values())

    gates = {
        "PK_mean_ge_1pp": boot["P_minus_K"]["mean_pp"] >= 1.0,
        "PS_mean_ge_1pp": boot["P_minus_S"]["mean_pp"] >= 1.0,
        "PK_ci_lo_gt_0": boot["P_minus_K"]["ci95_lo_pp"] > 0.0,
        "PS_ci_lo_gt_0": boot["P_minus_S"]["ci95_lo_pp"] > 0.0,
        "all_seeds_PK_pos": all_seeds_PK_pos,
        "all_seeds_PS_pos": all_seeds_PS_pos,
        "all_seeds_fork_pos": all_seeds_fork_pos,
        "all_forks_realized_ratio_in_095_105": all_forks_ratio_ok,
        "retention_P_le_K_plus_002": ret_ok,
    }
    promote = all(gates.values())
    return {
        "status": "STUDY57_VERIFY_PASS",
        "verified_files": verified_files,
        "arms": len(arm_reports),
        "promote_to_longer_native_replication": promote,
        "gates": gates,
        "fork_means_by_seed_pp": fork_means_by_seed,
        "bootstrap": boot,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    res = verify_study57(args.out_dir)
    print(
        f"{res['status']} files={res['verified_files']} arms={res['arms']}/9 "
        f"promote={res['promote_to_longer_native_replication']}",
        flush=True,
    )
    print(json.dumps(res["gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
