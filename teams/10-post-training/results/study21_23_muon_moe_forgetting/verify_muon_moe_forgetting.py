"""Verify all 21 Muon-only MoE forgetting study JSONs (Studies 21-23), SHA-256 digests, and invariants.

    python teams/10-post-training/results/study21_23_muon_moe_forgetting/verify_muon_moe_forgetting.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

EXPECTED_FILES = 21
EXPECTED_BASE_ARCHIVE_SHA = "514f931f233ed08c5cf80cc69bdffa0c51d0685a0a343c90ca571df6c965f2f8"
EXPECTED_ROUTER_SHA = "5c4704b2d2f31dc76e1a04b098fc056d14a9743924630489e1409357d027e17d"
EXPECTED_BIAS_SHA = "1eca1976c199bbae37dc0fc62470114412317e87790cfe310a6af4e497c8d1b5"
CHECKPOINTS = (61, 122, 183, 243)

STUDY_SPECS = {
    "study21": {
        "arms": (
            ("Muon_ns1_lr6e3_s1234", 408, 1234, 0.006, 0.0, 1),
            ("Muon_ns1_lr9e3_s1234", 408, 1234, 0.009, 0.0, 1),
            ("Muon_ns1_lr9e3_wd01_s1234", 408, 1234, 0.009, 0.1, 1),
            ("Muon_ns2_lr4e3_s1234", 408, 1234, 0.004, 0.0, 2),
            ("Muon_s21_winner_s4242", 408, 4242, 0.006, 0.0, 1),
        ),
        "selected": "Muon_ns1_lr6e3_s1234",
    },
    "study22": {
        "arms": (
            ("Muon_routed_only_4e3_wd01_s1234", 384, 1234, 0.004, 0.1, 5),
            ("Muon_shared_only_3e3_s1234", 24, 1234, 0.003, 0.0, 5),
            ("Muon_shared_only_6e3_s1234", 24, 1234, 0.006, 0.0, 5),
            ("Muon_EnergyCal_3e3_s1234", 408, 1234, 0.003, 0.0, 5),
            ("Muon_s22_winner_s4242", 408, 4242, 0.003, 0.0, 5),
        ),
        "selected": "Muon_EnergyCal_3e3_s1234",
    },
    "study23": {
        "arms": (
            ("Muon_routed_only_5e3_wd01_s1234", 384, 1234, 0.005, 0.1, 5),
            ("Muon_routed_only_6e3_wd01_s1234", 384, 1234, 0.006, 0.1, 5),
            ("Muon_diff_r4e3_sh4e4_wd01_s1234", 408, 1234, 0.004, 0.1, 5),
            ("Muon_routed_only_4e3_wd01_s4242", 384, 4242, 0.004, 0.1, 5),
            ("Muon_s23_winner_s4242", 408, 4242, 0.004, 0.1, 5),
        ),
        "selected": "Muon_diff_r4e3_sh4e4_wd01_s1234",
    },
}


def verify_checksums(root: Path) -> int:
    lines = [line.strip() for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != EXPECTED_FILES:
        raise AssertionError(f"expected {EXPECTED_FILES} checksummed JSONs, got {len(lines)}")
    for line in lines:
        expected, rel = line.split(None, 1)
        actual = hashlib.sha256((root / rel.strip()).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {rel}: {actual} != {expected}")
    return len(lines)


def verify_all(root: Path) -> dict:
    t0 = time.perf_counter()
    checked = verify_checksums(root)
    base_digests: set[str] = set()
    loaded: dict[str, dict[str, dict]] = {}

    for study_name, spec in STUDY_SPECS.items():
        sdir = root / "out" / study_name
        summary = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
        if summary["status"] != "DONE":
            raise AssertionError(f"{study_name}: unexpected status {summary['status']}")
        if int(summary["training_mbpp_rows"]) != 0:
            raise AssertionError(f"{study_name}: non-zero MBPP rows {summary['training_mbpp_rows']}")
        if summary["selected_source_arm"] != spec["selected"]:
            raise AssertionError(f"{study_name}: selector mismatch {summary['selected_source_arm']} != {spec['selected']}")

        base = json.loads((sdir / "Base.json").read_text(encoding="utf-8"))
        if base != summary["arms"]["Base"]:
            raise AssertionError(f"{study_name}: Base.json differs from summary.json")
        base_ck = base["checkpoints"][0]
        if abs(float(base_ck["eval_nll"]) - 5.7320803178) > 1e-6 or int(base_ck["closed"]) != 0:
            raise AssertionError(f"{study_name}: Base parity mismatch {base_ck}")
        base_digests.add(hashlib.sha256((sdir / "Base.json").read_bytes()).hexdigest())

        loaded[study_name] = {}
        for arm_name, n_mats, seed, lr, wd, ns_steps in spec["arms"]:
            arm = json.loads((sdir / f"{arm_name}.json").read_text(encoding="utf-8"))
            if arm != summary["arms"][arm_name]:
                raise AssertionError(f"{study_name}/{arm_name}: arm JSON differs from summary.json")
            if arm["status"] != "COMPLETE" or int(arm["optimizer_steps"]) != 243:
                raise AssertionError(f"{study_name}/{arm_name}: incomplete arm")
            if tuple(int(ck["step"]) for ck in arm["checkpoints"]) != CHECKPOINTS:
                raise AssertionError(f"{study_name}/{arm_name}: checkpoint steps mismatch")
            plan = arm["plan"]
            if plan["optimizer"] != "hybrid_muon":
                raise AssertionError(f"{study_name}/{arm_name}: non-Muon optimizer {plan}")
            if (int(plan["seed"]) != seed or abs(float(plan["muon_lr"]) - lr) > 1e-12
                    or abs(float(plan["muon_wd"]) - wd) > 1e-12 or int(plan["ns_steps"]) != ns_steps):
                raise AssertionError(f"{study_name}/{arm_name}: plan mismatch {plan}")
            for gate in ("frozen_sha256", "router_checksum", "router_bias_checksum"):
                if arm[gate]["pass"] is not True:
                    raise AssertionError(f"{study_name}/{arm_name}: gate {gate} failed")
            if arm["router_checksum"]["after"] != EXPECTED_ROUTER_SHA:
                raise AssertionError(f"{study_name}/{arm_name}: router digest mismatch")
            if arm["router_bias_checksum"]["after"] != EXPECTED_BIAS_SHA:
                raise AssertionError(f"{study_name}/{arm_name}: router bias digest mismatch")
            for side in ("before", "after"):
                route = arm["optimizer_routing"][side]
                if int(route["muon_matrices"]) != n_mats or route["skip_zero_grad"] is not True:
                    raise AssertionError(f"{study_name}/{arm_name}: routing mismatch in {side}: {route}")
            loaded[study_name][arm_name] = arm

    if len(base_digests) != 1:
        raise AssertionError("Base.json bytes diverged across Studies 21-23")

    # Cross-check headline two-seed metrics directly from verified JSONs
    r_s1 = loaded["study22"]["Muon_routed_only_4e3_wd01_s1234"]["checkpoints"][-1]
    r_s2 = loaded["study23"]["Muon_routed_only_4e3_wd01_s4242"]["checkpoints"][-1]
    d_s1 = loaded["study23"]["Muon_diff_r4e3_sh4e4_wd01_s1234"]["checkpoints"][-1]
    d_s2 = loaded["study23"]["Muon_s23_winner_s4242"]["checkpoints"][-1]
    s_only = loaded["study22"]["Muon_shared_only_6e3_s1234"]["checkpoints"][-1]

    assert r_s1["eval_nll"] < 5.22 and r_s2["eval_nll"] < 5.24
    assert d_s1["eval_nll"] < r_s1["eval_nll"] and d_s2["eval_nll"] < r_s2["eval_nll"]
    assert r_s1["max_slice"] < 0.12 and r_s2["max_slice"] < 0.12
    assert d_s1["max_slice"] < 0.12 and d_s2["max_slice"] < 0.12
    assert s_only["max_slice"] > 0.15

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "files_verified": checked,
        "arms_verified": 15,
        "routed_4e3_nll_2seeds": [round(r_s1["eval_nll"], 4), round(r_s2["eval_nll"], 4)],
        "routed_4e3_max_slice_2seeds": [round(r_s1["max_slice"], 4), round(r_s2["max_slice"], 4)],
        "diff_4e3_4e4_nll_2seeds": [round(d_s1["eval_nll"], 4), round(d_s2["eval_nll"], 4)],
        "diff_4e3_4e4_max_slice_2seeds": [round(d_s1["max_slice"], 4), round(d_s2["max_slice"], 4)],
        "elapsed_ms": round(elapsed_ms, 2),
    }


def main() -> int:
    root = Path(__file__).resolve().parent
    res = verify_all(root)
    print(
        f"MUON_MOE_FORGETTING_VERIFY_PASS files={res['files_verified']} arms={res['arms_verified']} "
        f"routed_4e3_nll={res['routed_4e3_nll_2seeds']} routed_4e3_max={res['routed_4e3_max_slice_2seeds']} "
        f"diff_nll={res['diff_4e3_4e4_nll_2seeds']} diff_max={res['diff_4e3_4e4_max_slice_2seeds']} "
        f"elapsed_ms={res['elapsed_ms']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
