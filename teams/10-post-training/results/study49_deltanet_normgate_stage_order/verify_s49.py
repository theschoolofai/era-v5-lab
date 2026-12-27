"""Independent offline verifier for Study 49 (SHA-256, hardware hygiene, freeze digests, and geometry/order invariants)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
HW_FORBIDDEN = re.compile(r"(NVIDIA|H100|H200|A100|HBM3|80GB|141GB)", re.I)

EXPECTED_ARMS = [
    "Base_36B",
    "S2_PlainSimPO_to_S3_PlainRLVR",
    "S2_PlainSimPO_to_S3_FixedHCFA2",
    "S2_PlainSimPO_to_S3_NormGatedHCFA_rho0p5",
    "S3_RLVR_HCFA2_to_S2_PlainSimPO",
    "S3_RLVR_HCFA2_to_S2_PlainSimPO_QRestore",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> dict:
    manifest = OUT / "SHA256SUMS.txt"
    rows = [line.strip().split(None, 1) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 8, f"Expected 8 manifest entries, got {len(rows)}"
    for expected_sha, fname in rows:
        p = OUT / fname.strip()
        assert p.is_file(), f"Missing file {p}"
        assert sha256_file(p) == expected_sha, f"SHA-256 mismatch on {fname}"
        txt = p.read_text(encoding="utf-8")
        assert not HW_FORBIDDEN.search(txt), f"Forbidden GPU brand/VRAM token in {fname}"

    run = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "DONE"
    assert run["hardware"] == "one cloud GPU"
    assert run["arms_completed"] == EXPECTED_ARMS

    tbl = {}
    for name in EXPECTED_ARMS:
        arm = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        assert arm["hardware"] == "one cloud GPU"
        disp = arm["displacement_from_base"]
        assert disp["frozen_routed_digest"]["pass"] is True
        assert disp["frozen_shared_digest"]["pass"] is True
        tbl[name] = {
            "pref_pct": round(arm["pref"]["pref_acc_mean"] * 100.0, 2),
            "code_p1_pct": round(arm["code"]["pass1"] * 100.0, 2),
            "code_p4_pct": round(arm["code"]["pass4"] * 100.0, 2),
            "pass_cnt": arm["code"]["outcomes"].get("pass", 0),
        }

    ng = json.loads((OUT / "S2_PlainSimPO_to_S3_NormGatedHCFA_rho0p5.json").read_text(encoding="utf-8"))
    gg = ng["s3_grad_geometry_summary"]
    assert gg["norm_gated_updates"] == 5 and gg["n_updates"] == 6
    assert gg["max_eff_cfa_to_rl_grad_ratio"] <= 0.501
    assert gg["max_raw_cfa_to_rl_grad_ratio"] > 6.0

    qr = json.loads((OUT / "S3_RLVR_HCFA2_to_S2_PlainSimPO_QRestore.json").read_text(encoding="utf-8"))
    assert qr["q_restore_info"]["restored_matrices"] == 10
    return {"manifest_ok": len(rows), "arms": tbl}


if __name__ == "__main__":
    res = verify()
    print("STUDY_49_VERIFY_PASS", json.dumps(res))
