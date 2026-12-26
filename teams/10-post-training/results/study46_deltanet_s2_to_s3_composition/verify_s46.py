"""Independent offline verifier for Study 46 (SHA-256, generic hardware, freeze gates, and composition findings)."""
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
    "S2_PlainSimPO",
    "S2_PlainSimPO_to_S3_PlainRLVR",
    "S2_HCFA4_to_S3_HCFA2_AnchorBase",
    "S2_HCFA4_to_S3_HCFA2_AnchorStage2",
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
    assert len(rows) == 7, f"Expected 7 manifest entries, got {len(rows)}"
    for expected_sha, fname in rows:
        p = OUT / fname.strip()
        assert p.is_file(), f"Missing file {p}"
        assert sha256_file(p) == expected_sha, f"SHA-256 mismatch on {fname}"
        if p.suffix == ".json":
            assert not HW_FORBIDDEN.search(p.read_text(encoding="utf-8")), f"Forbidden hardware string in {fname}"

    run = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "DONE"
    assert run["hardware"] == "one cloud GPU"
    assert run["arms_completed"] == EXPECTED_ARMS

    tbl = {}
    for name in EXPECTED_ARMS:
        d = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        assert d["hardware"] == "one cloud GPU"
        assert d["displacement_from_base"]["frozen_routed_digest"]["pass"] is True
        assert d["displacement_from_base"]["frozen_shared_digest"]["pass"] is True
        gg = d.get("s3_grad_geometry_summary") or {}
        tbl[name] = {
            "pref": round(d["pref"]["pref_acc_mean"] * 100, 2),
            "code_p1": round(d["code"]["pass1"] * 100, 2),
            "code_p4": round(d["code"]["pass4"] * 100, 2),
            "echo_cm": round(d["echo"]["common_mode_norm"], 4),
            "cfa_rl_ratio": round(gg.get("mean_cfa_to_rl_grad_ratio", 0.0), 3),
        }

    paired = json.loads((OUT / "paired.json").read_text(encoding="utf-8"))
    assert paired["forgetting_vs_base"]["S2_PlainSimPO_to_S3_PlainRLVR"]["hard_forgot_ge2"] == 0
    assert tbl["S2_PlainSimPO_to_S3_PlainRLVR"]["code_p1"] > tbl["S2_HCFA4_to_S3_HCFA2_AnchorBase"]["code_p1"]
    assert tbl["S2_PlainSimPO_to_S3_PlainRLVR"]["code_p1"] > tbl["S2_HCFA4_to_S3_HCFA2_AnchorStage2"]["code_p1"]
    assert tbl["S2_HCFA4_to_S3_HCFA2_AnchorBase"]["cfa_rl_ratio"] > 6.0
    assert tbl["S2_HCFA4_to_S3_HCFA2_AnchorStage2"]["cfa_rl_ratio"] > 3.0
    return {"manifest_ok": len(rows), "arms": tbl}


if __name__ == "__main__":
    res = verify()
    print("STUDY_46_VERIFY_PASS", json.dumps(res))
