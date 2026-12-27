"""Independent offline verifier for Study 43 (SHA-256, freeze integrity, route flips, and paired stats)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

EXPECTED_ARMS = [
    "Base_36B_s8888",
    "Muon_RLVR_1e4_s8888",
    "Muon_RLVR_LowLR_5e5_s8888",
    "Muon_RLVR_HiddenCFA_lam2_s8888",
    "Muon_RLVR_HiddenCFA_lam1_s8888",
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

    run_meta = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    assert run_meta["status"] == "DONE"
    assert run_meta["arms_completed"] == EXPECTED_ARMS

    summary = {}
    for name in EXPECTED_ARMS:
        d = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
        assert d["displacement"]["frozen_routed_digest"]["pass"] is True
        assert d["displacement"]["frozen_shared_digest"]["pass"] is True
        for st in d.get("step_logs", []):
            if st.get("teacher_route_flip_rate") is not None:
                assert st["teacher_route_flip_rate"] == 0.0
        summary[name] = {
            "pass1": round(d["code"]["pass1"] * 100, 2),
            "passes": d["code"]["outcomes"].get("pass", 0),
            "updates": d["optimizer_updates"],
            "dW": round(d["displacement"]["delta_frobenius_total"], 4),
        }

    # Key assertions on seed-8888 outcomes
    assert summary["Muon_RLVR_HiddenCFA_lam2_s8888"]["passes"] == 130
    assert summary["Muon_RLVR_HiddenCFA_lam1_s8888"]["passes"] == 130
    assert summary["Muon_RLVR_1e4_s8888"]["passes"] == 126
    assert summary["Muon_RLVR_LowLR_5e5_s8888"]["passes"] == 124
    assert summary["Base_36B_s8888"]["passes"] == 125

    paired = json.loads((OUT / "paired.json").read_text(encoding="utf-8"))
    assert paired["forgetting_vs_base"]["Muon_RLVR_HiddenCFA_lam2_s8888"]["hard_forgot_ge2"] == 0
    return {"manifest_ok": len(rows), "arms": summary}


if __name__ == "__main__":
    res = verify()
    print("STUDY_43_VERIFY_PASS", json.dumps(res))
