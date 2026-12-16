"""Independent offline verifier for Study 42 saved RLVR artifacts and invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ARMS = (
    "Base_36B",
    "Muon_RLVR_Unfilt_FS_36B",
    "Muon_RLVR_Unfilt_FS_QRestore_36B",
    "Muon_RLVR_Unfilt_FS_HiddenCFA_lam2_36B",
)
EXPECTED_COHORT_SHA = "f49ba4f21d15f41a6b43c6239d3e2c01ec9a2874e4e1230cda80f3fd40a12123"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> dict:
    sums_path = OUT / "SHA256SUMS.txt"
    assert sums_path.is_file(), f"Missing {sums_path}"
    lines = [l.strip() for l in sums_path.read_text().splitlines() if l.strip()]
    assert len(lines) == 6, f"Expected 6 SHA256 lines, got {len(lines)}"
    for line in lines:
        digest, fname = line.split()
        target = OUT / fname
        assert target.is_file(), f"Missing {target}"
        assert sha256_file(target) == digest, f"SHA mismatch for {fname}"

    run = json.loads((OUT / "run.json").read_text())
    assert run["status"] == "DONE"
    assert run["arms_completed"] == list(ARMS)

    paired = json.loads((OUT / "paired.json").read_text())
    arms = {name: json.loads((OUT / f"{name}.json").read_text()) for name in ARMS}
    base_routed = arms["Base_36B"]["displacement"]["frozen_routed_digest"]["before"]
    base_shared = arms["Base_36B"]["displacement"]["frozen_shared_digest"]["before"]

    for name, d in arms.items():
        assert d["code"]["ordered_cohort_sha256"] == EXPECTED_COHORT_SHA
        assert d["code"]["problems"] == 64 and d["code"]["samples"] == 256
        assert d["niah"]["n_tasks"] == 32 and d["niah"]["exact_strict"] == 1.0
        assert d["displacement"]["frozen_routed_digest"]["pass"] is True
        assert d["displacement"]["frozen_routed_digest"]["after"] == base_routed
        assert d["displacement"]["frozen_shared_digest"]["pass"] is True
        assert d["displacement"]["frozen_shared_digest"]["after"] == base_shared
        for st in d.get("step_logs", []):
            for ep in st.get("epochs", []):
                assert ep["teacher_route_flip_rate"] == 0.0

    qr = arms["Muon_RLVR_Unfilt_FS_QRestore_36B"]
    assert qr["q_restore_info"]["restored_q_matrices"] == 10
    cfa = arms["Muon_RLVR_Unfilt_FS_HiddenCFA_lam2_36B"]
    assert cfa["optimizer_updates"] == 6
    assert cfa["peak_vram_gib"] == arms["Muon_RLVR_Unfilt_FS_36B"]["peak_vram_gib"]

    base_code = arms["Base_36B"]["code"]["pass1"]
    for name in ARMS[1:]:
        assert abs((arms[name]["code"]["pass1"] - base_code) - paired["code_vs_base"][name]["diff"]) < 1e-9

    return {
        "verified_files": len(lines),
        "arms": len(ARMS),
        "niah_all_arms": 1.0,
        "base_pass1": round(base_code, 4),
        "rlvr_pass1": round(arms["Muon_RLVR_Unfilt_FS_36B"]["code"]["pass1"], 4),
        "qrestore_pass1": round(qr["code"]["pass1"], 4),
        "hiddencfa_lam2_pass1": round(cfa["code"]["pass1"], 4),
        "hiddencfa_hard_forgot": paired["forgetting_vs_base"]["Muon_RLVR_Unfilt_FS_HiddenCFA_lam2_36B"]["hard_forgot_ge2"],
        "rlvr_echo_z": arms["Muon_RLVR_Unfilt_FS_36B"]["echo"]["vocab_well_z"],
        "hiddencfa_echo_z": cfa["echo"]["vocab_well_z"],
    }


if __name__ == "__main__":
    print("STUDY_42_VERIFY_PASS", json.dumps(verify()))
