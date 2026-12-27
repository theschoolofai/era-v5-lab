"""Independent offline verifier for Study 40 saved artifacts and invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ARMS = (
    "Base_36B",
    "Muon_SimPO_WithShared_36B",
    "Muon_SimPO_WithShared_QRestore_36B",
    "Muon_SimPO_WithShared_HiddenCFA_lam4_36B",
    "Muon_SimPO_WithShared_HiddenCFA_lam10_36B",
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
    assert len(lines) == 7, f"Expected 7 SHA256 lines, got {len(lines)}"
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

    for name, d in arms.items():
        assert d["code"]["ordered_cohort_sha256"] == EXPECTED_COHORT_SHA
        assert d["code"]["problems"] == 64 and d["code"]["samples"] == 256
        assert d["pref"]["n_pairs"] == 128
        assert d["niah"]["n_tasks"] == 32 and d["niah"]["exact_strict"] == 1.0
        assert d["displacement"]["frozen_routed_digest"]["pass"] is True
        assert d["displacement"]["frozen_routed_digest"]["after"] == base_routed

    qr = arms["Muon_SimPO_WithShared_QRestore_36B"]
    assert qr["q_restore_info"]["restored_q_matrices"] == 10
    assert qr["q_restore_info"]["restored_q_delta_frobenius"] > 0.2

    base_pref = arms["Base_36B"]["pref"]["pref_acc_mean"]
    base_code = arms["Base_36B"]["code"]["pass1"]
    for name in ARMS[1:]:
        assert abs((arms[name]["pref"]["pref_acc_mean"] - base_pref) - paired["pref_vs_base"][name]["diff"]) < 1e-9
        assert abs((arms[name]["code"]["pass1"] - base_code) - paired["code_vs_base"][name]["diff"]) < 1e-9

    return {
        "verified_files": len(lines),
        "arms": len(ARMS),
        "niah_all_arms": 1.0,
        "simpo_echo_z": arms["Muon_SimPO_WithShared_36B"]["echo"]["vocab_well_z"],
        "lam4_echo_z": arms["Muon_SimPO_WithShared_HiddenCFA_lam4_36B"]["echo"]["vocab_well_z"],
        "lam4_pref": round(arms["Muon_SimPO_WithShared_HiddenCFA_lam4_36B"]["pref"]["pref_acc_mean"], 4),
        "qrestore_code_pass1": round(qr["code"]["pass1"], 4),
        "lam4_code_pass1": round(arms["Muon_SimPO_WithShared_HiddenCFA_lam4_36B"]["code"]["pass1"], 4),
        "lam10_code_pass1": round(arms["Muon_SimPO_WithShared_HiddenCFA_lam10_36B"]["code"]["pass1"], 4),
    }


if __name__ == "__main__":
    print("STUDY_40_VERIFY_PASS", json.dumps(verify()))
