"""Independent offline verifier for Study 38 saved artifacts and invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
ARMS = (
    "Base_36B",
    "Muon_SimPO_1e4_WithShared_36B",
    "Muon_SimPO_1e4_FreezeShared_36B",
    "Muon_SimPO_1e4_WithShared_HiddenCFA_36B",
    "Muon_DPO_1e4_FreezeShared_36B",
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
        assert target.is_file(), f"Missing file {target}"
        got = sha256_file(target)
        assert got == digest, f"SHA mismatch for {fname}: {got} != {digest}"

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
        assert d["pref"]["n_pairs"] == 128
        disp = d["displacement"]
        assert disp["frozen_routed_digest"]["pass"] is True
        assert disp["frozen_routed_digest"]["before"] == base_routed
        assert disp["frozen_routed_digest"]["after"] == base_routed
        assert disp["frozen_shared_digest"]["pass"] is True
        if "FreezeShared" in name or name == "Base_36B":
            assert disp["frozen_shared_digest"]["after"] == base_shared
        else:
            assert disp["frozen_shared_digest"]["after"] != base_shared
        arch = d["arch_displacement"]
        assert arch["linear_attn"]["matrices"] == 60
        assert arch["self_attn"]["matrices"] == 20
        assert arch["gate"]["matrices"] == 40

    # Verify paired preference and code differences match raw arm metrics
    base_pref = arms["Base_36B"]["pref"]["pref_acc_mean"]
    base_code = arms["Base_36B"]["code"]["pass1"]
    for name in ARMS[1:]:
        pdiff = arms[name]["pref"]["pref_acc_mean"] - base_pref
        cdiff = arms[name]["code"]["pass1"] - base_code
        assert abs(pdiff - paired["pref_vs_base"][name]["diff"]) < 1e-9
        assert abs(cdiff - paired["code_vs_base"][name]["diff"]) < 1e-9

    # Verify 3:1 linear_attn vs self_attn displacement squared-norm ratio
    ws_arch = arms["Muon_SimPO_1e4_WithShared_36B"]["arch_displacement"]
    ratio_sq = (ws_arch["linear_attn"]["delta_frobenius"] ** 2) / (ws_arch["self_attn"]["delta_frobenius"] ** 2)
    assert 2.8 <= ratio_sq <= 3.3, f"Unexpected 3:1 ratio: {ratio_sq}"

    return {
        "verified_files": len(lines),
        "arms": len(ARMS),
        "base_pref": round(base_pref, 4),
        "simpo_hiddencfa_pref": round(arms["Muon_SimPO_1e4_WithShared_HiddenCFA_36B"]["pref"]["pref_acc_mean"], 4),
        "base_code_pass1": round(base_code, 4),
        "simpo_withshared_code_pass1": round(arms["Muon_SimPO_1e4_WithShared_36B"]["code"]["pass1"], 4),
        "simpo_hiddencfa_code_pass1": round(arms["Muon_SimPO_1e4_WithShared_HiddenCFA_36B"]["code"]["pass1"], 4),
        "ratio_sq_linear_to_self_attn": round(ratio_sq, 3),
    }


if __name__ == "__main__":
    summary = verify()
    print("STUDY_38_VERIFY_PASS", json.dumps(summary))
