"""Standalone CPU verifier for Study 37 (100% Muon-only MoE Preference Optimization)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE))

import pref_s37  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> None:
    manifest_path = OUT / "SHA256SUMS.txt"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    entries = [line.strip().split() for line in manifest_path.read_text().splitlines() if line.strip()]
    assert len(entries) == 11, f"Expected 11 manifest entries, got {len(entries)}"
    for expected_sha, fname in entries:
        p = OUT / fname
        assert p.is_file(), f"Missing manifest file {fname}"
        got = sha256_file(p)
        assert got == expected_sha, f"SHA-256 mismatch on {fname}: {got} != {expected_sha}"

    run = json.loads((OUT / "run.json").read_text())
    paired = json.loads((OUT / "paired.json").read_text())
    assert run["status"] == "DONE" and run["stop_reason"] is None
    assert len(run["arms_completed"]) == 9

    arms: dict[str, dict] = {}
    for name in pref_s37.ALL_ARM_NAMES:
        d = json.loads((OUT / f"{name}.json").read_text())
        arms[name] = d
        rt = d["routing"]
        disp = d["displacement"]
        assert rt["adamw_params"] == 0 and rt["adamw_matrices"] == 0, f"AdamW non-zero in {name}"
        assert rt["optimizer"] == "muon", f"Non-Muon optimizer in {name}"
        assert disp["frozen_routed_sha256"]["pass"], f"Routed freeze failed in {name}"
        assert disp["frozen_shared_sha256"]["pass"], f"Shared freeze failed in {name}"

    # Replay deterministic Phase-1 selection
    sel = pref_s37.select_s37_winner(arms)
    assert sel == run["selection"], f"Selection mismatch: {sel} != {run['selection']}"
    assert sel["selected_arm"] == "Muon_SimPO_1e4_WithShared_s7777"

    # Replay all Base contrasts and confirm exact paired bootstrap parity
    base_pref = arms["Base"]["pref"]["per_pair_wins_mean"]
    base_code = [float(x) / 4.0 for x in arms["Base"]["code"]["success_counts"]]
    assert len(base_pref) == 128 and len(base_code) == 64
    for name in pref_s37.ALL_ARM_NAMES[1:]:
        rp = pref_s37.paired_bootstrap_ci(arms[name]["pref"]["per_pair_wins_mean"], base_pref, seed=37001)
        rc = pref_s37.paired_bootstrap_ci([float(x) / 4.0 for x in arms[name]["code"]["success_counts"]], base_code, seed=37002)
        assert rp == paired["pref_vs_base"][name], f"Pref CI mismatch on {name}"
        assert rc == paired["code_vs_base"][name], f"Code CI mismatch on {name}"

    # Confirm headline Phase-2 strictly positive CIs and SimPO+NLL falsification
    s8_a = paired["code_vs_base"]["Muon_s37_winner_s8888"]
    s8_b = paired["code_vs_base"]["Muon_SimPO_1e4_WithShared_s8888"]
    p8_b = paired["pref_vs_base"]["Muon_SimPO_1e4_WithShared_s8888"]
    assert s8_a["ci_lo"] > 0.0 and s8_b["ci_lo"] > 0.0 and p8_b["ci_lo"] > 0.0
    assert arms["Muon_SimPO_1e4_FreezeShared_NLL_s7777"]["pref"]["pref_acc_dpo"] < 0.52
    assert arms["Muon_SimPO_1e4_FreezeShared_CFA_s7777"]["pref"]["pref_acc_dpo"] > 0.64

    print(
        f"STUDY_37_VERIFY_PASS: 11/11 SHA-256 OK, 9/9 Muon-only (adamw_params=0) & freeze gates OK, "
        f"selection={sel['selected_arm']}, 16/16 Base bootstrap contrasts replayed exactly"
    )


if __name__ == "__main__":
    verify()
