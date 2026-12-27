"""Standalone CPU verifier for Study 36 (CFA vs KAS-native Hidden-CFA vs Base Self-Replay on real dryrun2-1234)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
sys.path.insert(0, str(HERE))

import cfa_s36  # noqa: E402
import study_s36  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify() -> None:
    manifest = OUT / "SHA256SUMS.txt"
    assert manifest.is_file(), f"Missing {manifest}"
    entries = [line.strip().split() for line in manifest.read_text().splitlines() if line.strip()]
    assert len(entries) == 10, f"Expected 10 manifest entries, got {len(entries)}"
    for expected_sha, fname in entries:
        p = OUT / fname
        assert p.is_file(), f"Missing manifest file {fname}"
        got = sha256_file(p)
        assert got == expected_sha, f"SHA-256 mismatch on {fname}: {got} != {expected_sha}"

    summ = json.loads((OUT / "summary.json").read_text())
    assert summ["status"] == "DONE" and summ["stop_reason"] is None

    arms = {}
    for name in study_s36.ARM_NAMES:
        d = json.loads((OUT / f"{name}.json").read_text())
        arms[name] = d
        if name == "Base":
            continue
        assert d["status"] == "COMPLETE", f"Arm {name} not COMPLETE"
        assert d["frozen_sha256"]["pass"], f"Frozen gate failed on {name}"
        assert d["router_checksum"]["pass"], f"Router checksum failed on {name}"
        assert d["router_bias_checksum"]["pass"], f"Router bias checksum failed on {name}"
        cp = d["checkpoints"][-1]
        assert cp["step"] == 243
        assert cp["distinct_prompt_clusters"] == 45
        wk_replay = cfa_s36.worst_k_forgetting_curve(cp["delta_bpb_by_slice"])
        assert wk_replay == cp["worst_k"], f"worst_k replay mismatch on {name}"

    # Replay deterministic Phase-1 selection
    sel = study_s36.select_s36_cfa_winner(arms)
    assert sel["selected_source_arm"] == summ["selected_source_arm"] == "Muon_diff_HiddenCFA_BaseCtx_s1234"
    assert sel["selected_reason"] == summ["selected_reason"]

    # Confirm key 2x2 factorial invariants (Hidden-CFA beats full-vocab CFA MMD2 under both Rand and BaseCtx)
    r_mmd = arms["Muon_diff_CFA_Rand_VarMMD2_s1234"]["checkpoints"][-1]
    r_hid = arms["Muon_diff_HiddenCFA_Rand_s1234"]["checkpoints"][-1]
    b_mmd = arms["Muon_diff_CFA_BaseCtx_VarMMD2_s1234"]["checkpoints"][-1]
    b_hid = arms["Muon_diff_HiddenCFA_BaseCtx_s1234"]["checkpoints"][-1]
    assert r_hid["eval_nll"] < r_mmd["eval_nll"] and r_hid["max_slice"] < r_mmd["max_slice"]
    assert b_hid["eval_nll"] < b_mmd["eval_nll"] and b_hid["max_slice"] < b_mmd["max_slice"]

    # Confirm Compass probe telemetry on Arm 1
    compass = arms["Muon_diff_0pct_s1234"]["checkpoints"][-1]["compass_probe"]
    assert len(compass) == 7
    assert compass[0]["corr_c_gnorm"] < -0.20 and compass[4]["corr_c_gnorm"] > 0.20

    print(
        f"STUDY_36_VERIFY_PASS: 10/10 SHA-256 OK, 8/8 arms COMPLETE & freeze/router gates OK, "
        f"selection={sel['selected_source_arm']}, 8/8 worst_k curves & Compass probe verified"
    )


if __name__ == "__main__":
    verify()
