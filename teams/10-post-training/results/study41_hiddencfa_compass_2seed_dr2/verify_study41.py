"""Independent offline verifier for Study 41 saved two-seed artifacts and invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TRAINED_ARMS = (
    "Muon_HiddenCFA_lam10_CompassW61_s1234",
    "Muon_HiddenCFA_lam10_CompassW61_s4242",
    "Muon_HiddenCFA_lam6_CompassW61_s1234",
    "Muon_HiddenCFA_lam6_CompassW61_s4242",
)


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

    summ = json.loads((OUT / "summary.json").read_text())
    assert summ["status"] == "DONE"
    assert summ["training_mbpp_rows"] == 0

    for name in TRAINED_ARMS:
        arm = json.loads((OUT / f"{name}.json").read_text())
        assert arm["status"] == "COMPLETE", f"{name} status={arm['status']}"
        assert arm["frozen_sha256"]["pass"] is True
        assert arm["router_checksum"]["pass"] is True
        assert arm["router_bias_checksum"]["pass"] is True
        cp = arm["checkpoints"][-1]
        assert cp["step"] == 243
        assert cp["distinct_prompt_clusters"] == 45
        assert cp["compass_applied_steps"] == 183
        assert cp["slices_over_0.05"] == 1
        assert cp["max_slice"] < 0.0690

    l10_1 = summ["arms"]["Muon_HiddenCFA_lam10_CompassW61_s1234"]["checkpoints"][-1]
    l10_2 = summ["arms"]["Muon_HiddenCFA_lam10_CompassW61_s4242"]["checkpoints"][-1]
    l6_1 = summ["arms"]["Muon_HiddenCFA_lam6_CompassW61_s1234"]["checkpoints"][-1]
    l6_2 = summ["arms"]["Muon_HiddenCFA_lam6_CompassW61_s4242"]["checkpoints"][-1]

    return {
        "verified_files": len(lines),
        "arms_complete": len(TRAINED_ARMS) + 1,
        "lam10_max_slice_2seed": [round(l10_1["max_slice"], 4), round(l10_2["max_slice"], 4)],
        "lam10_cl45_2seed": [l10_1["clusters_any_closed"], l10_2["clusters_any_closed"]],
        "lam6_max_slice_2seed": [round(l6_1["max_slice"], 4), round(l6_2["max_slice"], 4)],
        "lam6_cl45_2seed": [l6_1["clusters_any_closed"], l6_2["clusters_any_closed"]],
    }


if __name__ == "__main__":
    print("STUDY_41_VERIFY_PASS", json.dumps(verify()))
