"""Independent offline verifier for Study 39 saved artifacts and invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TRAINED_ARMS = (
    "Muon_HiddenCFA_Rand_lam4_s1234",
    "Muon_HiddenCFA_Rand_lam10_s1234",
    "Muon_Compass_Naive_4e3_s1234",
    "Muon_Compass_Warmup61_4p25e3_s1234",
    "Muon_Plain_4p25e3_ctrl_s1234",
    "Muon_s39_winner_s4242",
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
    assert len(lines) == 8, f"Expected 8 SHA256 lines, got {len(lines)}"
    for line in lines:
        digest, fname = line.split()
        target = OUT / fname
        assert target.is_file(), f"Missing {target}"
        got = sha256_file(target)
        assert got == digest, f"SHA mismatch for {fname}: {got} != {digest}"

    summ = json.loads((OUT / "summary.json").read_text())
    assert summ["status"] == "DONE"
    assert summ["selected_source_arm"] == "Muon_HiddenCFA_Rand_lam10_s1234"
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
        if "Compass_Naive" in name:
            assert cp["compass_applied_steps"] == 243
        elif "Compass_Warmup61" in name:
            assert cp["compass_applied_steps"] == 183
        else:
            assert cp.get("compass_applied_steps", 0) == 0

    lam10_s1 = summ["arms"]["Muon_HiddenCFA_Rand_lam10_s1234"]["checkpoints"][-1]
    lam10_s2 = summ["arms"]["Muon_s39_winner_s4242"]["checkpoints"][-1]
    w61 = summ["arms"]["Muon_Compass_Warmup61_4p25e3_s1234"]["checkpoints"][-1]
    plain = summ["arms"]["Muon_Plain_4p25e3_ctrl_s1234"]["checkpoints"][-1]

    return {
        "verified_files": len(lines),
        "arms_complete": len(TRAINED_ARMS) + 1,
        "lam10_s1234_max_slice": round(lam10_s1["max_slice"], 4),
        "lam10_s4242_max_slice": round(lam10_s2["max_slice"], 4),
        "lam10_s1234_cl45": lam10_s1["clusters_any_closed"],
        "lam10_s4242_cl45": lam10_s2["clusters_any_closed"],
        "compass_w61_rep45": round(w61["cluster_rep_rate"], 4),
        "plain_4p25_rep45": round(plain["cluster_rep_rate"], 4),
    }


if __name__ == "__main__":
    print("STUDY_39_VERIFY_PASS", json.dumps(verify()))
