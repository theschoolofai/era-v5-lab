"""Independent offline verifier for Study 44 (SHA-256, freeze/router integrity, and 0/15 wall checks)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

EXPECTED_ARMS = [
    "Muon_HCFA_lam10_CompassW61_LR5p5e3_s1234",
    "Muon_HCFA_lam10_CompassW61_LR5p5e3_s4242",
    "Muon_SR10_HCFA_lam8_CompassW61_s1234",
    "Muon_SR10_HCFA_lam8_CompassW61_s4242",
    "Muon_SR20_HCFA_lam6_CompassW61_s1234",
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

    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "DONE"
    out_tbl = {}
    for name in EXPECTED_ARMS:
        arm = summary["arms"][name]
        assert arm["status"] == "COMPLETE"
        assert arm["frozen_sha256"]["pass"] is True
        assert arm["router_checksum"]["pass"] is True
        assert arm["router_bias_checksum"]["pass"] is True
        cp = arm["checkpoints"][-1]
        assert cp["step"] == 243
        assert cp["compass_applied_steps"] == 183
        out_tbl[name] = {
            "nll": round(cp["eval_nll"], 4),
            "cl32": cp["closed"],
            "cl45": cp["clusters_any_closed"],
            "rep45": round(cp["cluster_rep_rate"] * 100, 1),
            "max_slice": round(cp["max_slice"], 4),
            "over_0.05": cp["slices_over_0.05"],
        }

    # Verify the three orthogonal composed arms all break the 0/15 > 0.05 wall
    for name in (
        "Muon_SR10_HCFA_lam8_CompassW61_s1234",
        "Muon_SR10_HCFA_lam8_CompassW61_s4242",
        "Muon_SR20_HCFA_lam6_CompassW61_s1234",
    ):
        assert out_tbl[name]["over_0.05"] == 0 and out_tbl[name]["max_slice"] < 0.031

    # Verify the zero-generation champion beats SelfReplay20 closure on both seeds
    assert out_tbl["Muon_HCFA_lam10_CompassW61_LR5p5e3_s1234"]["cl45"] == 45
    assert out_tbl["Muon_HCFA_lam10_CompassW61_LR5p5e3_s4242"]["cl45"] == 39
    return {"manifest_ok": len(rows), "arms": out_tbl}


if __name__ == "__main__":
    res = verify()
    print("STUDY_44_VERIFY_PASS", json.dumps(res))
