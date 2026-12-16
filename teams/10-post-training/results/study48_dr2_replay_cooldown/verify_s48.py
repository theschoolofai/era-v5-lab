"""Independent offline verifier for Study 48 (SHA-256, schedule invariants, freeze/router integrity, and causal ordering)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
HW_FORBIDDEN = re.compile(r"(NVIDIA|H100|H200|A100|HBM3|80GB|141GB)", re.I)

EXPECTED_ARMS = [
    "Muon_SR2p5_Cool183_HCFA10_CompassW61_LR5p5e3_s1234",
    "Muon_SR2p5_Cool183_HCFA10_CompassW61_LR5p5e3_s4242",
    "Muon_SR2p5_Late183_HCFA10_CompassW61_LR5p5e3_s4242",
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
    assert len(rows) == 5, f"Expected 5 manifest entries, got {len(rows)}"
    for expected_sha, fname in rows:
        p = OUT / fname.strip()
        assert p.is_file(), f"Missing file {p}"
        assert sha256_file(p) == expected_sha, f"SHA-256 mismatch on {fname}"

    raw_summary = (OUT / "summary.json").read_text(encoding="utf-8")
    assert not HW_FORBIDDEN.search(raw_summary), "Forbidden GPU brand/VRAM string in summary.json"
    summary = json.loads(raw_summary)
    assert summary["status"] == "DONE"
    assert summary["hardware"] == "one cloud GPU"
    assert summary["training_mbpp_rows"] == 0

    sched = summary["schedule_metadata"]
    for name in EXPECTED_ARMS[:2]:
        assert sched[name]["early_replay_rows"] == 100 and sched[name]["late_replay_rows"] == 0
    assert sched[EXPECTED_ARMS[2]]["early_replay_rows"] == 0 and sched[EXPECTED_ARMS[2]]["late_replay_rows"] == 100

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
        assert cp["slices_over_0.05"] == 0
        out_tbl[name] = {
            "nll": round(cp["eval_nll"], 4),
            "cl32": cp["closed"],
            "cl45": cp["clusters_any_closed"],
            "rep32": round(cp["rep_rate"] * 100, 1),
            "rep45": round(cp["cluster_rep_rate"] * 100, 1),
            "max_slice": round(cp["max_slice"], 4),
            "over_0.05": cp["slices_over_0.05"],
            "delta_bpb_all": round(cp["delta_bpb_all"], 4),
        }

    c2 = out_tbl["Muon_SR2p5_Cool183_HCFA10_CompassW61_LR5p5e3_s4242"]
    l2 = out_tbl["Muon_SR2p5_Late183_HCFA10_CompassW61_LR5p5e3_s4242"]
    assert c2["cl32"] > l2["cl32"] and c2["max_slice"] < l2["max_slice"] and c2["nll"] < l2["nll"]
    return {"manifest_ok": len(rows), "arms": out_tbl}


if __name__ == "__main__":
    res = verify()
    print("STUDY_48_VERIFY_PASS", json.dumps(res))
