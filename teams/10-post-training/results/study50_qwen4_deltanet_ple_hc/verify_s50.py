"""Offline verifier for Study 50 (Qwen/Qwen4-35B-A3B cross-architecture transfer and FreezeHC ablation)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MANIFEST = OUT / "SHA256SUMS.txt"

EXPECTED_ARMS = (
    "Base_Qwen4",
    "S2_TrainHC_to_S3_PlainRLVR",
    "S2_TrainHC_to_S3_FixedHCFA2",
    "S2_FreezeHC_to_S3_FixedHCFA2_FreezeHC",
    "S2_TrainHC_to_S3_FixedHCFA2_QRestore",
)

FORBIDDEN_HW = re.compile(r"\b(H100|H200|A100|B200|L4|T4|V100|NVIDIA|80\s*GB|141\s*GB)\b", re.I)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_study50(out_dir: Path = OUT) -> dict:
    manifest = out_dir / "SHA256SUMS.txt"
    assert manifest.is_file(), f"Missing manifest {manifest}"
    lines = [l.strip() for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 7, f"Expected 7 manifest entries, got {len(lines)}"
    for line in lines:
        digest, fname = line.split("  ", 1)
        p = out_dir / fname
        assert p.is_file(), f"Missing file {p}"
        got = _sha256(p)
        assert got == digest, f"SHA-256 mismatch for {fname}: {got} != {digest}"
        txt = p.read_text(encoding="utf-8")
        assert not FORBIDDEN_HW.search(txt), f"Forbidden hardware string in {fname}"

    run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run["hardware"] == "one cloud GPU"
    assert tuple(run["arms_completed"]) == EXPECTED_ARMS

    arms_summary = {}
    for name in EXPECTED_ARMS:
        a = json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
        assert a["hardware"] == "one cloud GPU"
        fc = a["freeze_checks"]
        assert fc["routed_unchanged"] and fc["shared_unchanged"] and fc["ple_embed_unchanged"]
        assert fc["ple_embed_devices"] == ["cpu"] and fc["ple_embed_requires_grad"] is False
        assert a["routing"]["adamw_param_count"] == 0
        if name == "S2_FreezeHC_to_S3_FixedHCFA2_FreezeHC":
            assert fc["hc_unchanged"] is True
            assert a["displacement"]["hyper_connection"]["delta_frob"] == 0.0
        if name == "S2_TrainHC_to_S3_FixedHCFA2_QRestore":
            assert a["q_restore"]["restored_matrices"] == 10
        ce = a["code_eval"]
        assert ce["problems"] == 96 and ce["samples"] == 384
        assert ce["matched64"]["problems"] == 64 and ce["matched64"]["samples"] == 256
        arms_summary[name] = {
            "pref_pct": round(a["pref_eval"]["pref_acc_mean"] * 100.0, 2),
            "code96_p1_pct": round(ce["pass1"] * 100.0, 2),
            "code96_p4_pct": round(ce["pass4"] * 100.0, 2),
            "code64_p1_pct": round(ce["matched64"]["pass1"] * 100.0, 2),
            "pass_cnt_96": int(sum(ce["success_counts"])),
        }

    paired = json.loads((out_dir / "paired.json").read_text(encoding="utf-8"))
    assert len(paired["code_contrasts_96"]) == 10
    assert len(paired["code_contrasts_64"]) == 10
    assert len(paired["pref_contrasts"]) == 10
    return {"manifest_ok": len(lines), "arms": arms_summary}


if __name__ == "__main__":
    summary = verify_study50()
    print("STUDY_50_VERIFY_PASS", json.dumps(summary))
    sys.exit(0)
