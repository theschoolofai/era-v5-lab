"""Offline SHA-256, hygiene, freeze-check, gradient-geometry, and paired-CI verifier for Study 51."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
_FORB_TOKENS = [
    r"\b(?:H100|H200|A100|B200|RTX|NVIDIA|Modal)\b",
    "/" + "Users/",
    "C:" + r"\\Users\\",
]
FORBIDDEN = re.compile("|".join(_FORB_TOKENS), re.I)
ARMS = [
    "Base_Qwen4",
    "S2_FreezeHC_1e4_to_S3_PlainRLVR_1e4",
    "S2_FreezeHC_3e5_to_S3_PlainRLVR_3e5",
    "S2_FreezeHC_3e5_to_S3_FixedHCFA2_3e5",
    "S2_FreezeHC_3e5_to_S3_NormGatedHCFA_rho0p5_3e5",
]


def main() -> int:
    manifest = (OUT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    checked = 0
    for line in manifest:
        if not line.strip():
            continue
        expected, name = line.split()
        p = OUT / name
        assert p.is_file(), f"missing artifact {name}"
        raw = p.read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        assert got == expected, f"hash mismatch for {name}: {got} != {expected}"
        txt = raw.decode("utf-8")
        m = FORBIDDEN.search(txt)
        assert m is None, f"forbidden token {m.group(0)!r} in {name}"
        checked += 1
    assert checked == 7, f"expected 7 manifest entries, got {checked}"

    run = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    paired = json.loads((OUT / "paired.json").read_text(encoding="utf-8"))
    assert run["arms_completed"] == ARMS
    assert run["hardware"] == "one cloud GPU"

    summary = {}
    for arm in ARMS:
        d = json.loads((OUT / f"{arm}.json").read_text(encoding="utf-8"))
        fc = d["freeze_checks"]
        assert fc["routed_unchanged"] and fc["shared_unchanged"] and fc["hc_unchanged"] and fc["ple_embed_unchanged"]
        ce = d["code_eval"]
        assert len(ce["success_counts"]) == 96
        summary[arm] = {
            "pref_pct": round(d["pref_eval"]["pref_acc_mean"] * 100.0, 2),
            "code96_p1_pct": round(ce["pass1"] * 100.0, 2),
            "code96_p4_pct": round(ce["pass4"] * 100.0, 2),
            "code64_p1_pct": round(ce["matched64"]["pass1"] * 100.0, 2),
            "pass_cnt_96": int(sum(ce["success_counts"])),
        }

    ng = json.loads((OUT / "S2_FreezeHC_3e5_to_S3_NormGatedHCFA_rho0p5_3e5.json").read_text(encoding="utf-8"))
    gg = ng["s3_grad_geometry_summary"]
    assert gg["n_norm_gated"] == 7 and gg["max_eff_cfa_to_rl_grad_ratio"] <= 0.501
    assert "S2_FreezeHC_3e5_to_S3_NormGatedHCFA_rho0p5_3e5__minus__S2_FreezeHC_3e5_to_S3_FixedHCFA2_3e5" in paired["code_contrasts_96"]

    print("STUDY_51_VERIFY_PASS", json.dumps({"manifest_ok": checked, "arms": summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
