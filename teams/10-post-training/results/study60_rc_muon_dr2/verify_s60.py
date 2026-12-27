"""Independent Study 60 artifact verifier (Study 60 locked design).

Re-verifies:
1. SHA256SUMS.txt covers every artifact file byte-for-byte.
2. run_summary.json code_sha256 matches the committed runner scripts byte-for-byte.
3. Complete 24/24 fits and 25/25 evals, all frozen_ok=True, zero aborted_reason, all replay sum checks <= 1% L1.
4. Exact recomputation of all arm means, paired bootstrap 95% CIs (PCG64 seed 60, 20,000 reps),
   and conjunctive promotion gates from raw eval_*.json and fit_*.json files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data_s60 import EXPECTED_CKPT_SHA256, EXPECTED_TOK_SHA256, SEEDS
from study_s60 import ALL_ARMS, compute_study60_bootstrap


def verify_out_dir(out_dir: Path) -> dict:
    sums_path = out_dir / "SHA256SUMS.txt"
    if not sums_path.exists():
        raise AssertionError(f"Missing {sums_path}")

    entries = [line.strip().split(None, 1) for line in sums_path.read_text().splitlines() if line.strip()]
    recorded = {fname: digest for digest, fname in entries}
    actual_files = sorted(
        p.name for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(".tmp")
    )
    if sorted(recorded.keys()) != actual_files:
        raise AssertionError(f"SHA256SUMS file mismatch: recorded={len(recorded)} actual={len(actual_files)}")
    for fname, expected in recorded.items():
        got = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        if got != expected:
            raise AssertionError(f"SHA256 mismatch on {fname}: {got} != {expected}")

    rs = json.loads((out_dir / "run_summary.json").read_text())
    assert rs["status"] == "complete", f"status={rs['status']}"
    assert rs["aborted_reason"] is None
    assert rs["ckpt_sha256"] == EXPECTED_CKPT_SHA256
    assert rs["tok_sha256"] == EXPECTED_TOK_SHA256
    assert rs["n_fits"] == 24 and rs["n_evals"] == 25

    code_hashes = rs.get("code_sha256")
    if not isinstance(code_hashes, dict):
        raise AssertionError("Missing code_sha256 in run_summary.json")
    for fname in ("data_s60.py", "rc_muon_s60.py", "study_s60.py", "verify_s60.py"):
        if fname not in code_hashes:
            raise AssertionError(f"Missing code_sha256 entry for {fname}")
        disk_path = HERE / fname
        if not disk_path.exists():
            raise AssertionError(f"Missing runner script {disk_path}")
        got_code = hashlib.sha256(disk_path.read_bytes()).hexdigest()
        if got_code != code_hashes[fname]:
            raise AssertionError(f"code_sha256 mismatch on {fname}: disk={got_code} != summary={code_hashes[fname]}")

    evals = {"base": json.loads((out_dir / "eval_base.json").read_text())}
    fits = {}
    for sd in SEEDS:
        for arm in ALL_ARMS:
            rk = f"{sd}_{arm}"
            fits[rk] = json.loads((out_dir / f"fit_{rk}.json").read_text())
            evals[rk] = json.loads((out_dir / f"eval_{rk}.json").read_text())
            assert fits[rk]["frozen_ok"] is True, f"frozen_ok failed on {rk}"
            assert fits[rk]["aborted_reason"] is None, f"aborted on {rk}"
            assert fits[rk]["completed_steps"] == 64, f"steps != 64 on {rk}"
            if arm in ("B1", "B2"):
                rc = fits[rk]["replay_check"]
                assert rc and rc["pass"] is True, f"replay check failed on {rk}: {rc}"

    recomp = compute_study60_bootstrap(evals, fits)
    saved = rs["bootstrap"]
    assert recomp["promote"] == saved["promote"], "promote mismatch"
    assert recomp["winner"] == saved["winner"], "winner mismatch"
    for cname, cv in recomp["contrasts"].items():
        sv = saved["contrasts"][cname]
        for metric in ("L", "D", "K"):
            for fld in ("mean", "ci95_lo", "ci95_hi"):
                diff = abs(cv[metric][fld] - sv[metric][fld])
                assert diff < 1e-12, f"bootstrap mismatch {cname}.{metric}.{fld}: {diff}"

    out = {
        "status": "STUDY60_VERIFY_PASS",
        "files": len(actual_files),
        "fits": f"{len(fits)}/24",
        "evals": f"{len(evals)}/25",
        "promote": recomp["promote"],
        "winner": recomp["winner"],
        "arm_means": recomp["arm_means"],
        "contrasts": recomp["contrasts"],
        "promotion_checks": recomp["promotion_checks"],
    }
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: verify_s60.py <out_dir>", file=sys.stderr)
        return 2
    res = verify_out_dir(Path(sys.argv[1]))
    print(json.dumps(res, indent=2, sort_keys=True))
    print(
        f"STUDY60_VERIFY_PASS files={res['files']} fits={res['fits']} "
        f"evals={res['evals']} promote={res['promote']} winner={res['winner']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
