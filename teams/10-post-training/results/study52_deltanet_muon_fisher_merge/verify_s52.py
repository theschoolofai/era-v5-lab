"""Offline verifier for the public Study 52 artifacts."""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re

EXPECTED_ARMS = (
    "Base_36B", "Par_Add", "Par_FisherRevert_3pct", "Par_ScaledTA_MatchedDist",
    "Par_RandomRevert_3pct", "Par_Add_QRestore", "Seq_S2_to_S3_Plain",
)
PUBLIC_JSON = frozenset(f"{name}.json" for name in (*EXPECTED_ARMS, "paired", "merge_diagnostics", "run"))
HW_FORBIDDEN = re.compile(
    r"(?<![a-z0-9])(?:H100|H200|A100|B200|L4|T4|V100|NVIDIA|GeForce|HBM[23]e?|"
    r"A6000|RTX|L40S|B300|Modal|(?:80|141)\s*Gi?B)(?![a-z0-9])", re.I,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hygiene_json(value):
    """Reject hardware metadata even when it is nested or JSON-escaped."""
    if isinstance(value, Path):
        value = value.read_text(encoding="utf-8")
    parsed = json.loads(value) if isinstance(value, (str, bytes)) else value
    text = json.dumps(parsed, ensure_ascii=False, allow_nan=False)
    if HW_FORBIDDEN.search(text):
        raise ValueError("forbidden hardware metadata in public JSON")
    if isinstance(parsed, dict) and "hardware" in parsed and parsed["hardware"] != "one cloud GPU":
        raise ValueError("unexpected public hardware label")
    return parsed


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_arm(name, arm):
    _require(arm["arm"] == name and arm["hardware"] == "one cloud GPU", f"arm identity: {name}")
    _require(arm["route_flips"] == 0, f"route replay: {name}")
    for digest in ("frozen_routed_digest", "frozen_shared_digest"):
        d = arm["displacement_and_freeze_report"][digest]
        _require(d["pass"] is True and d["before"] == d["after"], f"freeze invariant: {name}")
    pref, code = arm["pref_eval"], arm["code_eval"]
    _require(pref["n"] == 128 and len(pref["per_pair_wins_mean"]) == 128, f"preference cohort: {name}")
    counts = code["success_counts"]
    _require(code["problems"] == 64 and code["samples"] == 256 and len(counts) == 64
             and all(type(x) is int and 0 <= x <= 4 for x in counts), f"code cohort: {name}")
    _require(code["pass@1"] == sum(counts) / 256 and code["pass@4"] == sum(v > 0 for v in counts) / 64,
             f"code metrics: {name}")
    _require(sum(code["outcomes"].values()) == 256
             and code["outcomes"].get("pass", 0) == sum(counts)
             and code["no_code"] == code["outcomes"].get("no_code", 0)
             and code["syntax"] == code["outcomes"].get("syntax", 0)
             and 0 <= code["ext"] <= 1 and 0 <= code["trunc"] <= 1
             and 0 <= code["hard_forgot_ge2"] <= 64, f"code outcomes: {name}")
    routing = arm["routing"]
    _require(routing["freeze_shared"] is True and routing["partition_qkv"] is True
             and routing["ns_steps"] == 5 and routing["optimizer"] == "muon_only"
             and routing["adamw_params"] == routing["adamw_matrices"] == 0, f"Muon routing: {name}")
    expected_steps = (0, 0) if name == "Base_36B" else (24, 4)
    _require((len(arm["s2_step_logs"]), len(arm["s3_step_logs"])) == expected_steps,
             f"training exposure: {name}")
    for log in arm["s3_step_logs"]:
        _require(all(ep["teacher_route_flip_rate"] == 0 for ep in log["epochs"]), f"teacher replay: {name}")
    _require(math.isfinite(arm["kl_drift_nats"]) and arm["kl_drift_nats"] >= 0, f"forward KL: {name}")
    if name == "Base_36B":
        _require(arm["kl_drift_nats"] == arm["echo"]["common_mode_norm"] == 0, "base drift")
    if name == "Par_Add_QRestore":
        _require(arm["q_restore"]["restored_matrices"] == 10, "Q-Restore scope")


def verify(out: Path | None = None, *, allow_stopped: bool = False):
    out = Path(out) if out is not None else Path(__file__).resolve().parent / "out"
    manifest = out / "SHA256SUMS.txt"
    entries = [line.split(maxsplit=1) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = {}
    for sha, name in entries:
        path = out / name
        _require(path.is_file() and not path.is_symlink() and sha256_file(path) == sha,
                 f"SHA-256 mismatch on {name}")
        results[name] = check_hygiene_json(path)
    _require("run.json" in results, "missing run.json")
    run = results["run.json"]
    if allow_stopped:
        _require(run["status"] in ("DONE", "STOPPED"), f"unexpected run status: {run['status']}")
        arms_done = tuple(run["arms_completed"])
        _require(len(arms_done) >= 1 and set(arms_done).issubset(set(EXPECTED_ARMS)), "invalid arms_completed")
        expected_public = frozenset(f"{name}.json" for name in (*arms_done, "paired", "merge_diagnostics", "run"))
    else:
        _require(run["status"] == "DONE" and tuple(run["arms_completed"]) == EXPECTED_ARMS, "run identity or completion")
        arms_done = EXPECTED_ARMS
        expected_public = PUBLIC_JSON
    _require(run["seed"] == run["code_eval_seed"] == 5252, "run seed mismatch")
    _require(len(entries) == len(expected_public) and {entry[1] for entry in entries} == expected_public,
             "manifest does not list the expected results exactly once")
    _require({p.name for p in out.glob("*.json")} == expected_public, "unexpected public JSON")
    cohort = set()
    for name in arms_done:
        arm = results[f"{name}.json"]
        check_arm(name, arm)
        _require(arm["fingerprint"] == run["fingerprint"], f"run fingerprint: {name}")
        cohort.add(arm["code_eval"]["ordered_cohort_sha256"])
    _require(len(cohort) == 1, "code cohort differs across arms")
    paired = results["paired.json"]
    _require(set(paired["pairwise"]) == {f"{a}__vs__{b}" for a, b in combinations(arms_done, 2)}
             and all(v["pref"]["n"] == 128 and v["pass@1"]["n"] == 64 for v in paired["pairwise"].values()),
             "paired bootstrap coverage")
    expected_refs = {ref for ref in ("Par_Add", "Seq_S2_to_S3_Plain") if ref in arms_done}
    _require(set(paired["drift_reduction_pct"]) == expected_refs
             and all(set(x) == set(arms_done) for x in paired["drift_reduction_pct"].values()),
             "drift comparison coverage")
    diag = results["merge_diagnostics.json"]
    fr, rnd = diag["fisher_reversion"], diag["random_reversion"]
    eps = fr["eps_realized"]
    _require(0 <= rnd["eps_realized"] <= eps + 1e-12 and eps <= 0.03 + 1e-12, "reversion mass")
    threshold = 2 * math.sqrt(eps) - eps
    _require(math.isclose(threshold, fr["prop1_scaling_threshold"], abs_tol=1e-12)
             and fr["prop1_advantage"] is (fr["predicted_drift_removed_R_eps"] > threshold), "Prop. 1")
    _require(diag["K_Delta_S2_plus_Delta_S3"] == results["Par_Add.json"]["kl_drift_nats"], "addition KL")
    return {"manifest_ok": len(entries), "status": run["status"], "arms": list(arms_done)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path)
    parser.add_argument("--allow-stopped", action="store_true")
    args = parser.parse_args()
    print("STUDY52_VERIFY_PASS", json.dumps(verify(args.out, allow_stopped=args.allow_stopped)))
