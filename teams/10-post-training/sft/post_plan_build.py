"""post_plan_build.py - build the PRODUCTION post-training plan from what the repository registers (review 92ed8006 B1), and refuse to write one that post_plan.check does not accept.

  post_plan_build.py --revisions pins.json --dictionary-sha256 HEX64 --run-id RUN --out post_plan.json [--frozen-at EPOCH] [--model-id ID --k 8] [--swe-ids FILE] [--roots JSON | --roots-from-tasks TASKS.jsonl]

SFT: every adapter in convert.ADAPTERS whose licence row is allowed and whose source has a 40-hex pin. Preference: every converter in convert_pref.SET_ADAPTERS with a pin in the same file (revision =
the pin). RL tasks: the code-contests train pool at the count its close manifest records (not the held-out rows, not MATH, which is reserved until admitted, not the proposed Codeforces top-up).
RL graded: only when --model-id and --k name an immutable checkpoint; the planned task-id digest comes from the tasks file when it exists. SWE: only with --swe-ids (a file of the planned environment
ids; its digest is recorded). Every set that is registered but NOT selected is listed in `excluded` with its reason, so a missing set is a decision on the page, never an accident.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "adapters"))
import post_plan  # noqa: E402

RL = HERE.parent / "rl-data" / "manifests"


def build(revisions, dictionary_sha256, run_id, frozen_at=None, model_id=None, k=None, swe_ids=None, limits=None, convert=None, convert_pref=None, thresholds=None, roots=None, hold=None):
    import convert as _c
    import convert_pref as _cp
    convert, convert_pref = convert or _c, convert_pref or _cp
    pins = json.loads(Path(revisions).read_text(encoding="utf-8")).get("datasets", {})
    sets, excluded = [], {}
    for sid in sorted(convert.ADAPTERS):
        try:
            row = convert.licence_row(sid)
            convert.check_allowed(row)
        except (SystemExit, KeyError, ValueError) as e:
            excluded[sid] = f"licence gate: {str(e)[:80]}"
            continue
        if not post_plan.HEX40.fullmatch((pins.get(row["source"]) or {}).get("sha", "") or ""):
            excluded[sid] = f"no 40-hex pin for {row['source']}"
            continue
        if sid in (hold or {}):
            excluded[sid] = f"held for the first release: {hold[sid]}"
            continue
        sets.append({"id": sid, "stage": "sft"})
    unknown_hold = sorted(h for h in (hold or {}) if h not in {s_["id"] for s_ in sets} and not str(excluded.get(h, "")).startswith("held for the first release"))
    if unknown_hold:
        raise SystemExit(f"--hold-csv names sets that are not pinned SFT sets of this plan: {unknown_hold}")
    for sid, (_adapter, hub, _lang, _cols) in sorted(convert_pref.SET_ADAPTERS.items()):
        sha = (pins.get(hub) or {}).get("sha", "")
        if not post_plan.HEX40.fullmatch(sha or ""):
            excluded[sid] = f"no 40-hex pin for {hub}"
            continue
        row = {"id": sid, "stage": "preference", "output": f"pref/{sid}/manifest.json", "expected": 1, "revision": sha, "dictionary_sha256": dictionary_sha256}
        if (thresholds or {}).get(sid):
            row["expected"] = row["expected_pairs_min"] = int(thresholds[sid])      # an APPROVED production threshold; without one the plan stays a rehearsal plan
        sets.append(row)
    close = json.loads((RL / "rl_data_v1_close.json").read_text(encoding="utf-8"))["parts"]
    n = close["code"]["train_pool_tasks"]
    rl_row = {"id": close["code"]["set"], "stage": "rl", "artifact": "tasks", "expected": n, "output": f"rl/{close['code']['set']}.tasks.jsonl"}
    rl_row.update({k_: v for k_, v in ((roots or {}).get(close["code"]["set"]) or {}).items() if k_ in ("expected_ids_sha256", "expected_content_sha256")})      # the immutable membership and content roots of the reviewed split
    sets.append(rl_row)
    excluded[close["heldout"]["set"] + "#heldout"] = "held-out RL evaluation rows: never in RL or SFT training"
    excluded[close["math"]["set"]] = close["math"]["status"]
    excluded["rl-code-topup-cf"] = "proposed top-up: not admitted"
    if model_id and k:
        sets.append({"id": close["code"]["set"] + "-graded", "stage": "rl", "artifact": "graded", "expected": n, "output": f"rl/{close['code']['set']}.graded.json", "model_id": model_id, "k": k})
    else:
        excluded[close["code"]["set"] + "-graded"] = "no immutable checkpoint named: grading is a later stage (needs a served model)"
    if swe_ids:
        ids = sorted(json.loads(Path(swe_ids).read_text(encoding="utf-8")))
        sets.append({"id": "swe-envs", "stage": "swe", "expected": len(ids), "output": "swe/envs.journal.jsonl", "expected_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()})
    else:
        excluded["swe-envs"] = "no planned environment id list given"
    plan = {"schema": "era-post-plan/1", "run_id": run_id, "limits": limits or {"budget_gb": 30, "global_budget_gb": 800, "max_hub_gb": 60, "threads": 4, "roll_mb": 400},
            "revisions_sha256": hashlib.sha256(Path(revisions).read_bytes()).hexdigest(),
            "sets": sets, "excluded": dict(sorted(excluded.items())), "frozen_at": frozen_at if frozen_at is not None else time.time()}
    missing = [s_["id"] for s_ in sets if (s_["stage"] == "preference" and not s_.get("expected_pairs_min")) or (s_["stage"] == "rl" and s_.get("artifact") == "tasks" and not (s_.get("expected_ids_sha256") and s_.get("expected_content_sha256")))]
    if hold:
        plan["held"] = sorted(hold)
    clash = sorted({s_["id"] for s_ in sets} & set(excluded))
    if clash:
        raise SystemExit(f"a set is both planned and excluded: {clash}")
    plan["production_ready"] = not missing
    plan["production_blockers"] = [f"{i}: needs an approved threshold or immutable roots" for i in missing]
    return plan


def roots_from_tasks(tasks_path, expected: int, reviewed_ids_sha256: str | None = None) -> dict:
    """The immutable RL roots of a reviewed task file, computed by post_validate.rl_tasks itself (the check the release runs), so the plan's roots can never be
    in another digest format than the one they are compared with. rl_v1_close records the reviewed split's ids as sha256 over "<id>\\n" lines, which is not the
    validator's form ("\\n".join, no last newline): the close digest is a membership CHECK here, never copied into the plan."""
    import post_validate as pv
    st, msg, ev = pv.rl_tasks({"expected": expected}, Path(tasks_path), {"mode": "rehearsal"})
    if st != "COMPLETE":
        raise SystemExit(f"{tasks_path}: {st}: {msg}")
    if reviewed_ids_sha256:
        ids = sorted(json.loads(line)["id"] for line in Path(tasks_path).read_text(encoding="utf-8").splitlines() if line.strip())
        if hashlib.sha256("".join(f"{i}\n" for i in ids).encode()).hexdigest() != reviewed_ids_sha256:
            raise SystemExit(f"{tasks_path}: its task ids are not the reviewed split (rl_data_v1_close train_pool_ids_sha256 {reviewed_ids_sha256[:12]})")
    return {"expected_ids_sha256": ev["ids_sha256"], "expected_content_sha256": ev["content_sha256"]}


HOLD_CSV_DECISIONS = ("CANDIDATE", "HOLD")


def read_hold_csv(path, revisions):
    """A selection CSV -> ({held set id: reason}, [candidate set ids]). Refused, so a slip in the file never plans a held set without notice:
    a decision other than CANDIDATE or HOLD, a set named twice, a HOLD row without a reason, and a row whose revision is not the pin of its
    repo in --revisions (when the CSV has repo and revision columns)."""
    import csv
    pins = json.loads(Path(revisions).read_text(encoding="utf-8")).get("datasets", {})
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"set_id", "recommendation", "reason"} <= set(rows[0]):
        raise SystemExit(f"--hold-csv needs the columns set_id, recommendation, reason: {path}")
    hold, candidates, seen, bad = {}, [], set(), []
    for n, r in enumerate(rows, 2):
        sid, rec = (r.get("set_id") or "").strip(), (r.get("recommendation") or "").strip().upper()
        if rec not in HOLD_CSV_DECISIONS:
            bad.append(f"line {n} {sid}: recommendation {r.get('recommendation')!r} is not CANDIDATE or HOLD")
        if sid in seen:
            bad.append(f"line {n} {sid}: named twice")
        seen.add(sid)
        if rec == "HOLD" and not (r.get("reason") or "").strip():
            bad.append(f"line {n} {sid}: HOLD without a reason")
        if r.get("repo") and r.get("revision") is not None:
            pin = (pins.get(r["repo"]) or {}).get("sha", "")
            if r["revision"].strip() != pin:
                bad.append(f"line {n} {sid}: revision {r['revision'][:12]} is not the --revisions pin {str(pin)[:12] or 'none'} of {r['repo']}")
        if rec == "HOLD":
            hold[sid] = r["reason"]
        elif rec == "CANDIDATE":
            candidates.append(sid)
    if bad:
        raise SystemExit("--hold-csv refused: " + "; ".join(bad[:10]) + (f" (and {len(bad) - 10} more)" if len(bad) > 10 else ""))
    return hold, candidates


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--revisions", required=True)
    ap.add_argument("--dictionary-sha256", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frozen-at", type=float)
    ap.add_argument("--model-id")
    ap.add_argument("--k", type=int)
    ap.add_argument("--swe-ids")
    ap.add_argument("--hold-csv", help="a selection CSV (set_id, recommendation, reason): every row with recommendation HOLD is left out of the plan, with its reason, and listed in `held`")
    ap.add_argument("--thresholds", help="JSON {preference set id: approved minimum pairs}")
    ap.add_argument("--roots", help="JSON {rl set id: {expected_ids_sha256, expected_content_sha256}} from the reviewed split")
    ap.add_argument("--roots-from-tasks", help="the reviewed code-contests task file: its roots are computed by post_validate.rl_tasks, and its ids must be the "
                                               "train pool rl_data_v1_close records (train_pool_tasks, train_pool_ids_sha256)")
    a = ap.parse_args(argv)
    if a.roots and a.roots_from_tasks:
        raise SystemExit("--roots and --roots-from-tasks exclude each other")
    roots = json.loads(Path(a.roots).read_text()) if a.roots else None
    hold, candidates = (read_hold_csv(a.hold_csv, a.revisions) if a.hold_csv else (None, None))
    if a.roots_from_tasks:
        code = json.loads((RL / "rl_data_v1_close.json").read_text(encoding="utf-8"))["parts"]["code"]
        roots = {code["set"]: roots_from_tasks(a.roots_from_tasks, code["train_pool_tasks"], code["train_pool_ids_sha256"])}
    plan = build(a.revisions, a.dictionary_sha256, a.run_id, a.frozen_at, a.model_id, a.k, a.swe_ids,
                 thresholds=json.loads(Path(a.thresholds).read_text()) if a.thresholds else None, roots=roots, hold=hold)
    if candidates is not None:
        planned = {s_["id"] for s_ in plan["sets"] if s_["stage"] == "sft"}
        unknown = sorted(set(candidates) - planned)
        if unknown:
            raise SystemExit(f"--hold-csv names CANDIDATE sets that are not pinned SFT sets of this plan: {unknown}")
    try:
        post_plan.check(plan, a.revisions)
    except post_plan.PlanRefused as e:
        print(f"PLAN_REFUSED {e}")
        return 1
    Path(a.out).write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    kinds = {}
    for s in plan["sets"]:
        kinds[s["stage"]] = kinds.get(s["stage"], 0) + 1
    print(f"PLAN_OK {kinds}, {len(plan['excluded'])} excluded, production_ready={plan['production_ready']}" + (f" ({len(plan['production_blockers'])} blockers)" if plan['production_blockers'] else "") + f"; sha256 {hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
