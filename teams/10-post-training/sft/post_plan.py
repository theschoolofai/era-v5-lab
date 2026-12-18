"""post_plan.py - ONE frozen plan for the post-training data, checked before work starts and reconciled when it ends (review POST-001, POST-002, POST-005, G1/G5).

The plan names every selected set with its stage (sft, preference, rl, swe, d3, shard), the limits the whole run uses, and the sets that are excluded on purpose. A registered adapter that is not
in the plan is not part of the run; a set in the plan that is unknown, unpinned, refused by the licence gate, repeated or unsupported stops the run BEFORE any conversion.

  post_plan.py check     --plan P --revisions R              exit 0 only when every selected set is runnable; prints the sets, one per line, newline-terminated (the last line too)
  post_plan.py reconcile --plan P --out-dir D [--rl-dir X] [--receipt POST_RECEIPT.json]   exit 0 only when every required set has a COMPLETE result that its stage's validator
                         (post_validate.py) accepts from the CONTENT of the artifact; --receipt writes era-post-receipt/1 (digest over the plan and every artifact's evidence)
  post_plan.py limits    --plan P --key budget_gb            print one limit (so the launcher reads the plan, never its own defaults)

Plan file (JSON):
  {"schema": "era-post-plan/1", "run_id": "...", "limits": {"budget_gb": 30, "global_budget_gb": 800, "max_hub_gb": 60, "threads": 4, "roll_mb": 400},
   "sets": [{"id": "sft-code-commitpackft", "stage": "sft"}, {"id": "pref-ultrafeedback", "stage": "preference", "output": "pref/ultrafeedback.manifest.json"},
            {"id": "rl-math-big-math-verified", "stage": "rl", "artifact": "tasks", "expected": 1234, "output": "rl/rl-math-big-math-verified.tasks.jsonl"}],
   "frozen_at": 1766000000}
Every non-SFT set needs `output` (used by no other set) and `expected`; a preference set also `revision` (40 hex) and `dictionary_sha256`; a graded rl set (`"artifact": "graded"`) also `model_id` and `k`.
   "excluded": {"sft-x": "licence row refused"}}
A `shard` set is a cut of trainer shards: `output` is the cutter's `release.manifest` (sft/post_shard_cut.py), `expected` the fewest documents, `dictionary_sha256` (and
optionally `encoder_sha256`) the pins its shards must carry. It is COMPLETE only when every shard of the release opens with all of post_shard's checks (hashes, headers, mask
binding, ids inside the vocabulary) under those pins and the counts reconcile (post_validate.shard_release).
A completed SFT set is the CURRENT pointer of its folder: its PARTS.json lists the parts, each part's sha256 equals the file, and RUN_STATUS.json says complete.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
STAGES = ("sft", "preference", "rl", "swe", "d3", "shard")
HEX40 = re.compile(r"[0-9a-f]{40}")
LIMITS = ("budget_gb", "global_budget_gb", "max_hub_gb", "threads", "roll_mb")


class PlanRefused(ValueError):
    pass


def load(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("schema") != "era-post-plan/1":
        raise PlanRefused("not an era-post-plan/1")
    lim = plan.get("limits") or {}
    missing = [k for k in LIMITS if not isinstance(lim.get(k), (int, float)) or lim[k] <= 0]
    if missing:
        raise PlanRefused(f"limits missing or not positive: {missing} (the run's limits come from the plan, not from small-run defaults)")
    sets = plan.get("sets")
    if not isinstance(sets, list) or not sets:
        raise PlanRefused("the plan selects no set (an empty selection is not a run)")
    return plan


def check(plan, revisions_path, convert=None):
    """Raise PlanRefused with every problem; return the selected set ids in plan order."""
    if convert is None:
        import convert as convert
    ids = [s.get("id") for s in plan["sets"]]
    problems = []
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        problems.append(f"set ids repeated: {dup}")
    pins = json.loads(Path(revisions_path).read_text(encoding="utf-8")).get("datasets", {})
    for s in plan["sets"]:
        sid, stage = s.get("id"), s.get("stage")
        if not isinstance(sid, str) or not sid:
            problems.append(f"a set without an id: {s}")
            continue
        if stage not in STAGES:
            problems.append(f"{sid}: stage {stage!r} is not one of {STAGES}")
            continue
        if sid in (plan.get("excluded") or {}):
            problems.append(f"{sid}: both selected and excluded")
        if stage == "sft":
            if sid not in convert.ADAPTERS:
                problems.append(f"{sid}: no SFT adapter is registered for this id")
                continue
            try:
                row = convert.licence_row(sid)
                convert.check_allowed(row)
            except (SystemExit, KeyError, ValueError) as e:
                problems.append(f"{sid}: the licence gate refuses it ({e})")
                continue
            sha = (pins.get(row["source"]) or {}).get("sha", "")
            if not HEX40.fullmatch(sha or ""):
                problems.append(f"{sid}: source {row['source']} has no 40-hex pin in {Path(revisions_path).name}")
        elif stage == "d3" and not (s.get("output") and s.get("shard_root")):
            problems.append(f"{sid}: a d3 set must name its selection folder (output) and the fetched shard_root")
        elif not s.get("output"):
            problems.append(f"{sid}: a {stage} set must name its final output file")
        elif stage != "d3":
            if not isinstance(s.get("expected"), int) or s["expected"] <= 0:
                problems.append(f"{sid}: a {stage} set must say how many items it expects (`expected`)")
            if stage == "preference":
                try:
                    import convert_pref
                    if sid not in convert_pref.SET_ADAPTERS:
                        problems.append(f"{sid}: no preference converter is registered for this id")
                except ImportError:
                    pass
                if not HEX40.fullmatch(s.get("revision") or "") or not re.fullmatch(r"[0-9a-f]{64}", s.get("dictionary_sha256") or ""):
                    problems.append(f"{sid}: a preference set needs a 40-hex revision and the 64-hex dictionary_sha256")
            if stage == "shard" and not re.fullmatch(r"[0-9a-f]{64}", s.get("dictionary_sha256") or ""):
                problems.append(f"{sid}: a shard set needs the 64-hex dictionary_sha256 its shards must carry")
            if stage == "shard" and s.get("encoder_sha256") is not None and not re.fullmatch(r"[0-9a-f]{64}", s["encoder_sha256"]):
                problems.append(f"{sid}: encoder_sha256 of a shard set must be 64 hex when given")
            if stage == "rl" and s.get("artifact") == "graded" and (not s.get("model_id") or s["model_id"] == "unknown" or not isinstance(s.get("k"), int)):
                problems.append(f"{sid}: a graded rl set needs an immutable model_id (not 'unknown') and k")
            if stage == "rl" and s.get("artifact") not in ("tasks", "graded"):
                problems.append(f"{sid}: an rl set says artifact tasks or graded")
    outs = [s.get("output") for s in plan["sets"] if s.get("output") and s.get("stage") != "sft"]
    for o in sorted({o for o in outs if outs.count(o) > 1}):
        problems.append(f"output {o} is named by more than one set (aliased outputs)")
    if not isinstance(plan.get("frozen_at"), (int, float)):
        problems.append("the plan has no frozen_at (an artifact must be newer than the plan that selected it)")
    if problems:
        raise PlanRefused("; ".join(problems))
    return ids


def sft_result(out_dir, sid):
    """(status, why) of one SFT set: COMPLETE only for a published, hash-verified, complete namespace."""
    cur = Path(out_dir) / sid / "CURRENT"
    try:
        c = json.loads(cur.read_text())
        folder = Path(out_dir) / sid / c["folder"]
        man = json.loads((folder / f"{sid}.PARTS.json").read_text())
        status = json.loads((folder / "RUN_STATUS.json").read_text())
    except (OSError, ValueError, KeyError):
        return "MISSING", "no published result (CURRENT, PARTS.json or RUN_STATUS.json is absent)"
    if not man.get("fingerprint") or man.get("fingerprint") != c.get("fingerprint"):
        return "INCOMPLETE", "CURRENT and PARTS.json do not carry the same non-empty fingerprint"
    if not status.get("complete"):
        return "INCOMPLETE", f"run status {status.get('status')}"
    for p in man["parts"]:
        f = folder / p["name"]
        h = hashlib.sha256()
        try:
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""):
                    h.update(b)
        except OSError:
            return "MISSING", f"part {p['name']} is not there"
        if h.hexdigest() != p["gz_sha256"]:
            return "CORRUPT", f"part {p['name']} does not match its receipt"
    return "COMPLETE", f"{len(man['parts'])} parts"


def d3_result(folder, shard_root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("era_d3_select", HERE.parents[1] / "02-data-b" / "pipeline" / "run" / "d3_select.py")
    d3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d3)
    if not shard_root:
        return "MISSING", "the plan names no shard_root for this D3 selection"
    try:
        m = d3.verify(folder, shard_root)
    except SystemExit as e:
        return "INCOMPLETE", f"selection does not verify: {e}"
    return "COMPLETE", f"{m['selection']['rows']} documents, {len(m['shards'])} shards"


def reconcile(plan, out_dir, other_dir=None, evidence=None):
    res = {}
    for s in plan["sets"]:
        if s["stage"] == "sft":
            res[s["id"]] = sft_result(out_dir, s["id"])
        elif s["stage"] == "d3":   # D3 selection: complete only when its published manifest verifies against the fetched shards (d3_select.py verify)
            res[s["id"]] = d3_result(Path(other_dir or out_dir) / s["output"], s.get("shard_root"))
        else:
            import post_validate
            status, why, ev = post_validate.validate(s, Path(other_dir or out_dir) / s["output"], plan)
            res[s["id"]] = (status, why)
            if evidence is not None and ev:
                evidence[s["id"]] = ev
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--plan", required=True)
    c.add_argument("--revisions", required=True)
    r = sub.add_parser("reconcile")
    r.add_argument("--plan", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--rl-dir")
    r.add_argument("--out")
    r.add_argument("--receipt")
    lm = sub.add_parser("limits")
    lm.add_argument("--plan", required=True)
    lm.add_argument("--key", required=True, choices=LIMITS)
    a = ap.parse_args(argv)
    try:
        plan = load(a.plan)
        if a.cmd == "limits":
            print(plan["limits"][a.key])
            return 0
        if a.cmd == "check":
            for i in check(plan, a.revisions):
                print(i)
            return 0
        ev = {}
        res = reconcile(plan, a.out_dir, a.rl_dir, ev)
        bad = {k: v for k, v in res.items() if v[0] != "COMPLETE"}
        out = {"run_id": plan.get("run_id"), "sets": {k: {"status": v[0], "why": v[1]} for k, v in res.items()}, "excluded": plan.get("excluded", {}), "complete": not bad}
        if a.out:
            Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        if a.receipt:
            body = {"schema": "era-post-receipt/1", "run_id": plan.get("run_id"), "plan_sha256": hashlib.sha256(Path(a.plan).read_bytes()).hexdigest(),
                    "sets": {k: {"status": v[0], "evidence": ev.get(k)} for k, v in sorted(res.items())}, "complete": not bad}
            body["digest"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            Path(a.receipt).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
        for k, v in bad.items():
            print(f"NOT_COMPLETE {k}: {v[0]} ({v[1]})")
        print("POST_RECONCILE", "COMPLETE" if not bad else "INCOMPLETE", f"{len(res) - len(bad)} of {len(res)}")
        return 0 if not bad else 1
    except (PlanRefused, OSError, ValueError, KeyError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
