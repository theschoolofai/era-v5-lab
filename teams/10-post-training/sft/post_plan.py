"""post_plan.py - ONE frozen plan for the post-training data, checked before work starts and reconciled when it ends (review POST-001, POST-002, POST-005, G1/G5).

The plan names every selected set with its stage (sft, preference, rl, swe, d3, shard), the limits the whole run uses, and the sets that are excluded on purpose. A registered adapter that is not
in the plan is not part of the run; a set in the plan that is unknown, unpinned, refused by the licence gate, repeated or unsupported stops the run BEFORE any conversion.

  post_plan.py check     --plan P --revisions R              exit 0 only when every selected set is runnable; prints the sets, one per line, newline-terminated (the last line too)
  post_plan.py reconcile --plan P --out-dir D [--rl-dir X] [--receipt POST_RECEIPT.json]   exit 0 only when every required set has a COMPLETE result that its stage's validator
                         (post_validate.py) accepts from the CONTENT of the artifact; --receipt writes era-post-receipt/1 (digest over the plan and every artifact's evidence)
  post_plan.py limits    --plan P --key budget_gb            print one limit (so the launcher reads the plan, never its own defaults)

Plan file (JSON):
  {"schema": "era-post-plan/1", "run_id": "...", "limits": {"budget_gb": 30, "global_budget_gb": 800, "max_hub_gb": 60, "threads": 4, "roll_mb": 400},
   "sets": [{"id": "sft-code-commitpackft", "stage": "sft"}, {"id": "pref-ultrafeedback", "stage": "preference", "output": "pref/ultrafeedback/manifest.json"},
            {"id": "rl-math-big-math-verified", "stage": "rl", "artifact": "tasks", "expected": 1234, "output": "rl/rl-math-big-math-verified.tasks.jsonl"}],
   "frozen_at": 1766000000}
Every non-SFT set needs `output` (used by no other set) and `expected`; a preference set also `revision` (40 hex) and `dictionary_sha256`; a graded rl set (`"artifact": "graded"`) also `model_id` and `k`.
   "excluded": {"sft-x": "licence row refused"}}
A `shard` set is a cut of trainer shards: `output` is the cutter's `release.manifest` (sft/post_shard_cut.py), `expected` the fewest documents, `dictionary_sha256`, `tokenizer_sha256`, `vocab_size` (and
optionally `encoder_sha256`) the pins its shards must carry: the release's own pins are checked against these, never trusted for the check. `from_sets` names the SFT sets
the cut is made from: the release's `inputs` must be exactly the published parts of those sets (by sha256), and each of those sets must itself be COMPLETE. It is COMPLETE only when every shard of the release opens with all of post_shard's checks (hashes, headers, mask
binding, ids inside the vocabulary) under those pins and the counts reconcile (post_validate.shard_release).
A shard set may state `split` (`train` or `validation`; a production check requires it): every shard of the cut must carry it, and `reconcile` marks a train cut and a validation cut that share a document id or a source content hash INVALID (split_overlaps).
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


def check(plan, revisions_path, convert=None, mode=None):
    """Raise PlanRefused with every problem; return the selected set ids in plan order. `mode="production"` also requires the encoder pin of every shard set."""
    if convert is None:
        import convert as convert
    ids = [s.get("id") for s in plan["sets"]]
    problems = []
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        problems.append(f"set ids repeated: {dup}")
    pins = json.loads(Path(revisions_path).read_text(encoding="utf-8")).get("datasets", {})
    want_rev = plan.get("revisions_sha256")
    got_rev = hashlib.sha256(Path(revisions_path).read_bytes()).hexdigest()
    if not (isinstance(want_rev, str) and len(want_rev) == 64):
        problems.append("the plan has no revisions_sha256: the pin file it converts from is not frozen, a hand edit could change which pins are converted")
    elif want_rev != got_rev:
        problems.append(f"the revisions file is not the one the plan froze (plan {str(want_rev)[:12]}, file {got_rev[:12]}): a different valid pin would change what is converted")
    sft_ids = {s.get("id") for s in plan["sets"] if s.get("stage") == "sft"}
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
            if stage == "shard" and mode == "production" and s.get("encoder_sha256") is None:
                problems.append(f"{sid}: a production check needs the 64-hex encoder_sha256 of the shard set (the trainer's encoder pin), else the shards' encoder is not compared")
            if stage == "shard" and s.get("split") is not None and s["split"] not in ("train", "validation"):
                problems.append(f"{sid}: the split of a shard set is `train` or `validation` when stated (not {s['split']!r})")
            if stage == "shard" and mode == "production" and s.get("split") not in ("train", "validation"):
                problems.append(f"{sid}: a production check needs the split of the shard set (`train` or `validation`): the trainer reads a folder as one role and the cut is bound to it")
            if stage == "shard" and s.get("role", "sft") != "sft":
                problems.append(f"{sid}: the shard stage cuts SFT trainer shards, so its role is `sft` (not {s.get('role')!r})")
            if stage == "shard" and not re.fullmatch(r"[0-9a-f]{64}", s.get("tokenizer_sha256") or ""):
                problems.append(f"{sid}: a shard set needs the 64-hex tokenizer_sha256 its shards must carry (the sha256 of the dictionary's tokenizer_p1536.json)")
            if stage == "shard":
                src = s.get("from_sets")
                if not isinstance(src, list) or not src or not all(isinstance(x, str) for x in src) or len(set(src)) != len(src):
                    problems.append(f"{sid}: a shard set names the SFT sets it is cut from (`from_sets`, a non-empty list of distinct ids)")
                else:
                    problems.extend(f"{sid}: from_sets names {x!r}, which is not an sft set of this plan" for x in src if x not in sft_ids)
            if stage == "shard" and (not isinstance(s.get("vocab_size"), int) or isinstance(s.get("vocab_size"), bool) or s["vocab_size"] <= 0):
                problems.append(f"{sid}: a shard set needs the vocab_size its shards must carry (a positive integer)")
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


def receipt_digest(body):
    """The digest of a post receipt: over every field but itself. The release recomputes it."""
    return hashlib.sha256(json.dumps({k: v for k, v in body.items() if k != "digest"}, sort_keys=True).encode()).hexdigest()


def sft_result(out_dir, sid, evidence=None):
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
    if not man["parts"]:
        return "INCOMPLETE", "PARTS.json lists no part"
    if evidence is not None:
        evidence[sid] = {"fingerprint": man["fingerprint"], "parts": [[p["name"], p["gz_sha256"]] for p in man["parts"]],
                         "current_sha256": hashlib.sha256(cur.read_bytes()).hexdigest(),
                         "parts_manifest_sha256": hashlib.sha256((folder / f"{sid}.PARTS.json").read_bytes()).hexdigest(),
                         "run_status_sha256": hashlib.sha256((folder / "RUN_STATUS.json").read_bytes()).hexdigest()}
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


def shard_inputs(s, out_dir):
    """({sha256: {file, set, path}}, None) of every published part of the SFT sets a shard set is cut from, or (None, (status, why)) when one of those sets is not COMPLETE.
    The sets are read from out_dir by id, so `reconcile --only <shard set>` still binds the cut to them."""
    shas, ev = {}, {}
    for sid in s.get("from_sets") or []:
        status, why = sft_result(out_dir, sid, ev)
        if status != "COMPLETE":
            return None, ("INCOMPLETE", f"the SFT set {sid} that this cut is made from is {status}: {why}")
        folder = Path(out_dir) / sid / json.loads((Path(out_dir) / sid / "CURRENT").read_text())["folder"]
        for name, h in ev[sid]["parts"]:
            shas[h] = {"file": name, "set": sid, "path": str(folder / name)}      # the file name and the set each published hash belongs to: the release's inputs are bound to them
    return shas, None


def reconcile(plan, out_dir, other_dir=None, evidence=None, alone=False):
    res = {}
    import post_validate
    for s in plan["sets"]:
        try:                       # whatever a set's files do to the reader is a verdict about THAT set, never a stop for the others (Data A's re-review of #2382)
            if s["stage"] == "sft":
                res[s["id"]] = sft_result(out_dir, s["id"], evidence)
            elif s["stage"] == "shard":
                target = Path(other_dir or out_dir) / s["output"]
                shas, early = (None, None) if alone else shard_inputs(s, out_dir)      # alone: one published artifact re-opened without the SFT sets (see --alone)
                if early and target.is_file() and target.stat().st_size > 0:   # a release that is not there yet is MISSING, whatever the SFT sets are
                    res[s["id"]] = early
                    continue
                status, why, ev = post_validate.validate(s, target, plan, sft_inputs=shas, bind_inputs=not alone)
                res[s["id"]] = (status, why)
                if evidence is not None and ev:
                    evidence[s["id"]] = ev
            elif s["stage"] == "d3":   # D3 selection: complete only when its published manifest verifies against the fetched shards (d3_select.py verify)
                res[s["id"]] = d3_result(Path(other_dir or out_dir) / s["output"], s.get("shard_root"))
            else:
                status, why, ev = post_validate.validate(s, Path(other_dir or out_dir) / s["output"], plan)
                res[s["id"]] = (status, why)
                if evidence is not None and ev:
                    evidence[s["id"]] = ev
        except (OSError, *post_validate.MALFORMED) as e:
            res[s["id"]] = ("INVALID", f"the set cannot be checked ({type(e).__name__}: {str(e)[:120]})")
    try:
        overlaps = split_overlaps(plan, res, other_dir or out_dir)
    except (OSError, *post_validate.MALFORMED) as e:        # a cut that verified a moment ago cannot be read for the comparison: none of the cuts it could overlap is complete
        overlaps = {s["id"]: f"the documents of the cut cannot be read for the comparison between the splits ({type(e).__name__})"
                    for s in plan["sets"] if s["stage"] == "shard" and res.get(s["id"], ("",))[0] in ("COMPLETE", "INCOMPLETE")}
    for sid, why in overlaps.items():          # a train cut and a validation cut must not share a document (sft_g5 check_shards_disjoint)
        res[sid] = ("INVALID", why)
    return res


def split_overlaps(plan, res, base) -> dict:
    """{shard set id: reason} for every shard set whose documents (by id or by source content hash) are also in a shard set of the other split. The trainer refuses
    that overlap between the training and the evaluation shards, so neither cut is complete. Only cuts that verified (COMPLETE or INCOMPLETE) are read; a set that
    states no split is not compared (a rehearsal may leave it out; a production check requires it)."""
    import post_validate
    seen = {}
    for s in plan["sets"]:
        if s["stage"] != "shard" or s.get("split") not in ("train", "validation") or res.get(s["id"], ("",))[0] not in ("COMPLETE", "INCOMPLETE"):
            continue
        seen[s["id"]] = (s["split"], *post_validate.cut_documents(Path(base) / s["output"]))
    out = {}
    for a in seen:
        for b in seen:
            if a < b and seen[a][0] != seen[b][0]:
                ids, hashes = seen[a][1] & seen[b][1], seen[a][2] & seen[b][2]
                if ids or hashes:
                    def why(other, osplit, ids=ids, hashes=hashes):
                        return (f"{len(ids)} document id(s) and {len(hashes)} source content hash(es) are also in {other}, the {osplit} cut (the trainer refuses "
                                "an overlap between the training and the evaluation shards)")
                    out.setdefault(a, why(b, seen[b][0]))
                    out.setdefault(b, why(a, seen[a][0]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--plan", required=True)
    c.add_argument("--revisions", required=True)
    c.add_argument("--mode", choices=["production", "rehearsal"], default="rehearsal", help="production also requires the encoder_sha256 of every shard set")
    r = sub.add_parser("reconcile")
    r.add_argument("--plan", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--rl-dir")
    r.add_argument("--out")
    r.add_argument("--only", help="check just this set id (used before its artifact is published); writes no receipt")
    r.add_argument("--alone", action="store_true", help="with --only: re-open one published artifact on its own (the run script's check of the remote copy, where the other sets are absent): "
                   "a shard set is not tied to its SFT sets here. The receipt always is, so this is refused without --only and with --receipt")
    r.add_argument("--dictionary-dir", help="the pinned dictionary folder (its tokenizer_p1536.json is the plan's tokenizer_sha256): a production reconcile of a shard set names the marker ids from it")
    r.add_argument("--receipt")
    r.add_argument("--mode", choices=["production", "rehearsal"], default="rehearsal", help="production only with a verified remote publication of every SFT set (--publication)")
    r.add_argument("--publication", help="TSV from the wrapper: set<TAB>remote prefix<TAB>verified (1 or 0)[<TAB>sha256 of the artifact read back]")
    fl = sub.add_parser("files", help="print the files to publish for one set, one relative name per line: referenced payloads first, the artifact itself LAST")
    fl.add_argument("--plan", required=True)
    fl.add_argument("--rl-dir", required=True)
    fl.add_argument("--set", required=True)
    lm = sub.add_parser("limits")
    lm.add_argument("--plan", required=True)
    lm.add_argument("--key", required=True, choices=LIMITS)
    a = ap.parse_args(argv)
    try:
        plan = load(a.plan)
        if getattr(a, "mode", None) == "production" and (plan.get("production_ready") is not True or plan.get("production_blockers")):
            raise SystemExit("POST_TRAINING_REFUSED: unresolved production blockers")
        if a.cmd == "limits":
            print(plan["limits"][a.key])
            return 0
        if a.cmd == "files":
            import post_validate
            plan = json.loads(Path(a.plan).read_text())
            st = next((x for x in plan["sets"] if x["id"] == a.set), None)
            if st is None:
                raise SystemExit(f"POST_TRAINING_REFUSED: {a.set!r} is not a set of the plan")
            art = Path(a.rl_dir) / st["output"]
            for name in post_validate.dependencies(st, art) + [art.name]:
                print(name)
            return 0
        if a.cmd == "check":
            for i in check(plan, a.revisions, mode=a.mode):
                print(i)
            return 0
        ev = {}
        if a.alone and (not a.only or a.receipt):
            raise SystemExit("POST_TRAINING_REFUSED: --alone re-opens one set (--only) and writes no receipt: a receipt binds every set to the others")
        if a.only:
            if a.receipt:
                raise SystemExit("POST_TRAINING_REFUSED: --only writes no receipt (a receipt must cover every set of the plan)")
            plan = dict(plan, sets=[x for x in plan["sets"] if x["id"] == a.only])
            if not plan["sets"]:
                raise SystemExit(f"POST_TRAINING_REFUSED: --only {a.only!r} is not a set of the plan (nothing would be checked)")
        plan = dict(plan, mode=a.mode, dictionary_dir=a.dictionary_dir)                       # the validators know whether this is a production reconcile (it needs approved thresholds and immutable roots)
        res = reconcile(plan, a.out_dir, a.rl_dir, ev, alone=a.alone)
        bad = {k: v for k, v in res.items() if v[0] != "COMPLETE"}
        out = {"run_id": plan.get("run_id"), "sets": {k: {"status": v[0], "why": v[1]} for k, v in res.items()}, "excluded": plan.get("excluded", {}), "complete": not bad}
        if a.out:
            Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        gaps = []
        if a.receipt:
            pub = {}
            if a.publication and Path(a.publication).is_file():
                for line in Path(a.publication).read_text().splitlines():
                    f = (line.split("\t") + [""] * 6)[:6]
                    if f[0]:
                        pub[f[0]] = {"remote": f[1], "verified": f[2] == "1", "artifact_sha256": f[3] or None}
                        if f[4] or f[5]:                     # an SFT generation: the parts manifest (field 4), the run status and the pointer, each as read back
                            pub[f[0]].update(run_status_sha256=f[4] or None, current_sha256=f[5] or None)
            pub_ids = [s["id"] for s in plan["sets"] if s["stage"] != "d3"]       # every selected stage is published; D3 is verified at the global release
            gaps = [k for k in res if res[k][0] == "COMPLETE" and not ev.get(k)]                                   # a complete set must carry evidence
            if a.mode == "production":
                gaps += [f"{k}: not published and read back" for k in pub_ids if not (pub.get(k) or {}).get("verified")]
                stage_of = {x["id"]: x["stage"] for x in plan["sets"]}
                bound = {"shard": {"artifact_sha256": "release_sha256"}, "preference": {"artifact_sha256": "manifest_sha256"}, "rl": {"artifact_sha256": "sha256"},
                         "swe": {"artifact_sha256": "sha256"}, "sft": {"artifact_sha256": "parts_manifest_sha256", "run_status_sha256": "run_status_sha256", "current_sha256": "current_sha256"}}
                for k in pub_ids:       # every published stage: the verified remote copy read back is the artifact this reconcile validated (the wrapper writes the sha256 of what it read back)
                    if res[k][0] == "COMPLETE" and (ev.get(k) or {}) and (pub.get(k) or {}).get("verified"):
                        for pub_key, ev_key in bound.get(stage_of[k], {}).items():
                            have, want = pub[k].get(pub_key), ev[k].get(ev_key)
                            if have != want:
                                gaps.append(f"{k}: the published copy read back ({pub_key}) is {have or 'not bound to a digest'}, not the one reconciled ({want})")
            body = {"schema": "era-post-receipt/1", "mode": a.mode, "run_id": plan.get("run_id"), "plan_sha256": hashlib.sha256(Path(a.plan).read_bytes()).hexdigest(),
                    "sets": {k: {"status": v[0], "stage": next(x["stage"] for x in plan["sets"] if x["id"] == k), "evidence": ev.get(k), "publication": pub.get(k)} for k, v in sorted(res.items())}, "gaps": gaps, "complete": not bad and not gaps}
            body["digest"] = receipt_digest(body)
            Path(a.receipt).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
        for k, v in bad.items():
            print(f"NOT_COMPLETE {k}: {v[0]} ({v[1]})")
        print("POST_RECONCILE", "COMPLETE" if not bad else "INCOMPLETE", f"{len(res) - len(bad)} of {len(res)}")
        for g in gaps:
            print(f"RECEIPT_GAP {g}")
        return 0 if not bad and not gaps else 1
    except (PlanRefused, OSError, ValueError, KeyError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
