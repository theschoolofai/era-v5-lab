"""Re-score the records of one R1 records file with Team 10's resolver and checkers at the manifest's commit.

usage: rescore.py TREE RECORDS.jsonl SRC_DIR [--exec]
  TREE = a checkout holding teams/10-post-training at that commit; SRC_DIR = the pinned source files, one folder per
  source key; --exec runs the code checker (Docker). Prints one JSON line per checker, then one line that counts the
  file's records: all, ran, and not run by effort label (a record that did not run has no completion to score).
"""
import hashlib
import json
import sys
from pathlib import Path

REASON_CHARS = 40  # the reasons map is keyed by the start of each reason


def rescore(records: list[dict], manifest_sha256: str, prompts: dict, fns: dict, why: dict, name: str) -> list[dict]:
    """One result per checker over the records that ran, in order of first use.

    prompts: {slot: prompt with .checker, .task, .task_id}; fns: {checker: score function or None};
    why: {checker: the reason its function is None}. A record is "same" when the recomputed success and reason both
    equal the stored ones.
    """
    by: dict[str, dict] = {}
    for r in records:
        if not r.get("ran"):
            continue
        p = prompts[r["slot"]]
        o = by.setdefault(p.checker, {"file": name, "manifest": manifest_sha256[:8], "checker": p.checker,
                                      "ran": 0, "checked": 0, "same": 0, "different": [], "not_checked": [],
                                      "stored_correct": 0, "recomputed_correct": 0, "completion_hash_bad": 0,
                                      "skipped": None, "reasons": {}})
        assert r["manifest_sha256"] == manifest_sha256 and p.task_id == r["task_id"]
        o["ran"] += 1
        if hashlib.sha256(r["completion"].encode("utf-8")).hexdigest() != r["completion_sha256"]:
            o["completion_hash_bad"] += 1
        fn = fns.get(p.checker)
        if fn is None:
            o["skipped"] = why.get(p.checker)
            continue
        got = fn(p.task, r["completion"])
        me = {"success": int(got["reward"]), "reason": got.get("reason")}
        theirs = {k: r["functional"].get(k) for k in ("success", "reason")}
        row = {"slot": r["slot"], "label": r["requested_effort"], "stored": theirs, "mine": me}
        if theirs["success"] is None:
            o["not_checked"].append(row)
            continue
        o["checked"] += 1
        o["stored_correct"] += theirs["success"]
        o["recomputed_correct"] += me["success"]
        key = str(me["reason"])[:REASON_CHARS]
        o["reasons"][key] = o["reasons"].get(key, 0) + 1
        if me == theirs:
            o["same"] += 1
        else:
            o["different"].append(row)
    return list(by.values())


def record_counts(records: list[dict], name: str) -> dict:
    """The file's records: all, ran, and not run by effort label."""
    not_run: dict[str, int] = {}
    for r in records:
        if not r.get("ran"):
            not_run[r["requested_effort"]] = not_run.get(r["requested_effort"], 0) + 1
    return {"file": name, "records": len(records), "ran": sum(1 for r in records if r.get("ran")), "not_run": not_run}


def main(argv: list[str]) -> int:
    tree, records_path, src = Path(argv[0]), Path(argv[1]), Path(argv[2])
    execute = "--exec" in argv[3:]
    team = tree / "teams" / "10-post-training"
    sys.path.insert(0, str(team / "eval"))
    import effort_suite as es  # noqa: PLC0415  (Team 10's module at that commit)

    manifest = json.loads((team / "eval" / "effort_manifest_v3_proposed.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fns, why, last_boxed = es.load_checkers(team / "rl-data", execute)
    slots = sorted({r["slot"] for r in records if r.get("ran")})
    source_dirs = {k: src / k for k in manifest["sources"] if k != "g10_indic"}
    prompts = es.resolve_prompts(manifest, source_dirs, last_boxed=last_boxed, slots=slots)  # file, text, key hashes
    name = str(records_path).split("r1_benchmark_20261203/")[-1]
    for o in rescore(records, manifest["manifest_sha256"], prompts, fns, why, name):
        print(json.dumps(o, ensure_ascii=False))
    print(json.dumps(record_counts(records, name)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
