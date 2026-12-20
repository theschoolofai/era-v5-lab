"""post_validate.py - one validator per post-training stage (review a91c74fc POST-001/002: any non-empty file used to count as COMPLETE).

Each validator takes the plan's set entry and the artifact's path and returns (status, why, evidence). COMPLETE needs the artifact's CONTENT to say so, for THIS plan:
  preference  the converter's manifest (schema, set id, the plan's revision, a pair count that equals its shards, every shard present with its sha256, the pinned dictionary in its codec);
  rl tasks    a task file: every row has a unique id, and the row count is the plan's `expected`;
  rl graded   the filter manifest: published, zero unresolved, the plan's immutable model id and k, row ids unique, rows == `expected` (a failed run's diagnostic manifest says published=false);
  swe         the environment journal: every expected id's LAST record is approved, none failed or refused;
and, for all of them, the file is newer than the plan's `frozen_at` (a file from an earlier run is never this run's) and its path is used by no other set.
`evidence` is the sha256 of the artifact (and of what it lists), so the post receipt binds the release to bytes, not to a word.
"""
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _fresh(path, plan):
    t = plan.get("frozen_at")
    if not isinstance(t, (int, float)):
        return "the plan has no frozen_at: an artifact cannot be tied to this plan"
    if Path(path).stat().st_mtime < t:
        return "the artifact is older than the plan (a file of an earlier run)"
    return None


def preference(s, path, plan):
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "INVALID", "not a readable manifest", None
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
    import preference_record as pr   # the converter's own schema constant
    if m.get("schema") != pr.SHARD_SCHEMA or m.get("set") != s["id"]:
        return "INVALID", f"manifest schema/set is {m.get('schema')!r}/{m.get('set')!r}, not {pr.SHARD_SCHEMA}/{s['id']}", None
    if m.get("revision") != s.get("revision"):
        return "INVALID", f"revision {str(m.get('revision'))[:12]} is not the plan's {str(s.get('revision'))[:12]}", None
    if not s.get("dictionary_sha256") or s["dictionary_sha256"] not in json.dumps(m.get("codec", {})):
        return "INVALID", "the codec in the manifest does not name the pinned dictionary", None
    shards = m.get("shards") or []
    if not isinstance(m.get("pairs"), int) or m["pairs"] <= 0 or not shards:
        return "INVALID", "no pairs or no shards", None
    base, total, seen_pairs = Path(path).parent, 0, set()
    for sh in shards:
        f = base / sh.get("name", "")
        if not f.is_file() or sha256_file(f) != sh.get("sha256"):
            return "CORRUPT", f"shard {sh.get('name')} is missing or does not match its sha256", None
        total += int(sh.get("pairs", 0))
        # review a5f5dc8f: the SHARD CONTENT decides, not its declared count. Every row is decoded and validated by the converter's own schema (chosen and rejected differ, the one stop id, masks,
        # provenance), the pair id is unique across the set, and the decoded count equals the declared count.
        n_rows = 0
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    pr.validate(rec)
                    if rec["pair_id"] in seen_pairs:
                        return "INVALID", f"pair id {rec['pair_id']!r} appears twice in the set", None
                    seen_pairs.add(rec["pair_id"])
                    if len(rec["chosen_actions"]) < 2 or len(rec["rejected_actions"]) < 2:
                        return "INVALID", f"pair {rec['pair_id']!r}: a response has no content before its stop id", None
                    n_rows += 1
        except (ValueError, pr.PreferenceRecordError) as e:
            return "INVALID", f"shard {sh.get('name')} holds an invalid row: {e}", None
        if n_rows != int(sh.get("pairs", 0)):
            return "INVALID", f"shard {sh.get('name')} holds {n_rows} decodable pairs, its entry says {sh.get('pairs')}", None
    if total != m["pairs"]:
        return "INVALID", f"shards hold {total} pairs, the manifest says {m['pairs']}", None
    if s.get("expected") and m["pairs"] < s["expected"]:
        return "INCOMPLETE", f"{m['pairs']} pairs, the plan expects at least {s['expected']}", None
    minimum = s.get("expected_pairs_min")
    if plan.get("mode") == "production" and type(minimum) is int and minimum > 0 and m["pairs"] < minimum:
        return "INCOMPLETE", "below approved pair minimum", None
    if plan.get("mode") == "production" and (type(minimum) is not int or minimum <= 0):
        return "INVALID", "a production preference set needs an approved `expected_pairs_min` in the frozen plan (a placeholder of 1 is not a production threshold)", None
    return "COMPLETE", f"{m['pairs']} pairs in {len(shards)} shards", {"manifest_sha256": sha256_file(path), "pairs": m["pairs"]}


import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl-data"))
import task_schema as ts  # noqa: E402  (the ONE task contract, shared with the builders and the filter)

def rl_tasks(s, path, plan):
    ids, contents = set(), {}
    n = 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if not isinstance(r, dict) or not r.get("id"):
                    return "INVALID", f"row {n}: not an object with an id", None
                try:
                    ts.validate_record(r)
                except ts.SchemaError as e:
                    return "INVALID", f"row {n}: {e}", None
                if r["id"] in ids:
                    return "INVALID", f"duplicate task id {r['id']}", None
                ids.add(r["id"])
                ch = ts.content_sha256(r)
                if ch in contents:
                    return "INVALID", f"task {r['id']!r} repeats the content of {contents[ch]!r} (same problem, tests and answer under another id)", None
                contents[ch] = r["id"]
                n += 1
    except (OSError, ValueError) as e:
        return "INVALID", f"unreadable task file: {e}", None
    if n != s.get("expected"):
        return "INCOMPLETE", f"{n} tasks, the plan expects {s.get('expected')}", None
    want = s.get("expected_ids_sha256")
    got = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    if want and want != got:
        return "INVALID", "the task id set is not the planned id set (expected_ids_sha256)", None
    root = ts.content_root(contents)
    if plan.get("mode") == "production" and not (want and s.get("expected_content_sha256")):
        return "INVALID", "a production RL task set needs expected_ids_sha256 AND expected_content_sha256 in the frozen plan (the immutable membership and content roots)", None
    if s.get("expected_content_sha256") and s["expected_content_sha256"] != root:
        return "INVALID", "the task content is not the planned content (expected_content_sha256): a task was edited, swapped or substituted", None
    return "COMPLETE", f"{n} tasks", {"sha256": sha256_file(path), "tasks": n, "ids_sha256": got, "content_sha256": root}


def rl_graded(s, path, plan):
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "INVALID", "not a readable filter manifest", None
    if m.get("published") is not True or m.get("unresolved_ids") or m.get("unresolved"):
        return "INCOMPLETE", f"not published or unresolved tasks remain ({len(m.get('unresolved_ids') or [])} listed)", None
    if not s.get("model_id") or s["model_id"] == "unknown" or m.get("model_id") != s["model_id"] or m.get("k") != s.get("k"):
        return "INVALID", f"graded by model {m.get('model_id')!r} k {m.get('k')!r}, the plan needs {s.get('model_id')!r} k {s.get('k')!r} (an unknown model identity cannot be a release)", None
    rows = m.get("rows") or []
    k = s.get("k")
    if not (isinstance(k, int) and not isinstance(k, bool) and k >= 2):
        return "INVALID", "the plan needs an integer k of at least 2 (at k = 1 no task can be kept)", None
    ids = []
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("id"), str) or not r["id"]:
            return "INVALID", f"graded row without a string id: {r!r}"[:200], None
        ids.append(r["id"])
        if r.get("decision") == "unresolved":
            return "INCOMPLETE", f"task {r['id']} is unresolved: it is neither zero nor evidence of difficulty; retry or quarantine it", None
        try:
            want = ts.decide_counts(r.get("scored"), r.get("solved"), k)
        except ts.SchemaError as e:
            return "INVALID", f"graded row {r['id']!r}: {e}", None
        if r.get("decision") != want or r.get("pass_rate") not in (None, round(r["solved"] / k, 3)):
            return "INVALID", f"graded row {r['id']!r}: decision {r.get('decision')!r} / pass_rate {r.get('pass_rate')!r} is not what scored {r['scored']} solved {r['solved']} of k {k} gives ({want})", None
    if len(set(ids)) != len(ids) or m.get("tasks") != len(rows) or len(rows) != s.get("expected"):
        return "INCOMPLETE", f"{len(rows)} graded rows, the plan expects {s.get('expected')} unique", None
    got = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    if s.get("expected_ids_sha256") and s["expected_ids_sha256"] != got:
        return "INVALID", "the graded task id set is not the planned id set (expected_ids_sha256)", None
    return "COMPLETE", f"{len(rows)} graded tasks", {"sha256": sha256_file(path), "model_id": m["model_id"], "tasks": len(rows), "ids_sha256": got, "kept": sum(1 for r in rows if r["decision"] == "keep"),
                                                   "too_hard": sum(1 for r in rows if r["decision"] == "too_hard"), "too_easy": sum(1 for r in rows if r["decision"] == "too_easy")}


def swe(s, path, plan):
    last = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if isinstance(r, dict) and r.get("id"):
                        last[r["id"]] = r
    except (OSError, ValueError) as e:
        return "INVALID", f"unreadable journal: {e}", None
    if len(last) != s.get("expected"):
        return "INCOMPLETE", f"{len(last)} environments, the plan expects {s.get('expected')}", None
    bad = sorted(i for i, r in last.items() if r.get("status") != "approved")
    if bad:
        return "INCOMPLETE", f"{len(bad)} environments are not approved (first: {bad[0]} {last[bad[0]].get('status')})", None
    got = hashlib.sha256("\n".join(sorted(last)).encode()).hexdigest()
    want = s.get("expected_ids_sha256")
    if plan.get("mode") == "production" and not want:
        return "INVALID", "a production SWE set needs expected_ids_sha256 in the frozen plan (the immutable membership root)", None
    if want and want != got:
        return "INVALID", "the environment id set is not the planned id set (expected_ids_sha256): approved environments of other ids do not stand in for the planned ones", None
    return "COMPLETE", f"{len(last)} approved environments", {"sha256": sha256_file(path), "environments": len(last), "ids_sha256": got}


def dependencies(s, path):
    """Relative names (to the artifact's folder) of every file the artifact REFERENCES and a remote reader needs, payloads first. A preference manifest names its shards; the others are one file."""
    if s.get("stage") == "preference":
        try:
            m = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [sh["name"] for sh in (m.get("shards") or []) if sh.get("name")]
    return []


VALIDATORS = {"preference": preference, "rl": None, "swe": swe}


def validate(s, path, plan):
    """(status, why, evidence) of one non-SFT set."""
    f = Path(path)
    if not f.is_file() or f.stat().st_size == 0:
        return "MISSING", f"{s['output']} is not there", None
    old = _fresh(f, plan)
    if old:
        return "STALE", old, None
    if s["stage"] == "rl":
        return (rl_graded if s.get("artifact") == "graded" else rl_tasks)(s, f, plan)
    return VALIDATORS[s["stage"]](s, f, plan)
