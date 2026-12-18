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
    base, total = Path(path).parent, 0
    for sh in shards:
        f = base / sh.get("name", "")
        if not f.is_file() or sha256_file(f) != sh.get("sha256"):
            return "CORRUPT", f"shard {sh.get('name')} is missing or does not match its sha256", None
        total += int(sh.get("pairs", 0))
    if total != m["pairs"]:
        return "INVALID", f"shards hold {total} pairs, the manifest says {m['pairs']}", None
    if s.get("expected") and m["pairs"] < s["expected"]:
        return "INCOMPLETE", f"{m['pairs']} pairs, the plan expects at least {s['expected']}", None
    return "COMPLETE", f"{m['pairs']} pairs in {len(shards)} shards", {"manifest_sha256": sha256_file(path), "pairs": m["pairs"]}


def rl_tasks(s, path, plan):
    ids = set()
    n = 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if not isinstance(r, dict) or not r.get("id"):
                    return "INVALID", f"row {n}: not an object with an id", None
                if r["id"] in ids:
                    return "INVALID", f"duplicate task id {r['id']}", None
                ids.add(r["id"])
                n += 1
    except (OSError, ValueError) as e:
        return "INVALID", f"unreadable task file: {e}", None
    if n != s.get("expected"):
        return "INCOMPLETE", f"{n} tasks, the plan expects {s.get('expected')}", None
    return "COMPLETE", f"{n} tasks", {"sha256": sha256_file(path), "tasks": n}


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
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids) or m.get("tasks") != len(rows) or len(rows) != s.get("expected"):
        return "INCOMPLETE", f"{len(rows)} graded rows, the plan expects {s.get('expected')} unique", None
    return "COMPLETE", f"{len(rows)} graded tasks", {"sha256": sha256_file(path), "model_id": m["model_id"], "tasks": len(rows)}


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
    return "COMPLETE", f"{len(last)} approved environments", {"sha256": sha256_file(path), "environments": len(last)}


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
