"""Where a streamed part's upload is in a store (stream_v1.py, #1604): the done marker names it, the folder listing does not.

stream_v1.py publishes a part's objects under out/<part id>/<attempt>/<file> (attempt = 12 hex of the run id, "-", the part's
attempt number). A worker that lost its claim may have left its own attempt's objects there: orphans, referenced by no done
marker. Every reader of a synced store takes the folder from done/<part id>.json (its `outputs`' keys) and reads only that
folder, so an orphan is never read, counted, hashed or stamped. A marker whose keys are directly under out/<part id>/ is the
legacy layout (a store written before #1604): that folder, as before.
"""
import json
import re
from pathlib import Path

ATTEMPT_DIR = re.compile(r"[0-9a-f]{12}-\d{3}")


def committed_prefix(pid, outputs):
    """(prefix, layout, problems) of the upload a done marker commits to, from the keys of its `outputs`. layout "attempt":
    every key is out/<pid>/<attempt>/<file> of ONE attempt; layout "legacy": every key is out/<pid>/<file>. Keys of two
    layouts or two attempts, or a key outside out/<pid>/, are problems and give no prefix (None, None)."""
    prefixes, problems = set(), []
    for o in outputs or []:
        key = o.get("key") if isinstance(o, dict) else None
        m = re.fullmatch(rf"out/{re.escape(pid)}/({ATTEMPT_DIR.pattern})/.+", key) if isinstance(key, str) else None
        if m:
            prefixes.add(f"out/{pid}/{m.group(1)}")
        elif isinstance(key, str) and key.startswith(f"out/{pid}/"):
            prefixes.add(f"out/{pid}")
        else:
            problems.append(f"{pid}: the done marker lists {key!r}, which is not an object of out/{pid}/")
    if len(prefixes) > 1:
        problems.append(f"{pid}: the done marker's outputs are under more than one prefix: {sorted(prefixes)}")
    if len(prefixes) != 1:
        return None, None, problems
    prefix = next(iter(prefixes))
    return prefix, ("legacy" if prefix == f"out/{pid}" else "attempt"), problems


def upload_dir(store, pid):
    """(folder, layout, problems): the part's committed upload folder in the synced store, from done/<pid>.json. Without a
    readable marker or outputs the folder is the legacy out/<pid>/ (the caller reports what is missing)."""
    store = Path(store)
    try:
        outputs = json.loads((store / "done" / f"{pid}.json").read_text(encoding="utf-8")).get("outputs")
    except (OSError, ValueError, AttributeError):
        outputs = None
    prefix, layout, problems = committed_prefix(pid, outputs)
    return store / (prefix or f"out/{pid}"), layout, problems


def is_store(folder):
    """True for the root of a synced store: it has done/ with at least one done marker (V2-LD-004)."""
    d = Path(folder) / "done"
    return d.is_dir() and any(d.glob("*.json"))


def committed_roots(store):
    """(roots, problems): the committed upload folder of every done part of a synced store, sorted. problems are the done markers'
    keys that name no single folder, and committed folders that are not in the store (an incomplete sync)."""
    store = Path(store)
    roots, problems = [], []
    for marker in sorted((store / "done").glob("*.json")):
        folder, _, p = upload_dir(store, marker.stem)
        problems += p
        if not folder.is_dir():
            problems.append(f"{marker.stem}: the committed folder {folder.relative_to(store)} is not in the store")
        else:
            roots.append(folder)
    return sorted(set(roots)), problems


def committed_catalog_sha256(store):
    """sha256 of the committed catalog of a synced store: one canonical JSON line per output object of every done marker (part, key,
    bytes, sha256), sorted. The loader and the token ledger both print it, so a number can be traced to the same set of objects."""
    import hashlib
    lines = []
    for marker in sorted((Path(store) / "done").glob("*.json")):
        try:
            outs = json.loads(marker.read_text(encoding="utf-8")).get("outputs") or []
        except (OSError, ValueError, AttributeError):
            outs = []
        for o in outs:
            lines.append(json.dumps({"part": marker.stem, "key": o.get("key"), "bytes": o.get("bytes"), "sha256": o.get("sha256")},
                                    sort_keys=True, separators=(",", ":")))
    return hashlib.sha256(("\n".join(sorted(lines)) + "\n").encode()).hexdigest()


def attempt_folders(folder, limit=5):
    """Attempt folders (out/<part>/<attempt>/) found directly in a raw, unsynced `out/` tree, with or without the leading out/: folders
    no done marker has chosen between. [] for a committed folder or an ordinary shard folder."""
    folder = Path(folder)
    found = []
    for base in (folder / "out", folder):
        if not base.is_dir():
            continue
        for part in sorted(p for p in base.iterdir() if p.is_dir()):
            found += [a for a in sorted(part.iterdir()) if a.is_dir() and ATTEMPT_DIR.fullmatch(a.name)]
        if found:
            break
    return found[:limit] if limit else found
