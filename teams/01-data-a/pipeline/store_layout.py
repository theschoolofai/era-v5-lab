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
