#!/usr/bin/env python3
"""frozen_store_view.py - a training run reads a fixed set of committed parts while the stream goes on committing more.

WHY. Training starts while the streamed run (02-data-b/pipeline/stream_v1.py) is still committing parts to the store. The mixture loader
(06-performance/dataio/mixture) reads every committed part of the store it is pointed at, fixes that shard list (`manifest`) and its
catalog in its state, and refuses a resume on another shard set ("state manifest ... is not this loader's shard list"). So a loader pointed
at the live synced store cannot resume after a crash once more parts have committed: the restart is refused.

WHAT. `freeze` makes a view of the store at one moment: a folder with
  done/<part>.json   byte-for-byte copies of the store's done markers at that moment (only these parts are in the view)
  out                a symlink to the store's out/ (nothing is copied; committed attempt folders are never overwritten, #1604)
  FROZEN.json        the store, the parts, the committed catalog sha256 of the view, and when it was made
The view is a synced store like any other (store_layout.is_store), so the loader and the token ledger read it with every check they apply to
the store itself: only the folders the markers name, every listed object at its size and sha256 (V2-LD-004, V3-LD-002). Parts that commit
after the freeze are not in the view, so the loader's shard list stays the same across crashes and restarts. Later parts join only by a new
view and a new loader configuration (as the drop list does): when and how is TSAI's and Team 6's decision.

`check` confirms that a view still reads as it did when it was made: its catalog sha256 is unchanged and every listed object is present at
its size and sha256 (for example after a sync of the store, or on another machine).

Usage (from the repository root, on the training machine, against the local sync of the store):
    python3 teams/01-data-a/pipeline/frozen_store_view.py freeze --store <synced store> --view <new folder>
    python3 teams/01-data-a/pipeline/frozen_store_view.py check --view <folder>
Then point the loader's shards.roots at the view folder, not at the store.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store_layout as sl  # noqa: E402

SCHEMA = "frozen-store-view-v1"


class ViewError(ValueError):
    """The store cannot be frozen as it is, or a view no longer reads as it did."""


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def freeze(store, view, now=None):
    """Make the view (a new folder, or an empty one) of the parts committed in `store` now. Returns the FROZEN.json record.
    Refuses (ViewError) a store whose markers or committed objects do not check, or a view folder that is not empty."""
    store, view = Path(store).resolve(), Path(view)
    if not sl.is_store(store):
        raise ViewError(f"{store} is not a synced store (no done/ markers)")
    if view.exists() and any(view.iterdir()):
        raise ViewError(f"{view} exists and is not empty: a view is made once, in a new folder")
    markers = sorted((store / "done").glob("*.json"))
    copies = {m.stem: m.read_bytes() for m in markers}       # one read per marker: what is checked is what is copied
    view.mkdir(parents=True, exist_ok=True)
    (view / "done").mkdir()
    for pid, data in copies.items():
        (view / "done" / f"{pid}.json").write_bytes(data)
    os.symlink(store / "out", view / "out", target_is_directory=True)
    try:
        sl.committed_manifests(view, sl.is_shard_manifest)    # every listed object present, sizes and sha256 as listed
        catalog = sl.committed_catalog_sha256(view)
    except sl.StoreLayoutError as e:
        raise ViewError(f"the store does not check, so no view was made usable: {e}") from e
    record = {"schema": SCHEMA, "store": str(store), "parts": sorted(copies), "part_count": len(copies),
              "catalog_sha256": catalog, "markers_sha256": {pid: _sha256(d) for pid, d in sorted(copies.items())},
              "frozen_at": (now or datetime.datetime.now(datetime.timezone.utc)).isoformat(timespec="seconds")}
    (view / "FROZEN.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def check(view):
    """[] when the view reads as it did when it was made, else the problems."""
    view = Path(view)
    try:
        record = json.loads((view / "FROZEN.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"{view}: FROZEN.json cannot be read ({type(e).__name__})"]
    if record.get("schema") != SCHEMA:
        return [f"{view}: FROZEN.json is not {SCHEMA}"]
    problems = []
    have = {m.stem: _sha256(m.read_bytes()) for m in sorted((view / "done").glob("*.json"))}
    if have != record.get("markers_sha256"):
        added = sorted(set(have) - set(record.get("markers_sha256", {})))
        gone = sorted(set(record.get("markers_sha256", {})) - set(have))
        changed = sorted(p for p in set(have) & set(record.get("markers_sha256", {})) if have[p] != record["markers_sha256"][p])
        problems.append(f"{view}: the view's done markers differ from the freeze (added {added[:3]}, gone {gone[:3]}, changed {changed[:3]})")
    try:
        sl.committed_manifests(view, sl.is_shard_manifest)
        catalog = sl.committed_catalog_sha256(view)
    except sl.StoreLayoutError as e:
        return problems + [f"{view}: {e}"]
    if catalog != record.get("catalog_sha256"):
        problems.append(f"{view}: catalog sha256 {catalog} differs from the freeze's {record.get('catalog_sha256')}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="make a view of the parts committed now")
    f.add_argument("--store", required=True)
    f.add_argument("--view", required=True)
    c = sub.add_parser("check", help="confirm a view still reads as it did when it was made")
    c.add_argument("--view", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        try:
            r = freeze(a.store, a.view)
        except ViewError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 2
        print(f"view {a.view}: {r['part_count']} parts, catalog_sha256 {r['catalog_sha256']}")
        print(f"point the loader's shards.roots at {Path(a.view).resolve()}")
        return 0
    problems = check(a.view)
    for p in problems:
        print(f"PROBLEM: {p}")
    print("view OK" if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
