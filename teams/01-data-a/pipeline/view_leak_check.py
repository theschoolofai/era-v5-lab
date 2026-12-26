#!/usr/bin/env python3
"""view_leak_check.py - the leak summary the trainer needs (--leak-check), for the train shards of a frozen store view.

WHY. With --mixture-config, train_week2.py refuses to start without --leak-check, and mainrun.sbatch holds such a job (#1866): a
leak_summary.json that covers the loader's own shards against the held-out file the run scores (heldout_v1), read with the
dictionary's byte table (mixture_source.check_leak_summary). Team 5's lab5/heldout_guard/heldout_leak_check.py writes it, but it takes
the shard folders on the command line and reads each folder's manifests only (not its subfolders). A frozen view
(frozen_store_view.py) holds one committed attempt folder per part, so a full run's list can pass the shell's limit on the length of a
command line. This first checks the view as frozen_store_view.py check does (its done markers are the ones the freeze recorded, every listed
object is present at its size and sha256, the store catalog is the frozen one), so a live store or a view changed after its freeze is
refused. It then lists the view's shard folders the way the loader does (store_layout.committed_manifests: only the shard manifests the
done markers list) and refuses a folder that holds any other shard manifest, because heldout_leak_check reads every manifest of the
folders it is given. heldout_leak_check picks its train shards by content, not by name (train_shards: every *.json with the manifest
fields and split train), so its own pick from those folders must then be exactly the view's committed train manifests: a JSON file
under another name that no done marker lists, or a committed manifest it would leave out, is refused. Only then does it run
heldout_leak_check in this process with that list. It writes nothing of its own:
leak_summary.json and leaks.csv in --out are heldout_leak_check's. Any earlier leak_summary.json and leaks.csv in --out are removed
before anything is checked, so a refused or failed run never leaves a summary from an earlier run for the trainer to read.

It is a step after the finish, on the training side (RUNBOOK_streamed_run.md): it checks and reports; it removes nothing and does not
change the finish. What a leak means for the corpus is #1990's question.

Usage (from the repository root, on the machine that has the view):
    python3 -I teams/01-data-a/pipeline/view_leak_check.py --view <frozen view> \
        --heldout teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --tokenizer <the manifests' p1536 tokenizer.json> \
        --byte-table <the dictionary's plain byte table folder> --out <new folder>
Exit code: heldout_leak_check's (0 no leak, 1 a leak, 2 refused), or 2 when the view does not check (not a frozen view, changed
since its freeze, or a shard folder holding a manifest no done marker lists, or a train shard heldout_leak_check would pick that is
not the view's committed one).
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frozen_store_view as fsv  # noqa: E402
import store_layout as sl  # noqa: E402

HELDOUT_LEAK_CHECK = HERE.parents[1] / "05-architecture" / "lab5" / "heldout_guard" / "heldout_leak_check.py"
OUTPUTS = ("leak_summary.json", "leaks.csv")    # heldout_leak_check's files in --out


def shard_folders(view):
    """The folders of the view's committed shard manifests, sorted: the loader's shard set (train and validation; the check keeps the
    train ones). Raises store_layout.StoreLayoutError when a done marker or a listed object does not check, or when a folder holds a
    shard manifest that no done marker lists (heldout_leak_check would read it)."""
    listed = {Path(p).resolve() for p in sl.committed_manifests(view, sl.is_shard_manifest)}
    folders = sorted({p.parent for p in listed})
    unlisted = sorted(str(q) for f in folders for q in f.iterdir() if q.is_file() and sl.is_shard_manifest(q.name)
                      and q.resolve() not in listed)
    if unlisted:
        raise sl.StoreLayoutError(f"{len(unlisted)} shard manifest(s) in the view's folders are not listed by a done marker, "
                                  f"for example {unlisted[0]}")
    return [str(f) for f in folders]


def check_pick(view, folders, hlc):
    """heldout_leak_check's own pick of train shards from `folders` (hlc.train_shards) must be exactly the view's committed train
    manifests, {shard_id: manifest} equal, so the summary covers the loader's train shards and nothing else. Raises
    store_layout.StoreLayoutError when it is not, or when two committed train manifests have one shard_id (the map would keep only
    the last: with the first lacking a field the checker needs, the checker picks the second, the two agree, and a committed shard
    goes unchecked; Data A lead on #2260), or when one has a shard_id that is not a nonempty string (a list or an object would stop
    the map with a TypeError, not a refusal; Data A lead on #2415), and heldout_leak_check's own Refused for a shard_id twice or no
    train shard."""
    committed, where = {}, {}
    for p in sl.committed_manifests(view, sl.is_shard_manifest):
        m = json.loads(Path(p).read_text(encoding="utf-8"))
        if isinstance(m, dict) and m.get("split") == "train":
            sid = m.get("shard_id")
            if not isinstance(sid, str) or not sid:
                raise sl.StoreLayoutError(f"the committed train manifest {p} has shard_id {sid!r}, not a nonempty string")
            if sid in committed:
                raise sl.StoreLayoutError(f"two committed train manifests have shard_id {sid}: {where[sid]} and {p} (the loader "
                                          f"refuses one shard_id twice)")
            committed[sid], where[sid] = m, p
    found = hlc.train_shards(folders)
    picked = {sid: m for sid, (_, m) in found.items()}
    extra = sorted(set(picked) - set(committed), key=str)
    if extra:
        raise sl.StoreLayoutError(f"heldout_leak_check would read {len(extra)} train shard(s) that no done marker lists (a JSON file with "
                                  f"a manifest's fields), for example shard {extra[0]} in {found[extra[0]][0]}")
    left_out = sorted(set(committed) - set(picked), key=str)
    if left_out:
        raise sl.StoreLayoutError(f"heldout_leak_check would leave out {len(left_out)} committed train shard(s) (a manifest without "
                                  f"every field it needs), for example shard {left_out[0]}")
    other = sorted((sid for sid in picked if picked[sid] != committed[sid]), key=str)
    if other:
        raise sl.StoreLayoutError(f"heldout_leak_check would read another file than the committed manifest for {len(other)} train "
                                  f"shard(s), for example shard {other[0]} in {found[other[0]][0]}")


def remove_old_outputs(out):
    """Removes leak_summary.json and leaks.csv left in --out by an earlier run; returns the names removed."""
    gone = []
    for name in OUTPUTS:
        f = Path(out) / name
        if f.is_file():
            f.unlink()
            gone.append(name)
    return gone


def load_heldout_leak_check():
    spec = importlib.util.spec_from_file_location("heldout_leak_check", HELDOUT_LEAK_CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--view", required=True, help="the frozen store view (frozen_store_view.py freeze), as the loader reads it")
    ap.add_argument("--heldout", required=True, help="the held-out JSONL file the run scores (train_week2.py --heldout-data)")
    ap.add_argument("--tokenizer", required=True, help="the manifests' tokenizer file (for dictionary shards: its p1536 tokenizer.json)")
    ap.add_argument("--byte-table", help="dictionary shards: the folder of the dictionary's plain byte table")
    ap.add_argument("--out", required=True, help="new folder for leak_summary.json and leaks.csv")
    a = ap.parse_args(argv)
    gone = remove_old_outputs(a.out)       # first: a refused or failed run must leave no earlier summary for the trainer
    if gone:
        print(f"removed {', '.join(gone)} of an earlier run from {a.out}")
    if not sl.is_store(a.view):
        print(f"refused: {a.view} is not a store or a frozen view (no done/ folder)")
        return 2
    if not (Path(a.view) / "FROZEN.json").is_file():
        print(f"refused: {a.view} is not a frozen view (no FROZEN.json): run frozen_store_view.py freeze and check the view, "
              "never the live store")
        return 2
    notes = []
    problems = fsv.check(a.view, notes)
    if problems:
        print("refused: the view does not check: " + "; ".join(problems))
        return 2
    for note in notes:
        print(f"note: {note}")
    try:
        folders = shard_folders(a.view)
    except sl.StoreLayoutError as e:
        print(f"refused: the view does not check: {e}")
        return 2
    if not folders:
        print(f"refused: the view {a.view} lists no shard manifest")
        return 2
    hlc = load_heldout_leak_check()
    try:
        check_pick(a.view, folders, hlc)
    except sl.StoreLayoutError as e:
        print(f"refused: the view does not check: {e}")
        return 2
    except hlc.L.Refused as e:
        print("refused:", e)
        return 2
    print(f"{len(folders)} shard folders in the view {a.view}")
    args = ["--train", *folders, "--heldout", a.heldout, "--tokenizer", a.tokenizer, "--out", a.out]
    if a.byte_table:
        args += ["--byte-table", a.byte_table]
    started = time.perf_counter()
    code = hlc.main(args)
    print(f"heldout_leak_check: exit {code}, {len(folders)} shard folders, {time.perf_counter() - started:.1f} s "
          "(record this for the full-scale rehearsal in RUNBOOK_streamed_run.md)")
    return code


if __name__ == "__main__":
    sys.exit(main())
