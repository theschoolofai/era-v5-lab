#!/usr/bin/env python3
"""view_leak_check.py - the leak summary the trainer needs (--leak-check), for the train shards of a frozen store view.

WHY. With --mixture-config, train_week2.py refuses to start without --leak-check, and mainrun.sbatch holds such a job (#1866): a
leak_summary.json that covers the loader's own shards against the held-out file the run scores (heldout_v1), read with the
dictionary's byte table (mixture_source.check_leak_summary). Team 5's lab5/heldout_guard/heldout_leak_check.py writes it, but it takes
the shard folders on the command line and reads each folder's manifests only (not its subfolders). A frozen view
(frozen_store_view.py) holds one committed attempt folder per part, so a full run's list can pass the shell's limit on the length of a
command line. This lists the view's shard folders the way the loader does (store_layout.committed_manifests: only the shard manifests
the done markers list, every listed object at its size and sha256) and runs heldout_leak_check in this process with that list. It
writes nothing of its own: leak_summary.json and leaks.csv in --out are heldout_leak_check's.

It is a step after the finish, on the training side (RUNBOOK_streamed_run.md): it checks and reports; it removes nothing and does not
change the finish. What a leak means for the corpus is #1990's question.

Usage (from the repository root, on the machine that has the view):
    python3 -I teams/01-data-a/pipeline/view_leak_check.py --view <frozen view> \
        --heldout teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --tokenizer <the manifests' p1536 tokenizer.json> \
        --byte-table <the dictionary's plain byte table folder> --out <new folder>
Exit code: heldout_leak_check's (0 no leak, 1 a leak, 2 refused), or 2 when the view's done markers or files do not check.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import store_layout as sl  # noqa: E402

HELDOUT_LEAK_CHECK = HERE.parents[1] / "05-architecture" / "lab5" / "heldout_guard" / "heldout_leak_check.py"


def shard_folders(view):
    """The folders of the view's committed shard manifests, sorted: the loader's shard set (train and validation; the check keeps the
    train ones). Raises store_layout.StoreLayoutError when a done marker or a listed object does not check."""
    return sorted({str(p.parent) for p in sl.committed_manifests(view, sl.is_shard_manifest)})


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
    if not sl.is_store(a.view):
        print(f"refused: {a.view} is not a store or a frozen view (no done/ folder)")
        return 2
    try:
        folders = shard_folders(a.view)
    except sl.StoreLayoutError as e:
        print(f"refused: the view does not check: {e}")
        return 2
    if not folders:
        print(f"refused: the view {a.view} lists no shard manifest")
        return 2
    print(f"{len(folders)} shard folders in the view {a.view}")
    args = ["--train", *folders, "--heldout", a.heldout, "--tokenizer", a.tokenizer, "--out", a.out]
    if a.byte_table:
        args += ["--byte-table", a.byte_table]
    return load_heldout_leak_check().main(args)


if __name__ == "__main__":
    sys.exit(main())
