#!/usr/bin/env python3
"""frozen_store_view.py - a training run reads a fixed set of committed parts while the stream goes on committing more.

WHY. Training starts while the streamed run (02-data-b/pipeline/stream_v1.py) is still committing parts to the store. The mixture loader
(06-performance/dataio/mixture) reads every committed part of the store it is pointed at, fixes that shard list (`manifest`) and its
catalog in its state, and refuses a resume on another shard set ("state manifest ... is not this loader's shard list"). So a loader pointed
at the live synced store cannot resume after a crash once more parts have committed: the restart is refused.

WHAT. `freeze` makes a view of the store at one moment: a folder with
  done/<part>.json   byte-for-byte copies of the store's done markers at that moment (only these parts are in the view)
  out                a symlink to the store's out/ (nothing is copied; committed attempt folders are never overwritten, #1604)
  FROZEN.json        the store, the parts, the view's store catalog (store_catalog_sha256), the loader's two pins of the view's train
                     shards (loader_pins: shard_list_sha256 and catalog_sha256, #1928), and when it was made
The view is a synced store like any other (store_layout.is_store), so the loader and the token ledger read it with every check they apply to
the store itself: only the folders the markers name, every listed object at its size and sha256 (V2-LD-004, V3-LD-002). Parts that commit
after the freeze are not in the view, so the loader's shard list stays the same across crashes and restarts. Later parts join only by a new
view and a new loader configuration (as the drop list does): when and how is TSAI's and Team 6's decision.

THE PINS. With V5_PRODUCTION=1 the loader refuses a stage config that pins no shard set (#1939), and refuses at start when the committed
shards differ from the pin. The pins are the loader's own values, computed here with Team 6's functions (dataio.mixture.shards
manifest_sha256 and catalog_sha256) on the view's train shards: copy them from FROZEN.json's loader_pins, or from the shards: block that
`freeze` prints. store_catalog_sha256 is a different value (the done markers' outputs, store_layout.committed_catalog_sha256) that `check`
uses; it is not a loader pin. Computing the pins imports Team 6's loader, so it needs the trainer environment (torch); where that is not
installed, freeze still makes the view, records loader_pins as null with the reason, and `pins` computes them later on the training machine.

The view's tokenizer and dictionary pins (vocabulary_pins: the manifests' one tokenizer_sha256 and one dictionary_sha256) are read from the
manifests alone, with no torch. `freeze` and `pins` print them twice, from the same manifests: in the shards: block (the loader refuses shards
whose header or manifest names others) and as the TOKENIZER_SHA / DICTIONARY_SHA lines for cluster.env (the checkpoint pins, which ckpt.py
records in every checkpoint). Copying both from one output keeps the two places the same. Where Team 6's loader cannot be imported, `pins`
still prints these two pins (with no loader pins in the block) and exits 2, because the loader pins were not computed (#2261).

`check` confirms that a view still reads as it did when it was made: its store catalog is unchanged, every listed object is present at its
size and sha256, its tokenizer and dictionary pins are FROZEN.json's vocabulary_pins (no torch needed), and (where Team 6's loader imports)
its loader pins are the recorded ones. Run it after every sync of the store.

Usage (from the repository root, on the training machine, against the local sync of the store):
    python3 teams/01-data-a/pipeline/frozen_store_view.py freeze --store <synced store> --view <new folder>
    python3 teams/01-data-a/pipeline/frozen_store_view.py check --view <folder>
    python3 teams/01-data-a/pipeline/frozen_store_view.py pins --view <folder>      # the shards: block again, or pins recorded as null
Then point the loader's shards.roots at the view folder, not at the store, and set its pins; set cluster.env's TOKENIZER_SHA and
DICTIONARY_SHA from the same output.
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

SCHEMA = "frozen-store-view-v2"     # v2: the store catalog is store_catalog_sha256; loader_pins holds the loader's two pins (#1928)
OLD_SCHEMAS = {"frozen-store-view-v1"}   # v1 named the store catalog catalog_sha256 and had no loader pins
PERFORMANCE = Path(__file__).resolve().parents[2] / "06-performance"


class ViewError(ValueError):
    """The store cannot be frozen as it is, or a view no longer reads as it did."""


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def vocabulary_pins(view, split="train"):
    """The view's `split` shards' one tokenizer_sha256, dictionary_sha256 and eos_token_id, read from the committed manifests (no torch).
    ViewError when the view has no such shards, or its shards name more than one value of a key (one loader cannot read them all)."""
    paths = sl.committed_manifests(view, sl.is_shard_manifest)
    manifests = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    manifests = [m for m in manifests if m.get("split") == split]
    if not manifests:
        raise ViewError(f"the view has no {split} shards")
    one = {}
    for key in ("tokenizer_sha256", "dictionary_sha256", "eos_token_id"):
        values = {m.get(key) for m in manifests}
        if len(values) != 1 or None in values:
            raise ViewError(f"the view's {split} shards name {len(values)} values of {key}: one loader cannot read them all")
        one[key] = values.pop()
    return one


def loader_pins(view, split="train"):
    """The loader's pins of the view's `split` shards: {"split", "shards", "shard_list_sha256", "catalog_sha256"}, computed with Team 6's own
    read_shards, manifest_sha256 and catalog_sha256, so they are the values the loader compares (#1939). The tokenizer, dictionary and EOS
    passed to read_shards are the manifests' own (one value each, else ViewError). verify="size": the pins come from the manifests; the
    loader checks every payload against them at its start. Raises ImportError where Team 6's loader (torch) cannot be imported."""
    if str(PERFORMANCE) not in sys.path:
        sys.path.insert(0, str(PERFORMANCE))
    from dataio.mixture.shards import catalog_sha256, manifest_sha256, read_shards
    one = vocabulary_pins(view, split)
    shards = read_shards([str(view)], one["tokenizer_sha256"], int(one["eos_token_id"]), split, "size", None,
                         dictionary_sha256=one["dictionary_sha256"])
    return {"split": split, "shards": len(shards), "shard_list_sha256": manifest_sha256(shards), "catalog_sha256": catalog_sha256(shards)}


def shards_block(view, pins, vocab=None):
    """The stage config's shards: keys for this view (YAML), to paste into the run's stage config. `vocab` (vocabulary_pins) adds the
    tokenizer_sha256 and dictionary_sha256 lines."""
    root = Path(view).resolve()
    lines = ["shards:", f"  roots: [{root}]"]
    if pins:
        lines.append(f"  split: {pins['split']}")
    if vocab:
        lines += [f"  tokenizer_sha256: {vocab['tokenizer_sha256']}", f"  dictionary_sha256: {vocab['dictionary_sha256']}"]
    if pins:
        lines += [f"  shard_list_sha256: {pins['shard_list_sha256']}", f"  catalog_sha256: {pins['catalog_sha256']}"]
    else:
        lines.append(f"  # loader pins not computed here: run `frozen_store_view.py pins --view {root}`")
    return "\n".join(lines)


def cluster_env_lines(vocab):
    """The checkpoint pins for cluster.env, from the same manifests as the shards: block (TOKENIZER_SHA is the tokenizer file's sha256,
    DICTIONARY_SHA the dictionary's dictionary_sha256)."""
    return (f"# cluster.env (the checkpoint pins; the same values as the shards: block above)\n"
            f"TOKENIZER_SHA={vocab['tokenizer_sha256']}\nDICTIONARY_SHA={vocab['dictionary_sha256']}")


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
    try:
        vocab = vocabulary_pins(view)
    except ViewError:
        vocab = None              # no train shards, or mixed values: loader_pins below says why
    try:
        pins, pins_note = loader_pins(view), None
    except ImportError as e:      # no trainer environment here: the view is still made; `pins` computes them where torch is
        pins, pins_note = None, f"Team 6's loader could not be imported here ({e}); run `frozen_store_view.py pins` on the training machine"
    except (ViewError, ValueError, FileNotFoundError) as e:
        pins, pins_note = None, f"the loader cannot read this view's train shards: {e}"
    record = {"schema": SCHEMA, "store": str(store), "parts": sorted(copies), "part_count": len(copies),
              "store_catalog_sha256": catalog, "loader_pins": pins,
              "vocabulary_pins": vocab and {k: vocab[k] for k in ("tokenizer_sha256", "dictionary_sha256")},
              **({"loader_pins_note": pins_note} if pins_note else {}),
              "markers_sha256": {pid: _sha256(d) for pid, d in sorted(copies.items())},
              "frozen_at": (now or datetime.datetime.now(datetime.timezone.utc)).isoformat(timespec="seconds")}
    (view / "FROZEN.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def check(view, notes=None):
    """[] when the view reads as it did when it was made, else the problems. `notes` (a list), when given, gets what was not checked:
    the loader pins where Team 6's loader cannot be imported here, so "view OK" is never read as a pin check it was not."""
    view = Path(view)
    try:
        record = json.loads((view / "FROZEN.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"{view}: FROZEN.json cannot be read ({type(e).__name__})"]
    if record.get("schema") not in {SCHEMA, *OLD_SCHEMAS}:
        return [f"{view}: FROZEN.json is not {SCHEMA}"]
    frozen_catalog = record.get("store_catalog_sha256", record.get("catalog_sha256") if record.get("schema") in OLD_SCHEMAS else None)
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
    if catalog != frozen_catalog:
        problems.append(f"{view}: store catalog sha256 {catalog} differs from the freeze's {frozen_catalog}")
    frozen_vocab = record.get("vocabulary_pins")
    if frozen_vocab:              # read from the manifests alone (no torch), so a hand edit of FROZEN.json fails check too (#2261)
        try:
            now_vocab = vocabulary_pins(view)
        except ViewError as e:
            problems.append(f"{view}: {e}")
        else:
            for key in ("tokenizer_sha256", "dictionary_sha256"):
                if now_vocab[key] != frozen_vocab.get(key):
                    problems.append(f"{view}: {key} {now_vocab[key]} differs from the freeze's vocabulary_pins {frozen_vocab.get(key)}")
    if record.get("loader_pins"):
        try:
            now_pins = loader_pins(view, record["loader_pins"].get("split", "train"))
        except ImportError as e:  # no trainer environment here: the store-level checks above still ran
            if notes is not None:
                notes.append(f"loader pins not checked here: Team 6's loader could not be imported ({e}); "
                             "run check where the trainer environment is installed")
            return problems
        except (ViewError, ValueError, FileNotFoundError) as e:
            return problems + [f"{view}: the loader cannot read the view's shards: {e}"]
        for key in ("shard_list_sha256", "catalog_sha256"):
            if now_pins[key] != record["loader_pins"][key]:
                problems.append(f"{view}: loader {key} {now_pins[key]} differs from the freeze's {record['loader_pins'][key]}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="make a view of the parts committed now")
    f.add_argument("--store", required=True)
    f.add_argument("--view", required=True)
    c = sub.add_parser("check", help="confirm a view still reads as it did when it was made")
    c.add_argument("--view", required=True)
    pp = sub.add_parser("pins", help="print the loader's pins of a view as the stage config's shards: block")
    pp.add_argument("--view", required=True)
    pp.add_argument("--split", default="train")
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        try:
            r = freeze(a.store, a.view)
        except ViewError as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 2
        print(f"view {a.view}: {r['part_count']} parts, store_catalog_sha256 {r['store_catalog_sha256']}")
        if r.get("loader_pins_note"):
            print(f"NOTE: {r['loader_pins_note']}")
        print("paste into the stage config (with V5_PRODUCTION=1 the loader refuses a config without a pin):")
        vocab = r.get("vocabulary_pins")
        print(shards_block(a.view, r["loader_pins"], vocab))
        if vocab:
            print(cluster_env_lines(vocab))
        return 0
    if a.cmd == "pins":
        try:
            vocab = vocabulary_pins(a.view, a.split)          # no torch
        except (ViewError, ValueError, FileNotFoundError, sl.StoreLayoutError) as e:
            print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        frozen = (json.loads((Path(a.view) / "FROZEN.json").read_text(encoding="utf-8"))
                  if (Path(a.view) / "FROZEN.json").exists() else {})
        recorded, recorded_vocab = frozen.get("loader_pins"), frozen.get("vocabulary_pins")
        vocab_differs = recorded_vocab and any(recorded_vocab.get(k) != vocab[k] for k in ("tokenizer_sha256", "dictionary_sha256"))
        try:
            pins, no_loader = loader_pins(a.view, a.split), None
        except ImportError as e:  # Team 6's loader did not import here: the vocabulary pins do not need it, so they are still printed (#2261)
            pins, no_loader = None, e
        except (ViewError, ValueError, FileNotFoundError, sl.StoreLayoutError) as e:
            print(f"REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
            return 2
        print(shards_block(a.view, pins, vocab))
        print(cluster_env_lines(vocab))
        if pins and recorded and any(recorded.get(k) != pins[k] for k in ("shard_list_sha256", "catalog_sha256")):
            print(f"PROBLEM: the pins differ from FROZEN.json's loader_pins {recorded}")
            return 1
        if vocab_differs:
            print(f"PROBLEM: the pins differ from FROZEN.json's vocabulary_pins {recorded_vocab}")
            return 1
        if no_loader is not None:
            print(f"REFUSED: ImportError: {no_loader}; the loader pins need Team 6's loader, which did not import here. "
                  "The tokenizer and dictionary pins above do not need it", file=sys.stderr)
            return 2
        return 0
    notes = []
    problems = check(a.view, notes)
    for p in problems:
        print(f"PROBLEM: {p}")
    for n in notes:
        print(f"NOTE: {n}")
    print(("view OK" + (" (loader pins not checked)" if notes else "")) if not problems else f"{len(problems)} problem(s)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
