#!/usr/bin/env python3
"""Dataset composition rows from a streamed run's store, for the public `shard_composition` panel.

    python -I teams/08-monitoring/clickhouse/adapt_stream_composition.py --store <synced store> \
        --pack-table teams/01-data-a/shards/pack_table.json --dataset-version <label> \
        [--queue <queue.jsonl>] [--finish-receipt <finish_receipt.json>] [--dry-run | --url URL]

`adapt_team1_composition.py` reads a batch run's `ledger_summary.json` and `shards_summary.json`. A streamed run
(`teams/02-data-b/pipeline/stream_v1.py`, its store, then `teams/01-data-a/pipeline/finish_data_a.py`) writes neither.
The same numbers are in the store, which this adapter reads (a local copy: the runbook's step 4 syncs it down):

- each done marker `<store>/done/<part>.json` has `counts.rows_raw` (documents into the cleaner) and
  `counts.rows_clean` (documents out of it), which `stream_v1.done_record` reads from the part manifests;
- the shard manifests a done marker lists in `outputs` give `pack_id`, `split`, `token_count` and `doc_count`. They are
  read with Team 02's `token_ledger.read_manifests`, the reader the 10T token ledger uses: only manifests a done marker
  commits, each with the listed size and sha256, the marker's tokens equal to its manifests', no shard id committed twice.

One row per pack of the train split, as the batch adapter: `docs_in` = the sum of `rows_raw`, `docs_kept` = the sum of
`rows_clean`, `token_count` = the sum of the manifests' `token_count`; `domain` and `language` from the pack table.
`drop_rate_pct` is computed by `normalize_row`: the share removed by cleaning only. Parts of other splits are counted and
reported, not emitted.

Refused (exit 2, nothing loaded): a done marker without `rows_raw` or `rows_clean`; `rows_clean` above `rows_raw`; shard
documents above `rows_clean`; a part whose split cannot be told (no shards and no `--queue`); a part whose manifests
name several packs; a pack missing from the pack table or without `domain` and `language`; with `--queue`, a queued part
without a done marker or a done marker for a part not in the queue; with `--finish-receipt`, a receipt whose status is not
`complete`, that is for another store, or that counts another number of queued parts; a store whose shard manifests carry
more than one `dataset_version`; shards written with another `domain` or `language` than the pack table gives.

The label (`--dataset-version`) is printed next to the `dataset_version` the shard manifests carry. They can differ on
purpose: a rehearsal store is written as corpus-v1 (start_workers.sh's DATASET_VERSION) and must be loaded under a
rehearsal label, never the other way round. For a production label pass both `--queue` and `--finish-receipt`, and
confirm with TSAI before loading (README section 11).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
try:
    from .load_shard_composition import insert_rows, normalize_row
except ImportError:  # Direct script execution, also with python -I (which leaves the script's folder off sys.path).
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from load_shard_composition import insert_rows, normalize_row
REGISTRY = REPO / "teams" / "02-data-b" / "registry"   # token_ledger.py: committed, checked shard manifests
if str(REGISTRY) not in sys.path:
    sys.path.insert(0, str(REGISTRY))
import token_ledger  # noqa: E402


class CompositionError(ValueError):
    """The store, queue, receipt or pack table cannot give trustworthy composition rows."""


def read_queue(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _pack_of_part(part: str) -> str:
    return part.split("--", 1)[0]   # stream_v1 make-queue: <pack>--<file>


def _check_receipt(receipt: dict, store: Path, queue: list[dict] | None) -> None:
    if receipt.get("status") != "complete":
        raise CompositionError(f"finish receipt status is {receipt.get('status')!r}, not 'complete'")
    named = (receipt.get("config") or {}).get("store")
    if not named:
        raise CompositionError("the finish receipt names no store")
    named = Path(named) if Path(named).is_absolute() else REPO / named   # finish_data_a.py: a relative path is from the repository root
    if named.resolve() != store.resolve():
        raise CompositionError(f"the finish receipt is for store {receipt['config']['store']!r}, not {store}")
    if queue is not None and receipt.get("queue_parts") != len(queue):
        raise CompositionError(f"the finish receipt counts {receipt.get('queue_parts')} queued parts, the queue has {len(queue)}")


def adapt(store, pack_table: dict, dataset_version: str, queue: list[dict] | None = None,
          receipt: dict | None = None) -> tuple[list[dict], dict]:
    """(rows, info): info has the parts of the splits not emitted and the dataset_version the shard manifests carry."""
    store = Path(store)
    if not dataset_version:
        raise CompositionError("an explicit dataset version is required")
    if receipt is not None:
        _check_receipt(receipt, store, queue)
    try:
        manifests = token_ledger.read_manifests(store)
    except token_ledger.LedgerError as e:
        raise CompositionError(f"store: {e}") from None
    done = store / "done"
    markers = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(done.glob("*.json"))} if done.is_dir() else {}
    if not markers:
        raise CompositionError(f"{store}: no done markers")
    queued_split = {}
    if queue is not None:
        qparts = {p["part"]: p for p in queue}
        missing, extra = sorted(set(qparts) - set(markers)), sorted(set(markers) - set(qparts))
        if missing or extra:
            raise CompositionError(f"store and queue differ: {len(missing)} queued part(s) not done (e.g. {missing[:2]}), "
                                   f"{len(extra)} done part(s) not queued (e.g. {extra[:2]})")
        queued_split = {k: v.get("split") for k, v in qparts.items()}
    versions = sorted({m["dataset_version"] for m in manifests if m.get("dataset_version")})
    if len(versions) > 1:
        raise CompositionError(f"the store mixes dataset versions {versions}: one store, one dataset")
    by_part = defaultdict(list)
    for m in manifests:
        by_part[m["part"]].append(m)
    packs = pack_table.get("packs", pack_table)
    totals = defaultdict(lambda: [0, 0, 0])   # docs_in, docs_kept, token_count
    others = defaultdict(int)
    for part, marker in markers.items():
        counts = marker.get("counts") or {}
        if counts.get("rows_raw") is None or counts.get("rows_clean") is None:
            raise CompositionError(f"{part}: the done marker has no rows_raw / rows_clean counts")
        raw, kept = int(counts["rows_raw"]), int(counts["rows_clean"])
        if kept > raw:
            raise CompositionError(f"{part}: rows_clean {kept} above rows_raw {raw}")
        mans = by_part.get(part, [])
        splits = {m["split"] for m in mans} or ({queued_split[part]} if queued_split.get(part) else set())
        if len(splits) != 1:
            raise CompositionError(f"{part}: its split cannot be told (manifests give {sorted(splits) or 'none'}); pass --queue")
        split = splits.pop()
        pack_ids = {m["pack_id"] for m in mans} or {_pack_of_part(part)}
        if len(pack_ids) != 1:
            raise CompositionError(f"{part}: its manifests name several packs: {sorted(pack_ids)}")
        pack = pack_ids.pop()
        docs = sum(int(m.get("doc_count", 0)) for m in mans)
        if docs > kept:
            raise CompositionError(f"{part}: its shards hold {docs} documents, more than the {kept} the cleaner kept")
        if split != "train":
            others[split] += 1
            continue
        t = totals[pack]
        t[0] += raw
        t[1] += kept
        t[2] += sum(int(m["token_count"]) for m in mans)
    rows = []
    for pack in sorted(totals):
        info = packs.get(pack)
        if not info or not info.get("domain") or not info.get("language"):
            raise CompositionError(f"pack {pack}: missing from the pack table, or without domain and language")
        written = {(m.get("domain"), m.get("language")) for m in manifests if m["pack_id"] == pack and m.get("domain")}
        if written - {(info["domain"], info["language"])}:
            raise CompositionError(f"pack {pack}: the shards were written with domain/language {sorted(written)}, the pack "
                                   f"table says {(info['domain'], info['language'])}: pass the table the shards were written with")
        docs_in, docs_kept, tokens = totals[pack]
        rows.append(normalize_row({"pack_id": pack, "domain": info["domain"], "language": info["language"], "stage": "train",
                                   "docs_in": docs_in, "docs_kept": docs_kept, "token_count": tokens}, dataset_version))
    if not rows:
        raise CompositionError("no train parts in the store")
    return rows, {"other_splits": dict(others), "manifest_dataset_version": versions[0] if versions else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, type=Path, help="a local copy of the store (done/ and out/)")
    ap.add_argument("--pack-table", required=True, type=Path, help="teams/01-data-a/shards/pack_table.json, the table the shards were written with")
    ap.add_argument("--dataset-version", required=True, help="Public label; explicitly identify rehearsals")
    ap.add_argument("--queue", type=Path, help="the stream's queue: every queued part must be done, nothing extra")
    ap.add_argument("--finish-receipt", type=Path, help="finish_data_a.py's receipt: status complete, for this store")
    ap.add_argument("--url", default="http://127.0.0.1:8123")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        queue = read_queue(a.queue) if a.queue else None
        receipt = json.loads(a.finish_receipt.read_text(encoding="utf-8")) if a.finish_receipt else None
        rows, info = adapt(a.store, json.loads(a.pack_table.read_text(encoding="utf-8")), a.dataset_version, queue, receipt)
    except (CompositionError, OSError, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"{len(rows)} train pack row(s), label {a.dataset_version!r}; the shard manifests say dataset_version "
          f"{info['manifest_dataset_version']!r}; parts of other splits, not shown: {info['other_splits'] or 'none'}", file=sys.stderr)
    if a.dry_run:
        for row in rows:
            print(json.dumps(row, sort_keys=True))
        return 0
    print(f"inserted {insert_rows(rows, a.url)} shard_composition rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
