"""Check the 38 held-out parts of sample v0 against the sample manifest, before scoring them.

Usage (Git Bash):
    python verify_heldout.py <folder with the extracted packs> \
        --manifest <lab repo>/teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json

Finds every held-out parquet part under the folder (layout <pack>/Heldout/part-*.parquet or heldout/<pack>/part-*.parquet)
and checks each against its manifest row: file size, file sha256, row count, and UTF-8 bytes of the text column.
Reads only; changes nothing.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pack_of(path):
    parent, grand = path.parent.name, path.parent.parent.name
    if parent.lower() == "heldout":
        return grand
    if grand.lower() == "heldout":
        return parent
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    want = {}
    for s in m["shards"]:
        if s["split"] == "heldout":
            want.setdefault(s["pack_id"], []).append(s)

    found = {}
    for p in sorted(Path(args.folder).rglob("*.parquet")):
        pack = pack_of(p)
        if pack:
            found.setdefault(pack, []).append(p)

    fails, docs, text_bytes = 0, 0, 0
    print(f"{'pack':28s} {'rows':>7s} {'text bytes':>12s}  result")
    for pack in sorted(want):
        entries, files = want[pack], found.get(pack, [])
        if len(files) != len(entries):
            print(f"{pack:28s} {'':>7s} {'':>12s}  FAIL: expected {len(entries)} part(s), found {len(files)}")
            fails += 1
            continue
        for e in sorted(entries, key=lambda e: e["path"]):
            f = next((x for x in files if x.name == Path(e["path"]).name), None)
            if f is None:
                print(f"{pack:28s} {'':>7s} {'':>12s}  FAIL: no file named {Path(e['path']).name}")
                fails += 1
                continue
            t = pq.read_table(f, columns=["text"])
            rows = t.num_rows
            tb = int(pc.sum(pc.binary_length(t["text"])).as_py() or 0)
            problems = []
            if f.stat().st_size != e["bytes"]:
                problems.append(f"size {f.stat().st_size} != {e['bytes']}")
            if sha(f) != e["sha256"]:
                problems.append("sha256 differs")
            if rows != e["rows"]:
                problems.append(f"rows {rows} != {e['rows']}")
            if tb != e["text_bytes"]:
                problems.append(f"text bytes {tb} != {e['text_bytes']}")
            fails += bool(problems)
            docs += rows
            text_bytes += tb
            print(f"{pack:28s} {rows:7d} {tb:12,d}  {'PASS' if not problems else 'FAIL: ' + '; '.join(problems)}")

    extra = sorted(set(found) - set(want))
    if extra:
        print(f"\nINFO: held-out folders not in the manifest: {', '.join(extra)}")
    print(f"\nPacks expected: {len(want)}, found: {len(set(found) & set(want))}")
    print(f"Total: {docs:,} docs, {text_bytes:,} text bytes (manifest: 14,459 docs, 58.4 MB of text)")
    print("ALL HELD-OUT PARTS MATCH THE MANIFEST" if fails == 0 else f"{fails} PROBLEM(S) FOUND")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
