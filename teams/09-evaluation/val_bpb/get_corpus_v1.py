#!/usr/bin/env python3
"""Download corpus-v1 shards from TSAI's link table and check every file against its shard manifest.

The link table is a TSV with the columns `file` and `url` after a '#' comment line (TSAI, G1, 30 Nov; the links are
renewed weekly). Shard
files are named <pack>-<split>-<6 digits>.<ext>: .json (the manifest), .bin, .idx.npy, .docs.parquet and
.quality_report.json. This downloads one split (default: validation, the 33 shards of Team 9's validation set), plus
cleaning_pipeline.json and shards_summary.json, then checks each file's sha256 against what its manifest pins.
Files already present with the right sha256 are not downloaded again, so a stopped run can simply be restarted.

Usage (Git Bash):
    python get_corpus_v1.py --tsv corpus_v1_links.tsv --out corpus_v1_validation
    python get_corpus_v1.py --tsv corpus_v1_links.tsv --split train --out corpus_v1_train   # 70 train shards
    python get_corpus_v1.py --tsv corpus_v1_links.tsv --split all --out corpus_v1            # all 103

Exit code 0 only when every shard file matches its manifest.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

SHARD = re.compile(r"^(?P<shard>.+-(?P<split>train|validation)-\d{6})\.(?P<ext>json|bin|idx\.npy|docs\.parquet|quality_report\.json)$")
EXTRA = {"cleaning_pipeline.json", "shards_summary.json"}
PINNED = (("payload", ".bin"), ("index", ".idx.npy"), ("sample_metadata", ".docs.parquet"),
          ("quality_report", ".quality_report.json"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> int:
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    part.replace(dest)
    return dest.stat().st_size


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv", type=Path, required=True, help="TSAI's link table (columns: file, url)")
    ap.add_argument("--split", choices=("validation", "train", "all"), default="validation")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    with open(a.tsv, newline="", encoding="utf-8-sig") as f:  # the table opens with a '# corpus-v1 shards …' comment
        rows = [line for line in f if line.strip() and not line.startswith("#")]
    links = {row["file"]: row["url"] for row in csv.DictReader(rows, delimiter="\t") if row.get("file")}
    if not links:
        sys.exit(f"{a.tsv}: no 'file' and 'url' columns found")
    wanted, shards = {}, set()
    for name, url in links.items():
        m = SHARD.match(name)
        if m and a.split in ("all", m["split"]):
            wanted[name] = url
            shards.add(m["shard"])
        elif name in EXTRA:
            wanted[name] = url
    if not shards:
        sys.exit(f"{a.tsv}: no {a.split} shards in the link table")
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(shards)} {a.split} shards, {len(wanted)} files to {a.out}", flush=True)

    # 1. the manifests first: they pin every other file's sha256
    for name in sorted(n for n in wanted if n.endswith(".json") and SHARD.match(n) and SHARD.match(n)["ext"] == "json"):
        if not (a.out / name).exists():
            fetch(wanted[name], a.out / name)
    pins = {}
    for shard in sorted(shards):
        mpath = a.out / f"{shard}.json"
        if not mpath.exists():
            sys.exit(f"{shard}: manifest missing from the link table")
        j = json.loads(mpath.read_text(encoding="utf-8"))
        for key, ext in PINNED:
            if j.get(f"{key}_uri") and j.get(f"{key}_sha256"):
                pins[j[f"{key}_uri"]] = j[f"{key}_sha256"]
        if j.get("cleaning_pipeline_sha256"):
            pins.setdefault("cleaning_pipeline.json", j["cleaning_pipeline_sha256"])

    # 2. every other file, checked against its pin (one retry on a mismatch)
    bad, total, done = [], 0, 0
    others = sorted(n for n in wanted if not (n.endswith(".json") and SHARD.match(n) and SHARD.match(n)["ext"] == "json"))
    for k, name in enumerate(others, 1):
        dest, pin = a.out / name, pins.get(name)
        ok = dest.exists() and (pin is None or sha256_file(dest) == pin)
        for attempt in range(2):
            if ok:
                break
            total += fetch(wanted[name], dest)
            ok = pin is None or sha256_file(dest) == pin
        done += 1
        status = "ok" if ok else "SHA256 MISMATCH"
        if not ok:
            bad.append(name)
        if not ok or k % 25 == 0 or k == len(others):
            print(f"[{k}/{len(others)}] {name}: {status}", flush=True)

    unpinned = sorted(n for n in others if n not in pins and n not in EXTRA)
    print(f"\ndownloaded {total / 1e6:,.1f} MB; {done} files checked; manifests: {len(shards)}")
    if unpinned:
        print(f"WARNING: {len(unpinned)} files are not pinned by any manifest: {', '.join(unpinned[:5])}")
    if bad:
        print(f"{len(bad)} FILE(S) DO NOT MATCH THEIR MANIFEST: {', '.join(bad)}")
        return 1
    print(f"ALL {len(shards)} {a.split.upper()} SHARDS MATCH THEIR MANIFESTS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
