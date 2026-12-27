"""Strict shard reader: reads every shard of a folder with numpy (no pipeline code) and exits nonzero on any broken invariant.

  python3 read_shards_strict.py <folder> [--dictionary-sha256 HEX] [--vocab 1287967] [--eos 130822]

A folder with no shard is an error, and so is a shard whose <name>.bin is missing while another of its files is there:
<name>.idx.npy, .docs.parquet, .quality_report.json or .dump.md (the writer writes them after the .bin), or <name>.json
unless it reads as JSON and is not a shard manifest (it has neither a payload_sha256 nor a shard-v* schema_version).
Per shard (<name>.bin with <name>.idx.npy and <name>.json): magic 20261025, version 2, header token count equal to the
file length, dictionary sha256 in header slots 3 to 10 equal to the pin and to the manifest, every id below the dictionary size (V, not the padded width: ids
V to V+96 exist only as padding of the head), one EOS per document, last token EOS, idx has documents + 1 offsets that start at 0, end at the token count and
rise by 2 or more (the writer leaves an empty document out, so none is its EOS alone), payload and index sha256 equal to the manifest,
manifest token_count and doc_count equal to the file's tokens and documents (EOS tokens).
Prints one JSON line per shard and a summary; the exit code is 0 only when every shard passes.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

DICT = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
MAGIC, VERSION, HEADER_INTS = 20261025, 2, 256
SHARD_FILES = (".idx.npy", ".docs.parquet", ".quality_report.json", ".dump.md")  # shard_writer writes these after <name>.bin, and <name>.json last
RUN_FILES = ("shards_summary.json", "cleaning_pipeline.json")  # the run's own files, never a shard


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def check_shard(bin_path, dictionary, vocab, eos):
    problems = []
    base = bin_path[: -len(".bin")]
    size = os.path.getsize(bin_path)
    if size < 4 * HEADER_INTS:
        return [f"file shorter than the {4 * HEADER_INTS}-byte header"], {}
    h = np.fromfile(bin_path, dtype="<i4", count=HEADER_INTS)
    magic, version, n = int(h[0]), int(h[1]), int(h[2])
    if magic != MAGIC:
        problems.append(f"magic {magic}, expected {MAGIC}")
    if version != VERSION:
        problems.append(f"version {version}, expected {VERSION}")
    if size != 4 * HEADER_INTS + 4 * n:
        problems.append(f"file length {size} does not match header token count {n}")
        n = max(0, (size - 4 * HEADER_INTS) // 4)
    slot = h[3:11].astype("<i4").tobytes().hex()
    if slot != dictionary:
        problems.append(f"header dictionary sha256 {slot[:12]}, expected {dictionary[:12]}")
    tok = np.memmap(bin_path, dtype="<u4", mode="r", offset=4 * HEADER_INTS, shape=(n,)) if n else np.zeros(0, dtype="<u4")
    mx = int(tok.max()) if n else -1
    if n == 0:
        problems.append("no tokens")
    if mx >= vocab:
        problems.append(f"token id {mx} is not below the dictionary size {vocab}")
    docs = int((tok == eos).sum()) if n else 0
    if n and int(tok[-1]) != eos:
        problems.append("last token is not EOS")
    idx_path = base + ".idx.npy"
    idx_sha = None
    if not os.path.isfile(idx_path):
        problems.append("no .idx.npy")
    else:
        idx = np.load(idx_path, allow_pickle=False)
        idx_sha = sha256(idx_path)
        if idx.ndim != 1 or idx.dtype != np.dtype("<i8"):         # V2-LD-005: signed int64, one-dimensional (no unsigned wrap, no float offsets)
            problems.append(f"idx must be a 1-D signed int64 array, got {idx.dtype} with shape {idx.shape}")
        elif len(idx) != docs + 1:
            problems.append(f"idx has {len(idx)} offsets for {docs} EOS tokens (need docs + 1)")
        elif len(idx) and (int(idx[0]) != 0 or int(idx[-1]) != n or not bool((np.diff(idx) > 0).all())):
            problems.append("idx offsets do not start at 0, end at the token count and rise")
        elif n and not bool((np.asarray(tok[idx[1:] - 1]) == eos).all()):
            # every document ends exactly at its EOS, and with one EOS per document there is none inside a document
            problems.append("a document boundary in idx does not end on EOS (misaligned index or an EOS inside a document)")
        elif n and (one := np.flatnonzero(np.diff(idx) == 1)).size:  # the writer leaves an empty document out: none may be its EOS alone
            problems.append(f"{one.size:,} document(s) of one token, the EOS alone (first: document {int(one[0]):,}); "
                            "the writer leaves an empty document out")
    man = base + ".json"
    if not os.path.isfile(man):
        problems.append("no manifest json")
    else:
        m = json.load(open(man))
        if m.get("dictionary_sha256") != dictionary:
            problems.append("manifest dictionary_sha256 differs from the pin")
        if m.get("payload_sha256") != sha256(bin_path):
            problems.append("payload sha256 differs from the manifest")
        if idx_sha is not None and m.get("index_sha256") != idx_sha:
            problems.append("index sha256 differs from the manifest")
        if m.get("token_count") != n:
            problems.append("manifest token_count differs from the file")
        if m.get("doc_count") != docs:   # Team 6's loader refuses such a shard at training start (dataio/mixture/shards.py)
            problems.append(f"manifest doc_count {m.get('doc_count')!r} differs from the file's {docs:,} documents (EOS tokens)")
    return problems, {"shard": os.path.basename(bin_path), "tokens": n, "docs": docs, "max_id": mx}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--dictionary-sha256", default=DICT)
    ap.add_argument("--vocab", type=int, default=1287967)
    ap.add_argument("--eos", type=int, default=130822)
    a = ap.parse_args(argv)
    bins = sorted(glob.glob(os.path.join(a.folder, "**", "*.bin"), recursive=True))
    lost = lost_shards(a.folder)
    if not bins and not lost:
        print(json.dumps({"ok": False, "problem": f"no .bin shard under {a.folder}"}))
        return 1
    bad = 0
    total = 0
    for b in bins:
        problems, info = check_shard(b, a.dictionary_sha256, a.vocab, a.eos)
        total += info.get("tokens", 0)
        bad += bool(problems)
        print(json.dumps({**info, "ok": not problems, "problems": problems}))
    for b, names in lost.items():   # audit R8: a shard whose payload is gone cannot be read, not one to skip
        bad += 1
        print(json.dumps({"shard": os.path.basename(b), "ok": False, "problems": [f"no .bin; its other files are here: {', '.join(names)}"]}))
    print(json.dumps({"ok": not bad, "shards": len(bins) + len(lost), "failed": bad, "tokens": total}))
    return 1 if bad else 0


def lost_shards(folder):
    """{<name>.bin: [names of its other files]} for each shard under `folder` that has lost its .bin: a name with one of
    SHARD_FILES, or a <name>.json that may be its manifest, but no <name>.bin. The writer writes the .bin first, so its other
    files without it mean the .bin is gone. A <name>.json alone counts unless it reads as JSON and is not a shard manifest;
    one that does not parse may be a manifest. Only such a lone .json is opened."""
    paths = sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True))
    listed, found = set(paths), {}
    for p in paths:
        name = os.path.basename(p)
        x = next((x for x in SHARD_FILES if name.endswith(x)), ".json" if name.endswith(".json") and name not in RUN_FILES else None)
        if x is not None:
            found.setdefault(p[: -len(x)], []).append(x)
    return {base + ".bin": [os.path.basename(base) + x for x in xs] for base, xs in found.items()
            if base + ".bin" not in listed and (xs != [".json"] or may_be_manifest(base + ".json"))}


def may_be_manifest(path):
    """A shard manifest (a JSON object with a payload_sha256 or a shard-v* schema_version, as shard_writer writes them), or a
    file that does not parse as JSON and so may be one."""
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return True
    return isinstance(doc, dict) and ("payload_sha256" in doc or str(doc.get("schema_version", "")).startswith("shard-"))


if __name__ == "__main__":
    sys.exit(main())
