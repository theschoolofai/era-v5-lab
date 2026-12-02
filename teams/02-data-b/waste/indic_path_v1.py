#!/usr/bin/env python3
"""indic_path_v1.py - Lab 5 design task 3: stop waste in the Indic path.

TSAI's brief (G2, 28 Nov): "Dedup by hash before cleaning, clean once, count romanised text once, and measure rows,
seconds and tokens per second per core for each stage on a 1% sample." Results and the command: indic_path_v1.md.

Input: the Indic train shards (shard-v1) under --shards-dir, read and checked as ../romanised/cap_shards.py reads them
(manifest sha256s, the tokenizer sha256, EOS at the end of every document).

The 1% sample is taken by content: a document is in it when blake2b (8 bytes) of its token ids, read as an integer, is
0 modulo --sample-mod (100). Copies of one text have the same ids, so they fall in or out of the sample together, and
the sample's duplicate share estimates the corpus's. Exact duplicates are also counted on every document, by the same
key (the p1536 tokenizer is lossless, so equal ids mean equal text).

Stages, one after the other on the sample, in one process. Seconds are this process's CPU seconds (time.process_time),
so tokens per CPU second is tokens per second per core.
  read      decode the token ids to text (cap_shards.py's byte table)                       every sampled document
  hash      sha256 of the UTF-8 text; a text seen before is a duplicate and leaves here        every sampled document
  clean     Data A's production cleaner (--cleaner, its sha256 pinned): clean(doc) -> (action, text)
                                                                                               unique documents
  count     the script-mix label, once (cap_shards.classify: romanised, code-mixed, ...)       documents clean kept
  tokenize  p1536 encode of the text, plus EOS                                                 documents clean kept
and one "as now" variant on the same documents, so the saving is measured, not assumed:
  clean_all the cleaner on every sampled document, duplicates included (Data A's run_pipeline.py runs clean, then
            overlap, then dedup)
Tokens are the shard tokens of a stage's input documents, EOS included. The tokenize stage also checks that a document
the cleaner left unchanged re-encodes to its shard ids.

Outputs in --out-dir (counts only, no text):
  indic_path_v1.csv       per stage, per language and all: documents in and out, tokens, CPU seconds, rates
  indic_path_v1_dups.csv  exact duplicates on every document, per pack: copies within the pack and across packs

Usage (numpy, pyarrow and tokenizers; one core):
  python3 -I indic_path_v1.py --shards-dir <corpus-v1 shards> --tokenizer <p1536 tokenizer.json> \
      --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
      --cleaner <lab>/teams/01-data-a/spec_v1_1/clean.py \
      --cleaner-sha256 b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10 --out-dir out
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "romanised"))  # cap_shards.py and doc_detector.py (also under -I)
import cap_shards  # noqa: E402

STAGES = ["read", "hash", "clean", "clean_all", "count", "tokenize"]


def key(ids):
    """The content key of one document: blake2b-64 of its token ids (EOS left out)."""
    return hashlib.blake2b(ids.tobytes(), digest_size=8).digest()


def in_sample(k, mod):
    return int.from_bytes(k, "big") % mod == 0


def load_cleaner(path, want_sha):
    if cap_shards.sha256(path) != want_sha:
        raise SystemExit(f"{path}: sha256 is not {want_sha}")
    spec = importlib.util.spec_from_file_location("clean_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.clean


def scan(shards_dir, tokenizer, tok_sha, mod):
    """Read every Indic train shard once. Returns (sample, dup_rows): sample is a list of dicts (pack_id, lang,
    doc_id, ids, n_tokens), in manifest order; dup_rows counts exact copies of every document, per pack."""
    if cap_shards.sha256(tokenizer) != tok_sha:
        raise SystemExit(f"{tokenizer}: sha256 is not {tok_sha}")
    table = cap_shards.load_vocab(tokenizer)
    is_special = np.array([b is None for b in table])
    first_pack, sample, dups = {}, [], defaultdict(Counter)
    for mpath in sorted(p for p in Path(shards_dir).rglob("*.json") if not p.name.endswith(".quality_report.json")):
        head = json.loads(mpath.read_text(encoding="utf-8"))
        if not (str(head.get("pack_id", "")).startswith("ind-") and head.get("split") == "train"):
            continue
        m, tokens, starts, doc_ids = cap_shards.read_shard(mpath, tok_sha, len(table), is_special)
        pack, d = m["pack_id"], dups[m["pack_id"]]
        for j, doc_id in enumerate(doc_ids):
            ids = tokens[starts[j]:starts[j + 1] - 1]
            k = key(ids)
            d["docs"] += 1
            d["tokens"] += len(ids) + 1
            if k in first_pack:
                where = "within" if first_pack[k] == pack else "across"
                d[f"dup_docs_{where}"] += 1
                d[f"dup_tokens_{where}"] += len(ids) + 1
            else:
                first_pack[k] = pack
            if in_sample(k, mod):
                sample.append({"pack_id": pack, "lang": m["language"], "doc_id": doc_id, "ids": ids.copy(),
                               "n_tokens": len(ids) + 1})
    if not dups:
        raise SystemExit(f"{shards_dir}: no Indic train shard found")
    cols = ["docs", "tokens", "dup_docs_within", "dup_docs_across", "dup_tokens_within", "dup_tokens_across"]
    rows = [{"pack_id": p, **{c: dups[p][c] for c in cols}} for p in sorted(dups)]
    rows.append({"pack_id": "all", **{c: sum(r[c] for r in rows) for c in cols}})
    return sample, rows, table


def timed(docs, fn):
    """Run fn on each document, language by language; returns {lang: CPU seconds}."""
    secs = {}
    for lang in sorted({d["lang"] for d in docs}):
        t0 = time.process_time()
        for d in docs:
            if d["lang"] == lang:
                fn(d)
        secs[lang] = time.process_time() - t0
    return secs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--tokenizer-sha256", required=True)
    ap.add_argument("--cleaner", type=Path, required=True, help="Data A's clean.py (spec_v1_1)")
    ap.add_argument("--cleaner-sha256", required=True)
    ap.add_argument("--thresholds", type=Path, default=HERE.parent / "romanised" / "codemix_thresholds_v1.json")
    ap.add_argument("--sample-mod", type=int, default=100, help="1 in N documents, by content (default 100: 1%%)")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    wall0 = time.time()
    clean = load_cleaner(a.cleaner, a.cleaner_sha256)
    th = json.loads(a.thresholds.read_text(encoding="utf-8"))
    th["function_words"] = set(th["english_function_words"].split())
    tok = Tokenizer.from_file(str(a.tokenizer))
    t0 = time.process_time()
    sample, dup_rows, table = scan(a.shards_dir, a.tokenizer, a.tokenizer_sha256, a.sample_mod)
    scan_s = time.process_time() - t0

    stats = defaultdict(lambda: defaultdict(Counter))  # stage -> lang -> counter
    def account(stage, docs, secs):
        for d in docs:
            s = stats[stage][d["lang"]]
            s["docs_in"] += 1
            s["tokens_in"] += d["n_tokens"]
        for lang, sec in secs.items():
            stats[stage][lang]["cpu_s"] += sec

    def read(d):
        d["text"] = b"".join(table[i] for i in d["ids"].tolist()).decode("utf-8")
    account("read", sample, timed(sample, read))

    seen = set()
    def hash_(d):
        h = hashlib.sha256(d["text"].encode("utf-8")).digest()
        d["dup"] = h in seen
        seen.add(h)
    account("hash", sample, timed(sample, hash_))
    unique = [d for d in sample if not d["dup"]]

    def run_clean(d, stage):
        action, text = clean({"doc_id": d["doc_id"], "text": d["text"], "url": "", "lang_label": d["lang"],
                              "pack_id": d["pack_id"]})
        stats[stage][d["lang"]][action] += 1
        d["action"], d["clean_text"] = action, text
    for d in {d["pack_id"]: d for d in sample}.values():  # warm-up, not timed: the cleaner compiles its rules once
        run_clean(d, "warm_up")
    account("clean_all", sample, timed(sample, lambda d: run_clean(d, "clean_all")))
    account("clean", unique, timed(unique, lambda d: run_clean(d, "clean")))
    kept = [d for d in unique if d["action"] != "drop"]

    def count(d):
        label, _ = cap_shards.classify(d["clean_text"], th)
        stats["count"][d["lang"]][label] += 1
    account("count", kept, timed(kept, count))

    def tokenize(d):
        ids = tok.encode(d["clean_text"], add_special_tokens=False).ids
        s = stats["tokenize"][d["lang"]]
        s["tokens_out"] += len(ids) + 1
        if d["action"] == "keep" and ids != d["ids"].tolist():
            s["keep_not_shard_ids"] += 1
    account("tokenize", kept, timed(kept, tokenize))

    for lang in {d["lang"] for d in sample}:
        stats["read"][lang]["docs_out"] = stats["read"][lang]["docs_in"]
        stats["hash"][lang]["docs_out"] = sum(1 for d in unique if d["lang"] == lang)
        for stage in ("clean", "clean_all"):
            stats[stage][lang]["docs_out"] = stats[stage][lang]["keep"] + stats[stage][lang]["fix"]
        for stage in ("count", "tokenize"):
            stats[stage][lang]["docs_out"] = stats[stage][lang]["docs_in"]

    extra = ["keep", "fix", "drop", "native", "code_mixed", "english_heavy", "latin_other", "romanised",
             "tokens_out", "keep_not_shard_ids"]
    rows = []
    for stage in STAGES:
        langs = sorted(stats[stage])
        for lang in langs + ["all"]:
            s = (sum((stats[stage][x] for x in langs), Counter()) if lang == "all" else stats[stage][lang])
            cpu = s["cpu_s"]
            rows.append({"stage": stage, "lang": lang, "docs_in": s["docs_in"], "docs_out": s["docs_out"],
                         "tokens_in": s["tokens_in"], "cpu_s": f"{cpu:.3f}",
                         "docs_per_s": f"{s['docs_in'] / cpu:.0f}" if cpu else "",
                         "tokens_per_s_per_core": f"{s['tokens_in'] / cpu:.0f}" if cpu else "",
                         **{c: s[c] for c in extra}})
    a.out_dir.mkdir(parents=True, exist_ok=True)
    cap_shards.write_csv(a.out_dir / "indic_path_v1.csv", rows)
    cap_shards.write_csv(a.out_dir / "indic_path_v1_dups.csv", dup_rows)

    allrow = dup_rows[-1]
    print(f"scan of every document (sha256 checks, keys, sample): {allrow['docs']} docs, {allrow['tokens']} tokens, "
          f"{scan_s:.1f} CPU s; exact copies: {allrow['dup_docs_within']} within a pack, "
          f"{allrow['dup_docs_across']} across packs")
    print(f"sample: 1 in {a.sample_mod} by content: {len(sample)} docs; cleaner {a.cleaner.name} "
          f"{a.cleaner_sha256[:12]}; thresholds sha256 {cap_shards.sha256(a.thresholds)[:12]}")
    keys = ["stage", "docs_in", "docs_out", "tokens_in", "cpu_s", "docs_per_s", "tokens_per_s_per_core"]
    print(" | ".join(keys))
    for r in rows:
        if r["lang"] == "all":
            print(" | ".join(str(r[k]) for k in keys))
    print(f"wall time {time.time() - wall0:.1f} s")


if __name__ == "__main__":
    main()
