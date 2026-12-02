#!/usr/bin/env python3
"""share_unit_v1.py - Indic tokens, UTF-8 bytes and words per pack and language on the token shards (Lab 5 design 1).

Purpose. Shows what the split of the 8% Indic share looks like when it is counted in tokens, bytes or words, and what
happens to it when units get longer (share_unit_v1.md).

Per shard (<shard_id>.json, .bin, .idx.npy; shard format v1) it decodes every document with the tokenizer.json the
manifests name (byte-level BPE: each token id maps to fixed bytes; standard library, no `tokenizers`), drops the final
EOS, puts the text in NFC (no NFKC; ZWJ and ZWNJ kept) and counts:
  tokens       manifest token_count (EOS included: what the loader draws), text_tokens = tokens without the EOS,
  utf8_bytes   UTF-8 bytes of the NFC text (TSAI in G3, 28 Nov: bits per byte and byte counts use these bytes),
  chars        code points of the NFC text,
  words        Team 1's KE2 R1 word rule (README_r1.md, #947): a maximal run of letters and marks (L*, M*); ZWJ/ZWNJ
               stay inside a word when letters or marks stand on both sides; digits, punctuation, symbols, spaces split.
Per language (packs in --staged only) it splits --total with --floor points each, the rest in proportion to tokens,
bytes or words (share_split_v2.split, the same rule as indic_share_v2.csv), gives the token percent per language that
realises the byte split with today's tokenizer, the share of the Indic bytes each split gives a language, passes over
this sample per 1B training tokens, and prints what happens to one language's share of the Indic bytes when its units
get 2x or 3x longer or become word units.

Inputs: --shards-dir (shard files, searched recursively; only --split, default train), --tokenizer (tokenizer.json;
its sha256 must equal the manifests'), --staged (staged_corpus_v1_indic.txt). Needs numpy.
Output: --out CSV, level=pack rows (every shard pack, staged or not) and level=lang rows (staged packs). Only counts, no
text. Printed: the same tables plus the longer-unit table and a check line per shard.

Command:
  python3 -I share_unit_v1.py --shards-dir <shards> --tokenizer <shards>/p1536_tokenizer.json \
      --staged staged_corpus_v1_indic.txt --total 8 --floor 0.3 --out share_unit_v1.csv
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True                             # no __pycache__ next to the files in the repo
sys.path.insert(0, str(Path(__file__).resolve().parent))
from share_split_v2 import LANGS, read_staged, round_to_total, split  # noqa: E402

MAGIC, VERSION, HEADER_BYTES = 20261025, 2, 1024          # shard_format_v1.md header


def word_pattern():
    """KE2 R1 word rule with the standard library: [L M]+ ( [ZWNJ ZWJ]+ [L M]+ )*, classes from unicodedata."""
    ranges, start = [], None
    for cp in range(0x110000):
        ok = unicodedata.category(chr(cp))[0] in "LM"
        if ok and start is None:
            start = cp
        elif not ok and start is not None:
            ranges.append((start, cp - 1))
            start = None
    cls = "".join(re.escape(chr(a)) if a == b else f"{re.escape(chr(a))}-{re.escape(chr(b))}" for a, b in ranges)
    joiners = re.escape(chr(0x200C) + chr(0x200D))
    return re.compile(f"[{cls}]+(?:[{joiners}]+[{cls}]+)*")


def token_bytes(tokenizer_json):
    """List: token id -> its bytes, as the ByteLevel decoder gives them (GPT-2 byte map; a token with a character outside
    the map, such as an added special token, gives its own UTF-8)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_of = {chr(c): b for b, c in zip(bs, cs)}
    t = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    strings = {i: s for s, i in t["model"]["vocab"].items()}
    strings.update({a["id"]: a["content"] for a in t["added_tokens"]})
    table = [b""] * (max(strings) + 1)
    for i, s in strings.items():
        table[i] = bytes(byte_of[c] for c in s) if all(c in byte_of for c in s) else s.encode("utf-8")
    return table


def measure(manifest_path, table, words_re):
    """Counts for one shard (see the module docstring)."""
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    folder = manifest_path.parent
    bin_path, idx_path = folder / Path(m["payload_uri"]).name, folder / Path(m["index_uri"]).name
    header = np.fromfile(bin_path, dtype="<i4", count=256)
    if header[0] != MAGIC or header[1] != VERSION or header[2] != m["token_count"]:
        raise SystemExit(f"{bin_path}: bad header")
    tokens = np.fromfile(bin_path, dtype="<u4", offset=HEADER_BYTES)
    starts = np.load(idx_path, allow_pickle=False)
    if starts[0] != 0 or starts[-1] != len(tokens) or len(starts) != m["doc_count"] + 1:
        raise SystemExit(f"{idx_path}: index does not match the manifest")
    if np.any(tokens[starts[1:] - 1] != m["eos_token_id"]):
        raise SystemExit(f"{bin_path}: a document does not end with EOS")
    c = {"docs": m["doc_count"], "tokens": m["token_count"], "text_tokens": m["token_count"] - m["doc_count"],
         "utf8_bytes": 0, "chars": 0, "words": 0, "replacement_chars": 0}
    for s, e in zip(starts[:-1].tolist(), starts[1:].tolist()):
        text = b"".join([table[i] for i in tokens[s:e - 1].tolist()]).decode("utf-8", errors="replace")
        text = unicodedata.normalize("NFC", text)
        c["utf8_bytes"] += len(text.encode("utf-8"))
        c["chars"] += len(text)
        c["words"] += len(words_re.findall(text))
        c["replacement_chars"] += text.count(chr(0xFFFD))
    return m, c


def ratios(c):
    return {"bytes_per_token": c["utf8_bytes"] / c["text_tokens"], "tokens_per_word": c["text_tokens"] / c["words"],
            "bytes_per_word": c["utf8_bytes"] / c["words"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json; its sha256 must be the manifests' one")
    ap.add_argument("--staged", required=True)
    ap.add_argument("--total", type=float, required=True)
    ap.add_argument("--floor", type=float, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    start = time.time()
    tok_sha = hashlib.sha256(Path(a.tokenizer).read_bytes()).hexdigest()
    table, words_re = token_bytes(a.tokenizer), word_pattern()
    staged = read_staged(a.staged)
    packs = {}
    for path in sorted(Path(a.shards_dir).rglob("*.json")):
        if path.name.endswith(".quality_report.json") or path.name.endswith("tokenizer.json"):
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        if m.get("schema_version") != "shard-v1" or m["split"] != a.split:
            continue
        if m["tokenizer_sha256"] != tok_sha:
            raise SystemExit(f"{path}: tokenizer {m['tokenizer_sha256']} is not {a.tokenizer} ({tok_sha})")
        t0 = time.time()
        m, c = measure(path, table, words_re)
        acc = packs.setdefault(m["pack_id"], defaultdict(int))
        for k, v in c.items():
            acc[k] += v
        print(f"{m['shard_id']}: docs {c['docs']:,} tokens {c['tokens']:,} bytes {c['utf8_bytes']:,} "
              f"words {c['words']:,} U+FFFD {c['replacement_chars']} ({time.time() - t0:.1f} s)")

    keys = ["docs", "tokens", "text_tokens", "utf8_bytes", "chars", "words"]
    rows = []
    for pack in sorted(packs):
        c = packs[pack]
        rows.append({"level": "pack", "lang": pack.split("-")[1], "packs": pack, "staged": pack in staged,
                     **{k: c[k] for k in keys}, **{k: f"{v:.3f}" for k, v in ratios(c).items()}})

    langs = [lang for lang in LANGS if any(p.split("-")[1] == lang for p in staged)]
    by_lang = {lang: defaultdict(int) for lang in langs}
    for pack, c in packs.items():
        if pack in staged:
            for k in keys:
                by_lang[pack.split("-")[1]][k] += c[k]
    measured = [lang for lang in langs if by_lang[lang]["tokens"]]
    unit_of = {"tokens": "tokens", "bytes": "utf8_bytes", "words": "words"}
    pct = {u: split({lg: by_lang[lg][key] for lg in measured}, langs, a.total, a.floor) for u, key in unit_of.items()}
    shown = {u: round_to_total(p) for u, p in pct.items()}
    # Share of the Indic bytes per batch each language gets under a split, over the measured languages only:
    # under a token split a language's bytes are its token points x bytes per token; under a word split, word points x
    # bytes per word; under a byte split, its byte points. Token points count EOS, so bytes per drawn token here.
    bpt = {lg: by_lang[lg]["utf8_bytes"] / by_lang[lg]["tokens"] for lg in measured}
    bpw = {lg: ratios(by_lang[lg])["bytes_per_word"] for lg in measured}

    def bytes_share(points, per_unit):
        b = {lg: points[lg] * per_unit[lg] for lg in measured}
        return {lg: 100 * v / sum(b.values()) for lg, v in b.items()}

    under = {"tokens": bytes_share(pct["tokens"], bpt), "words": bytes_share(pct["words"], bpw),
             "bytes": bytes_share(pct["bytes"], dict.fromkeys(measured, 1.0))}
    # Token percent of every batch that gives the byte split with today's tokenizer (floor-only languages keep their
    # floor in tokens: no bytes per token is measured for them).
    in_tokens = {lg: pct["bytes"][lg] / bpt[lg] for lg in measured}
    pool = sum(pct["bytes"][lg] for lg in measured)
    tokens_for_bytes = round_to_total({lg: (pool * in_tokens[lg] / sum(in_tokens.values()) if lg in measured
                                            else pct["bytes"][lg]) for lg in langs})
    for lang in langs:
        c = by_lang[lang]
        row = {"level": "lang", "lang": lang, "packs": " ".join(sorted(p for p in packs if p in staged
                                                                    and p.split("-")[1] == lang)) or "no shard",
               "staged": True, **{k: c[k] for k in keys}}
        if lang in measured:
            row.update({k: f"{v:.3f}" for k, v in ratios(c).items()})
            row.update({f"pct_of_indic_bytes_under_{u}_split": f"{under[u][lang]:.2f}" for u in unit_of})
            # floor: 0.3 points = floor/100 of every batch; passes over this sample per 1B training tokens at the floor,
            # and the largest run (tokens) that keeps the floor within 3 reads of this sample
            row["sample_passes_per_1B_at_floor"] = f"{a.floor / 100 * 1e9 / c['tokens']:.3f}"
            row["sample_passes_per_1B_at_token_share"] = f"{pct['tokens'][lang] / 100 * 1e9 / c['tokens']:.3f}"
            row["max_run_tokens_at_floor_3_reads"] = f"{3 * c['tokens'] / (a.floor / 100):.3e}"
        row.update({f"pct_by_{u}": f"{shown[u][lang]:.2f}" for u in unit_of})
        row["token_pct_for_byte_split"] = f"{tokens_for_bytes[lang]:.2f}"
        rows.append(row)

    fields = (["level", "lang", "packs", "staged"] + keys + ["bytes_per_token", "tokens_per_word", "bytes_per_word"]
              + [f"pct_by_{u}" for u in unit_of] + ["token_pct_for_byte_split"]
              + [f"pct_of_indic_bytes_under_{u}_split" for u in unit_of]
              + ["sample_passes_per_1B_at_floor", "sample_passes_per_1B_at_token_share",
                 "max_run_tokens_at_floor_3_reads"])
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print("\nlevel | lang | packs | " + " | ".join(keys) + " | bytes/token | tokens/word | bytes/word")
    for r in rows:
        print(" | ".join(str(r.get(k, "")) for k in ["level", "lang", "packs"] + keys
                         + ["bytes_per_token", "tokens_per_word", "bytes_per_word"]))
    print("\nlang | pct_by_tokens | pct_by_bytes | pct_by_words | % Indic bytes under token / byte / word split | "
          "token pct for byte split | sample passes per 1B at floor / at token share | max run at floor, 3 reads")
    for r in rows:
        if r["level"] == "lang":
            print(" | ".join(str(r.get(k, "")) for k in ["lang", "pct_by_tokens", "pct_by_bytes", "pct_by_words",
                                                          "pct_of_indic_bytes_under_tokens_split",
                                                          "pct_of_indic_bytes_under_bytes_split",
                                                          "pct_of_indic_bytes_under_words_split",
                                                          "token_pct_for_byte_split",
                                                          "sample_passes_per_1B_at_floor",
                                                          "sample_passes_per_1B_at_token_share",
                                                          "max_run_tokens_at_floor_3_reads"]))

    # Longer units for one language X: its tokens fall k-fold (k = 2, 3, or its tokens per word: word units).
    print("\nlonger units: % of the Indic bytes per batch for X (measured languages)")
    print("X | k | token split now | token split, csv kept | token split, recomputed | byte split (any unit)")
    for x in [lg for lg in ("hi", "mr", "ta", "sa") if lg in measured]:
        for name, k in (("2", 2.0), ("3", 3.0), ("word units", ratios(by_lang[x])["tokens_per_word"])):
            longer = dict(bpt, **{x: bpt[x] * k})
            kept = bytes_share(pct["tokens"], longer)[x]
            counts = {lg: by_lang[lg]["tokens"] / (k if lg == x else 1) for lg in measured}
            recomputed = bytes_share(split(counts, langs, a.total, a.floor), longer)[x]
            print(f"{x} | {name} ({k:.2f}) | {under['tokens'][x]:.2f} | {kept:.2f} | {recomputed:.2f} | "
                  f"{under['bytes'][x]:.2f}")
    print(f"\ntokenizer sha256 {tok_sha}; out {a.out}; wall time {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
