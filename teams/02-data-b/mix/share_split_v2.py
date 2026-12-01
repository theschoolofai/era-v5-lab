#!/usr/bin/env python3
"""share_split_v2.py - split the 8% native Indic share of every batch across languages, on the corpus-v1 staged packs.

Purpose. Writes the per-language split file Team 6's loader reads (indic_share_v2.md). Same rule as share_split.py
(v1, 16 Nov): each language gets --floor points of --total, the rest goes in proportion to its shard tokens.
Changes from v1, after TSAI's ruling in CAP (28 Nov 19:07 UTC):
  - only the packs in --staged count (corpus v1 drops ind-hi-hplt); a shard of a pack that is not staged is ignored;
  - the translated sangraha-s packs count inside the 8% (v1 left them out); their tokens are also in translated_tokens;
  - every language with a staged pack gets the floor, also when no staged pack of it has a shard yet (ml, or): it gets
    the floor only, and its packs are listed in staged_without_shard (v1 gave such a language 0);
  - the 2-decimal column is rounded so that it adds up to --total exactly (largest remainder; v1's added up to 7.99).

Inputs. --shards-dir: a folder searched (recursively) for shard manifests <shard_id>.json (shard-v1). Only manifests are
read, no text. Only shards of --split (default train) count. Every manifest must name --tokenizer-sha256.
--staged: a text file, one pack id per line (staged_corpus_v1_indic.txt). --compare (optional): indic_share_v1.csv.

Output. --out CSV. The first five columns keep v1's names and meaning: lang, packs (packs whose shard tokens are counted),
native_tokens (native-script tokens counted in the 8%, translated packs included), share_of_native_tokens,
share_of_batch_pct (percent of every batch, sums to --total). New columns at the end: source, translated_tokens,
staged_without_shard, share_of_batch_pct_unrounded, share_of_batch_pct_v1_sample_v0 (v1's value, 16 Nov).

Command (sample-v0 shards of 16 Nov, the interim run; the same command reruns on the corpus-v1 shards):
  python3 -I share_split_v2.py --shards-dir <shards> --staged staged_corpus_v1_indic.txt \
      --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --total 8 --floor 0.3 \
      --compare indic_share_v1.csv --out indic_share_v2.csv
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

LANGS = ["hi", "bn", "te", "kn", "ta", "mr", "gu", "sa", "ml", "or"]   # v1's row order
TRANSLATED = "-sangraha-s"                                            # pack_id ending of the translated packs (#212)


def split(counts, langs, total, floor):
    """Points of `total` per language in `langs`: `floor` each, the rest in proportion to `counts` (a language with no
    count gets the floor only)."""
    rest = total - floor * len(langs)
    if rest < 0:
        raise SystemExit(f"floor {floor} x {len(langs)} languages is more than the total {total}")
    measured = sum(counts.get(lang, 0) for lang in langs)
    if measured == 0:
        raise SystemExit("no counted tokens in any staged pack")
    return {lang: floor + rest * counts.get(lang, 0) / measured for lang in langs}


def round_to_total(shares, decimals=2):
    """Round each share to `decimals` so that the rounded values add up to the rounded sum (largest remainder)."""
    unit = 10 ** decimals
    exact = {k: round(v * unit, 6) for k, v in shares.items()}   # round(): 0.3 * 100 is 30.000000000000004
    down = {k: int(v) for k, v in exact.items()}
    missing = round(sum(exact.values())) - sum(down.values())
    for k in sorted(exact, key=lambda k: exact[k] - down[k], reverse=True)[:missing]:
        down[k] += 1
    return {k: v / unit for k, v in down.items()}


def read_staged(path):
    packs = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    packs = [p for p in packs if p and not p.startswith("#")]
    for p in packs:
        if not p.startswith("ind-") or p.split("-")[1] not in LANGS:
            raise SystemExit(f"{path}: {p} is not an ind-<lang>-... pack of {LANGS}")
    return packs


def read_shards(shards_dir, staged, split_name, tokenizer_sha256):
    """tokens per staged pack, shards seen per pack, ignored shards, dataset versions."""
    tokens, n_shards, ignored, versions, seen = defaultdict(int), defaultdict(int), [], set(), set()
    for path in sorted(Path(shards_dir).rglob("*.json")):
        if path.name.endswith(".quality_report.json"):
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        if m.get("schema_version") != "shard-v1":
            continue
        if m["shard_id"] in seen:
            raise SystemExit(f"{path}: shard {m['shard_id']} appears twice")
        seen.add(m["shard_id"])
        if m["tokenizer_sha256"] != tokenizer_sha256:
            raise SystemExit(f"{path}: tokenizer {m['tokenizer_sha256']} is not {tokenizer_sha256}")
        if m["split"] != split_name or m["pack_id"] not in staged:
            ignored.append(f"{m['shard_id']} ({'split ' + m['split'] if m['split'] != split_name else 'not staged'})")
            continue
        if m["language"] != m["pack_id"].split("-")[1]:
            raise SystemExit(f"{path}: language {m['language']} does not match pack {m['pack_id']}")
        tokens[m["pack_id"]] += m["token_count"]
        n_shards[m["pack_id"]] += 1
        versions.add(str(m.get("dataset_version")))
    return tokens, n_shards, ignored, versions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--staged", required=True, help="text file: one staged pack id per line")
    ap.add_argument("--tokenizer-sha256", required=True, help="the frozen sha256; the script stops on a mismatch")
    ap.add_argument("--total", type=float, required=True, help="native Indic share of every batch, in percent")
    ap.add_argument("--floor", type=float, required=True, help="points of the total for each staged language")
    ap.add_argument("--split", default="train", help="shard split to count (default train)")
    ap.add_argument("--compare", help="indic_share_v1.csv: its share_of_batch_pct goes in the last column")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    start = time.time()
    staged = read_staged(a.staged)
    tokens, n_shards, ignored, versions = read_shards(a.shards_dir, set(staged), a.split, a.tokenizer_sha256)
    langs = [lang for lang in LANGS if any(p.split("-")[1] == lang for p in staged)]
    by_lang = defaultdict(int)
    for pack, n in tokens.items():
        by_lang[pack.split("-")[1]] += n
    shares = split(by_lang, langs, a.total, a.floor)
    rounded = round_to_total(shares)
    old = {}
    if a.compare:
        with open(a.compare, encoding="utf-8") as f:
            old = {r["lang"]: r["share_of_batch_pct"] for r in csv.DictReader(f)}
    with_shard = [p for p in staged if p in tokens]
    source = (f"dataset_version={'+'.join(sorted(versions))} shards of the corpus-v1 staged packs "
              f"({len(with_shard)} of {len(staged)} staged packs have a shard)")
    if "sample" in versions or len(with_shard) < len(staged):    # sample v0 = TSAI's rehearsal shards of 16 Nov
        source += "; interim: rerun on the corpus-v1 shards"
    native = sum(by_lang.values())
    rows = []
    for lang in langs:
        mine = [p for p in staged if p.split("-")[1] == lang]
        counted = sorted(p for p in mine if p in tokens)
        rows.append({"lang": lang, "packs": " ".join(counted) or "no shard", "native_tokens": by_lang[lang],
                     "share_of_native_tokens": f"{by_lang[lang] / native:.2%}",
                     "share_of_batch_pct": f"{rounded[lang]:.2f}", "source": source,
                     "translated_tokens": sum(tokens[p] for p in counted if p.endswith(TRANSLATED)),
                     "staged_without_shard": " ".join(sorted(p for p in mine if p not in tokens)),
                     "share_of_batch_pct_unrounded": f"{shares[lang]:.6f}",
                     "share_of_batch_pct_v1_sample_v0": old.get(lang, "")})
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    show = ["lang", "native_tokens", "translated_tokens", "share_of_native_tokens", "share_of_batch_pct",
            "share_of_batch_pct_v1_sample_v0", "staged_without_shard"]
    print(" | ".join(show))
    for r in rows:
        print(" | ".join(str(r[k]) for k in show))
    print(f"source: {source}")
    print(f"ignored shards: {', '.join(ignored) or 'none'}")
    print(f"tokens counted {native:,} (translated {sum(r['translated_tokens'] for r in rows):,}); "
          f"sum of share_of_batch_pct {sum(rounded.values()):.2f} (unrounded {sum(shares.values()):.6f})")
    print(f"wall time {time.time() - start:.2f} s")


if __name__ == "__main__":
    main()
