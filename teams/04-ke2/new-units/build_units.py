"""Build the frozen new-unit lists for KE2 design task 3 (Lab 5) from Teams 1 and 2's answers to our request.

A new unit is a word or name that is NOT one unit of the frozen p1536 tokenizer, written with a leading space (as it
appears inside a sentence) and at most 32 bytes (the KAS v2 limit). Each set takes up to --n units, sampled with a
fixed seed from its source file, so every model is tested on the same units. The sha256 of every source is recorded.

Sets (sources are files in this repository):
  en_names      Team 1 R4, teams/01-data-a/ke2/results/r4/names_en.csv (people and places, Wikidata, CC0)
  <lang>_rare   Team 2 R1/R5, teams/02-data-b/mix/ke2_words_v1.csv, kind rare_1_10 (count 1 to 10), hi mr bn ta sa
  <lang>_names  Team 2 R4, teams/02-data-b/mix/ke2_names_hi_sa_mr_v1.csv, hi and sa (mr waits for a Marathi reader)

It also counts how often the 32-byte cap bites: the share of each language's top-3,000 words (and of its long-word
list) that are over 32 bytes with a leading space, so they can never be one unit under the cap.

    python build_units.py --out units_lab5_v1.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
TABLE = TEAMS / "04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
NAMES_EN = TEAMS / "01-data-a/ke2/results/r4/names_en.csv"
WORDS = TEAMS / "02-data-b/mix/ke2_words_v1.csv"
NAMES_IN = TEAMS / "02-data-b/mix/ke2_names_hi_sa_mr_v1.csv"
LANGS = ("hi", "mr", "bn", "ta", "sa")
MAX_BYTES = 32


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return list(csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf8"))))


def vocabulary():
    with np.load(TABLE, allow_pickle=False) as z:
        b, n = z["bytes"], z["lengths"]
        return {b[i, :int(n[i])].tobytes() for i in range(len(n))}, str(z["table_sha256"])


def pick(candidates, known, n, seed):
    """Unique candidates as ' ' + text in UTF-8, 1..32 bytes, not one p1536 unit; a fixed-seed sample of n."""
    seen, ok = set(), []
    for text in candidates:
        u = (" " + text.strip()).encode("utf8")
        if text.strip() and len(u) <= MAX_BYTES and u not in known and u not in seen:
            seen.add(u)
            ok.append(u)
    ok.sort()
    random.Random(seed).shuffle(ok)
    return ok[:n], len(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "units_lab5_v1.json"))
    a = ap.parse_args()

    known, table_sha = vocabulary()
    sets, available = {}, {}
    en = [r["name"] for r in rows(NAMES_EN) if r["type"] in ("person", "place")]
    sets["en_names"], available["en_names"] = pick(en, known, a.n, a.seed)

    words = rows(WORDS)
    cap = {}
    for lang in LANGS:
        rare = [r["word"] for r in words if r["lang"] == lang and r["kind"] == "rare_1_10"]
        sets[f"{lang}_rare"], available[f"{lang}_rare"] = pick(rare, known, a.n, a.seed)
        top = [r["word"] for r in words if r["lang"] == lang and r["kind"] == "top3000"]
        long_ = [r["word"] for r in words if r["lang"] == lang and r["kind"] == "long_gt32"]
        over = lambda ws: sum(len((" " + w).encode("utf8")) > MAX_BYTES for w in ws)
        cap[lang] = {"top3000_over_32_bytes": [over(top), len(top)], "long_list_over_32_bytes": [over(long_), len(long_)],
                     "top3000_already_one_unit": sum((" " + w).encode("utf8") in known for w in top)}

    names = rows(NAMES_IN)
    for lang in ("hi", "sa"):
        cand = [r["name_deva"] for r in names if r["lang"] == lang and r["kind"] in ("person", "place")]
        sets[f"{lang}_names"], available[f"{lang}_names"] = pick(cand, known, a.n, a.seed)

    out = {"rule": "' ' + text, UTF-8, 1 to 32 bytes, not one p1536 unit; unique; sorted, then shuffled with "
                   f"random.Random({a.seed}); first {a.n}",
           "tokenizer_table_sha256": table_sha,
           "sources": {str(p.relative_to(TEAMS)).replace("\\", "/"): sha256(p) for p in (TABLE, NAMES_EN, WORDS, NAMES_IN)},
           "available": available, "cap_32_bytes": cap,
           "sets": {k: [u.hex() for u in v] for k, v in sets.items()}}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print(f"wrote {a.out}  sha256 {sha256(a.out)}")
    for k, v in sets.items():
        lens = [len(u) for u in v]
        print(f"  {k:10s} {len(v):4d} of {available[k]:6,d} available, {min(lens)}-{max(lens)} bytes, "
              f"e.g. {v[0].decode()!r}")
    for lang, c in cap.items():
        t, l = c["top3000_over_32_bytes"], c["long_list_over_32_bytes"]
        print(f"  cap {lang}: top-3,000 words over 32 bytes {t[0]}/{t[1]}; long list {l[0]}/{l[1]}; "
              f"top-3,000 already one unit {c['top3000_already_one_unit']}")


if __name__ == "__main__":
    main()
