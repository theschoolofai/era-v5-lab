"""Data B design task 2: what does a word cost (bytes per word) for hi, mr, bn, ta, sa.

Input: public FineWeb-2 (HuggingFaceFW/fineweb-2), the source of the fw2 packs, train split.
Reads the train parquet files of each language in name order, row group by row group, and stops
after --docs documents, so the run is repeatable.

Word = a run of characters between whitespace / Unicode punctuation (P*) / symbols (S*).
ZWJ/ZWNJ stay inside words. A hyphen splits a word (hyphenated compounds count as parts).
"Native" word = has at least one letter or mark (L*, M*) in the language's script block, and no
letter or mark from another script. Digits can sit inside a word but never make it native, so
words made only of digits (ASCII or native, e.g. U+0966-096F) are not counted.
Devanagari (hi, mr, sa): words whose only outside characters are Vedic Extensions (U+1CD0-1CFF) or
Devanagari Extended (U+A8E0-A8FF) are counted apart (vedic_words), not in the main numbers.

--ke2 also writes out/ke2_words_v1.csv (KE2 R1/R5): top 3000 words per language, 200 rare words
(count 1 to 10, seeded sample) and 200 long words (>32 bytes, count >= 2). A word with 5 or more
digits is never written to it (keeps phone-number-like strings out).

Run:  pip install -q regex pyarrow huggingface_hub
      python word_cost.py --docs 100000 --out out --ke2
"""
import argparse, collections, csv, hashlib, io, json, os, random, sys, time
import regex
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

DATASET, SPLIT_NAME = "HuggingFaceFW/fineweb-2", "train"
LANGS = {  # lang: (fineweb-2 config, script block lo, hi)
    "hi": ("hin_Deva", 0x0900, 0x097F),
    "mr": ("mar_Deva", 0x0900, 0x097F),
    "sa": ("san_Deva", 0x0900, 0x097F),
    "bn": ("ben_Beng", 0x0980, 0x09FF),
    "ta": ("tam_Taml", 0x0B80, 0x0BFF),
}
VEDIC = [(0x1CD0, 0x1CFF), (0xA8E0, 0xA8FF)]  # Vedic Extensions, Devanagari Extended
SPLIT = regex.compile(r"[\s\p{P}\p{S}]+")
LETTER = regex.compile(r"\p{L}|\p{M}")
DIGIT = regex.compile(r"\p{Nd}")
JOINERS = "‌‍"
EDGES = [8, 16, 24, 32, 48, 64, 96, 128]
KE2 = dict(top=3000, rare=200, rare_pool=300, rare_counts=[1, 10], long=200, long_pool=300,
           long_min_bytes=33, long_min_count=2, seed=0, max_digits=4, lane="fw2-public")

def classify(w, lo, hi, vedic_ok):
    """'native', 'vedic' (native but for Vedic/Devanagari Extended marks), 'digits' (no letter), or 'other'."""
    has = ved = False
    for ch in w:
        o = ord(ch)
        is_l = bool(LETTER.match(ch))
        if lo <= o <= hi:
            if is_l:
                has = True
        elif ch in JOINERS:
            continue
        elif vedic_ok and any(a <= o <= b for a, b in VEDIC):
            ved = True
        elif is_l:
            return "other"  # letter or mark from another script
        # digits / other non-letters outside the block: allowed, do not make the word native
    if not has:
        return "digits" if not LETTER.search(w) else "other"
    return "vedic" if ved else "native"

def docs_for(cfg, n):
    fs = HfFileSystem()
    files = sorted(fs.ls(f"datasets/{DATASET}/data/{cfg}/{SPLIT_NAME}", detail=False))
    got = 0
    for f in files:
        with fs.open(f, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.num_row_groups):
                for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                    yield t
                    got += 1
                    if got >= n:
                        return

def q(sorted_counts, total, p):
    k, acc = p * total, 0
    for L, c in sorted_counts:
        acc += c
        if acc >= k:
            return L
    return sorted_counts[-1][0]

def run(lang, n, out):
    cfg, lo, hi = LANGS[lang]
    vedic_ok = lo == 0x0900
    t0 = time.time()
    freq, vedic = collections.Counter(), collections.Counter()
    ndocs = nbytes = other = digits = 0
    for text in docs_for(cfg, n):
        ndocs += 1
        nbytes += len(text.encode("utf-8"))
        for w in SPLIT.split(text):
            if not w:
                continue
            k = classify(w, lo, hi, vedic_ok)
            if k == "native":
                freq[w] += 1
            elif k == "vedic":
                vedic[w] += 1
            elif k == "digits":
                digits += 1
            else:
                other += 1
    blen = collections.Counter()
    for w, c in freq.items():
        blen[len(w.encode("utf-8"))] += c
    sc = sorted(blen.items())
    ntok = sum(blen.values())
    wbytes = sum(L * c for L, c in sc)
    def share_tok(th): return sum(c for L, c in sc if L > th) / ntok
    def share_byt(th): return sum(L * c for L, c in sc if L > th) / wbytes
    def share_typ(th):
        ws = [w for w in freq if len(w.encode()) > th]
        return len(ws) / len(freq), (sum(1 for w in ws if freq[w] == 1) / len(ws) if ws else 0)
    hist, prev = [], 0
    for e in EDGES + [10**9]:
        c = sum(cc for L, cc in sc if prev < L <= e)
        hist.append([f"{prev+1}-{e}" if e < 10**9 else f">{prev}", c, round(100 * c / ntok, 3)])
        prev = e
    t32, h32 = share_typ(32); t64, h64 = share_typ(64)
    chars = sum(len(w) * c for w, c in freq.items())
    vt = sum(vedic.values())
    row = dict(lang=lang, config=cfg, split=SPLIT_NAME, docs=ndocs, text_MB=round(nbytes / 1e6, 1),
               native_words=ntok, distinct=len(freq), other_script_words=other, digit_only_words=digits,
               vedic_words=vt, vedic_distinct=len(vedic),
               pct_vedic_of_native=round(100 * vt / ntok, 4) if vedic_ok else None,
               bytes_per_char=round(wbytes / chars, 3),
               mean_bytes=round(wbytes / ntok, 2), median=q(sc, ntok, .5), p90=q(sc, ntok, .9),
               p99=q(sc, ntok, .99), p999=q(sc, ntok, .999), max=sc[-1][0],
               pct_words_gt16=round(100 * share_tok(16), 3),
               pct_words_gt32=round(100 * share_tok(32), 3),
               pct_words_gt64=round(100 * share_tok(64), 4),
               pct_wordbytes_gt32=round(100 * share_byt(32), 3),
               pct_wordbytes_gt64=round(100 * share_byt(64), 4),
               pct_types_gt32=round(100 * t32, 2), pct_hapax_among_types_gt32=round(100 * h32, 1),
               pct_types_gt64=round(100 * t64, 3), pct_hapax_among_types_gt64=round(100 * h64, 1),
               seconds=round(time.time() - t0))
    longest = sorted((w for w in freq if freq[w] >= 3), key=lambda w: -len(w.encode()))[:15]
    row["long_frequent"] = [[w, len(w.encode()), freq[w]] for w in longest]
    row["hist"] = hist
    with open(os.path.join(out, f"word_freq_{lang}.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["word", "count", "lang", "bytes"])
        for w, c in freq.most_common():
            wr.writerow([w, c, lang, len(w.encode())])
    return row, freq

def ke2_rows(lang, freq):
    """KE2 R1/R5 rows for one language, from the native-word counts."""
    ok = [(w, c, len(w.encode())) for w, c in freq.most_common() if len(DIGIT.findall(w)) <= KE2["max_digits"]]
    lo_c, hi_c = KE2["rare_counts"]
    rare = [r for r in ok if lo_c <= r[1] <= hi_c]
    rare = random.Random(KE2["seed"]).sample(rare, min(KE2["rare_pool"], len(rare)))[:KE2["rare"]]
    lng = [r for r in ok if r[2] >= KE2["long_min_bytes"] and r[1] >= KE2["long_min_count"]][:KE2["long_pool"]][:KE2["long"]]
    out = [[w, c, lang, KE2["lane"], b, "top3000"] for w, c, b in ok[:KE2["top"]]]
    out += [[w, c, lang, KE2["lane"], b, "rare_1_10"] for w, c, b in rare]
    out += [[w, c, lang, KE2["lane"], b, "long_gt32"] for w, c, b in lng]
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=100000)
    ap.add_argument("--langs", default="hi,mr,bn,ta,sa")
    ap.add_argument("--out", default="out")
    ap.add_argument("--ke2", action="store_true", help="also write ke2_words_v1.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, ke2 = [], []
    for lang in a.langs.split(","):
        r, freq = run(lang, a.docs, a.out); rows.append(r)
        if a.ke2:
            ke2 += ke2_rows(lang, freq)
        print(json.dumps({k: v for k, v in r.items() if k not in ("hist", "long_frequent")}, ensure_ascii=False), flush=True)
    meta = dict(script="word_cost.py", command="python " + " ".join(sys.argv), dataset=DATASET, split=SPLIT_NAME,
                docs_cap=a.docs, read_order="train parquet files in name order, row groups in order, first docs_cap docs",
                langs={l: dict(config=LANGS[l][0], block=[hex(LANGS[l][1]), hex(LANGS[l][2])]) for l in a.langs.split(",")},
                vedic_ranges=[[hex(x), hex(y)] for x, y in VEDIC], edges=EDGES,
                word_rule="split on [\\s\\p{P}\\p{S}]+; native = >=1 L/M in block, no L/M from another script; digits never make a word native",
                ke2=KE2 if a.ke2 else None, total_seconds=sum(r["seconds"] for r in rows))
    if a.ke2:
        b = io.StringIO(); w = csv.writer(b, lineterminator="\n")
        w.writerow(["word", "count", "lang", "lane", "bytes", "kind"]); w.writerows(ke2)
        s = b.getvalue().encode("utf-8")
        open(os.path.join(a.out, "ke2_words_v1.csv"), "wb").write(s)
        meta["ke2_csv"] = dict(rows=len(ke2), bytes=len(s), sha256=hashlib.sha256(s).hexdigest(),
                               digit_only_rows=sum(1 for r in ke2 if not LETTER.search(r[0])))
        print("ke2_words_v1.csv", json.dumps(meta["ke2_csv"]), flush=True)
    json.dump(dict(meta=meta, results=rows), open(os.path.join(a.out, "word_cost.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("total_seconds", meta["total_seconds"], flush=True)
