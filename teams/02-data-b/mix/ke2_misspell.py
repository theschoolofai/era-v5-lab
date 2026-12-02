"""KE2 R6 draft: Hindi and Sanskrit misspelling pairs (wrong,right) from the #923 word counts.

Input: out/word_freq_<lang>.csv from word_cost.py (FineWeb-2 public, train split, first 100k docs).
A pair is two native words that differ by ONE typical spelling slip, where the "right" word is
at least --ratio times as frequent as the "wrong" one. Slips tried (both directions; most frequent misspellings first, at most 2 per right word and 30% per kind):
nukta (़), chandrabindu/anusvara (ँ/ं), short/long vowel (ि/ी, ु/ू, इ/ई, उ/ऊ),
sibilant (श/ष/स), ण/न, ब/व, halant (्) dropped, ऋ/ृ vs रि.
Rule-generated: every pair still needs a reader. Licence: counts derived from FineWeb-2 (ODC-By 1.0).
Run:  python ke2_misspell.py --out out --n 120
"""
import argparse, csv, json, os, unicodedata as ud
SWAPS = [("़", "", "nukta"), ("ँ", "ं", "chandrabindu"), ("ि", "ी", "vowel_length"),
         ("ु", "ू", "vowel_length"), ("इ", "ई", "vowel_length"), ("उ", "ऊ", "vowel_length"),
         ("श", "ष", "sibilant"), ("ष", "स", "sibilant"), ("श", "स", "sibilant"),
         ("ण", "न", "na_nna"), ("ब", "व", "ba_va"), ("्", "", "halant"),
         ("ृ", "रि", "ri"), ("ऋ", "रि", "ri")]
NUKTA_OK = set("\u0915\u0916\u0917\u091c\u0921\u0922\u092b")  # nukta only goes on these
NUKTA = {"क़": "क", "ख़": "ख", "ग़": "ग", "ज़": "ज", "ड़": "ड",
         "ढ़": "ढ", "फ़": "फ", "य़": "य"}

def edits(w):
    """Yield (variant, kind) for every one-slip variant of w."""
    d = ud.normalize("NFD", w)
    for a, b, k in SWAPS:
        for x, y in ((a, b), (b, a)):
            if not x:
                continue
            i = d.find(x)
            while i >= 0:
                v = d[:i] + y + d[i + len(x):]
                if v and v != d and not (k == "nukta" and y and (i == 0 or d[i - 1] not in NUKTA_OK)):
                    yield ud.normalize("NFC", v), k
                i = d.find(x, i + 1)

def run(lang, out, n, ratio, min_wrong, min_right):
    freq = {}
    with open(os.path.join(out, f"word_freq_{lang}.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            freq[ud.normalize("NFC", r["word"])] = freq.get(ud.normalize("NFC", r["word"]), 0) + int(r["count"])
    pairs, seen = [], set()
    for w, c in freq.items():
        if c < min_wrong or len(w) < 4:
            continue
        for v, k in edits(w):
            cv = freq.get(v, 0)
            if cv >= min_right and cv >= ratio * c and (w, v) not in seen:
                seen.add((w, v))
                pairs.append((w, v, k, c, cv))
    pairs.sort(key=lambda p: -p[3])  # most common misspellings first
    kinds, rows, cap = {}, [], max(1, int(0.3 * n))
    for p in pairs:  # at most 2 wrong forms per right word and 30% per kind, keeps the list varied
        if sum(1 for q in rows if q[1] == p[1]) >= 2 or kinds.get(p[2], 0) >= cap:
            continue
        rows.append(p)
        kinds[p[2]] = kinds.get(p[2], 0) + 1
        if len(rows) >= n:
            break
    return rows, len(pairs), kinds

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out"); ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--ratio", type=float, default=20); ap.add_argument("--min-wrong", type=int, default=3)
    ap.add_argument("--min-right", type=int, default=200); ap.add_argument("--langs", default="hi,sa")
    a = ap.parse_args()
    for lang in a.langs.split(","):
        rows, total, kinds = run(lang, a.out, a.n, a.ratio, a.min_wrong, a.min_right)
        print(lang, json.dumps(dict(candidates=total, kept=len(rows), kinds=kinds)))
        with open(f"ke2_misspell_{lang}.tsv", "w", encoding="utf-8") as f:
            f.write("wrong\tright\tlang\tkind\twrong_count\tright_count\tsource\tlicence\tcheck\tok (y/n)\tnote\n")
            for w, v, k, c, cv in rows:
                f.write(f"{w}\t{v}\t{lang}\t{k}\t{c}\t{cv}\tfw2-public word counts (#923), rule\tODC-By-1.0 (FineWeb-2)\tread\t\t\n")
