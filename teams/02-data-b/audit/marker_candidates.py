#!/usr/bin/env python3
"""marker_candidates.py - Lab 5 task 0 (b): a draft stop-word (marker-word) list for one language, for its reader.

Sourav's bn_marker_build.py (#1012) did this for Bengali against Assamese. For ta, te, kn and ml the check has no
other language of the same script yet, so there is no contrast text: the rules below only find the words that are
frequent and steady in every pack of the language. Whether a word is a function word, and what it means, is the
reader's call: the script writes no gloss and keeps no word on its own judgement.

  candidates  the CANDIDATES most frequent words, ranked by min(document share over the language's packs), Part_1 only
              (the Heldout parts stay untouched for validation). A word is rule_ok when:
                1. it has at least MIN_CP code points and no digit, and every letter is in the language's script;
                2. its document share is at least MIN_DF in every pack.
              No pack-agreement ratio (bn_marker_build.py's rule 4): in Tamil, ind-ta-sangraha-s has higher shares
              for nearly every word (longer documents), so a ratio drops the commonest words (மற்றும், ஒரு); ranking
              by the lowest share already asks for a word that is frequent in every pack.
              -> <lang>_marker_candidates.csv: word, code points, share per pack, rule_ok or the first rule failed,
                 and blank columns for the reader: keep (yes/no), gloss, note
  review      the candidates for the reader, .xlsx (keep drop-down; needs openpyxl) and .csv (UTF-8 with a BOM)
              -> <out-dir>/<lang>_stopword_review.xlsx and .csv (instructions are in the tracking issue)
  words       after the reader's review: the rule_ok words the reader marked keep=yes
              -> <lang>_marker_words.txt (the words_file format of lang_label_config.json markers)

  $PY marker_candidates.py candidates --lang ta --cap1-dir <CAP-1 packs>
  uv run --with pyarrow --with openpyxl python marker_candidates.py --out-dir <folder> review --lang ta
  $PY marker_candidates.py words --lang ta --reviewed <the reader's csv>
Counts only: words and document shares, never document text.
"""
import argparse
import csv
import unicodedata
from collections import Counter
from pathlib import Path

import lang_id
import lang_label_check as llc

HERE = Path(__file__).resolve().parent
CANDIDATES = 100
MIN_CP = 2
MIN_DF = 0.10


def doc_words(text, script):
    """Distinct words of a document wholly in the script (zero-width joiners allowed), split as lang_id.WORD does."""
    out = set()
    for w in lang_id.WORD.findall(unicodedata.normalize("NFC", text or "")):
        if all(lang_id.in_script(ch, script) or ch in "\u200c\u200d" for ch in w):  # ZWNJ/ZWJ: Malayalam chillu etc.
            out.add(w)
    return out


def shares(texts, script):
    df = Counter()
    for t in texts:
        df.update(doc_words(t, script))
    return {w: n / len(texts) for w, n in df.items()}, len(texts)


def rule(word, pack_shares):
    if len(word) < MIN_CP or any(unicodedata.category(c) == "Nd" for c in word):
        return f"1: under {MIN_CP} code points or a digit"
    if min(pack_shares) < MIN_DF:
        return f"2: share under {MIN_DF} in a pack"
    return "rule_ok"


def candidates(cfg, lang, cap1_dir, out_dir):
    script = cfg["lang_script"][lang]
    packs = [p for p, lg in cfg["packs"].items() if lg == lang]
    per_pack = {}
    for p in packs:
        texts = list(llc.read_texts(sorted((cap1_dir / p).glob("Part_1/*.parquet"))).values())
        per_pack[p], n = shares(texts, script)
        print(f"{p}: {n} Part_1 documents")
    vocab = set.intersection(*(set(s) for s in per_pack.values()))
    ranked = sorted(vocab, key=lambda w: (-min(per_pack[p][w] for p in packs), w))[:CANDIDATES]
    rows = []
    for rank, w in enumerate(ranked, 1):
        sh = [per_pack[p][w] for p in packs]
        rows.append({"rank": rank, "word": w, "code_points": len(w),
                     **{f"share_{p}": f"{s:.3f}" for p, s in zip(packs, sh)}, "rule": rule(w, sh),
                     "keep": "", "gloss": "", "note": ""})
    cols = ["rank", "word", "code_points"] + [f"share_{p}" for p in packs] + ["rule", "keep", "gloss", "note"]
    llc.write_csv(out_dir / f"{lang}_marker_candidates.csv", rows, cols)
    print(f"{sum(r['rule'] == 'rule_ok' for r in rows)} of {len(rows)} candidates pass the rules")
    return rows


def review(lang, out_dir, candidates_dir=HERE):
    from openpyxl import Workbook  # noqa: PLC0415
    from openpyxl.styles import Alignment, Font  # noqa: PLC0415
    from openpyxl.worksheet.datavalidation import DataValidation  # noqa: PLC0415
    rows = llc.read_csv(candidates_dir / f"{lang}_marker_candidates.csv")
    share_cols = [c for c in rows[0] if c.startswith("share_")]
    wb = Workbook()
    ws = wb.active
    ws.title = f"{lang} words"
    cols = ["rank", "word"] + share_cols + ["rule", "keep", "gloss", "note"]
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append([r[c] for c in cols])
    for i, w in enumerate([6, 16] + [22] * len(share_cols) + [30, 8, 30, 40]):
        ws.column_dimensions[chr(65 + i)].width = w
    for row in ws.iter_rows(min_row=1):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    keep_col = chr(65 + cols.index("keep"))
    dv = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"{keep_col}2:{keep_col}{len(rows) + 50}")
    out = out_dir / f"{lang}_stopword_review.xlsx"
    wb.save(out)
    print(f"wrote {out} ({len(rows)} words)")
    with open(out.with_suffix(".csv"), "w", encoding="utf-8-sig", newline="") as f:  # BOM: Indic text in Excel
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out.with_suffix('.csv')} ({len(rows)} words)")


def words(lang, reviewed, out_dir):
    rows = llc.read_csv(reviewed)
    kept = [r["word"] for r in rows if r["rule"] == "rule_ok" and r.get("keep", "").strip().lower() == "yes"]
    lines = [f"# {lang} marker words, built by marker_candidates.py and kept by the {lang} reader; do not edit by hand"]
    (out_dir / f"{lang}_marker_words.txt").write_text("\n".join(lines + kept) + "\n", encoding="utf-8")
    print(f"wrote {out_dir / f'{lang}_marker_words.txt'} ({len(kept)} words)")
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=HERE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--lang", required=True)
    c.add_argument("--cap1-dir", type=Path, required=True)
    r = sub.add_parser("review")
    r.add_argument("--lang", required=True)
    r.add_argument("--candidates-dir", type=Path, default=HERE, help="where candidates wrote its csv")
    w = sub.add_parser("words")
    w.add_argument("--lang", required=True)
    w.add_argument("--reviewed", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "candidates":
        candidates(lang_id.load_config(), a.lang, a.cap1_dir, a.out_dir)
    elif a.cmd == "review":
        review(a.lang, a.out_dir, a.candidates_dir)
    else:
        words(a.lang, a.reviewed, a.out_dir)


if __name__ == "__main__":
    main()
