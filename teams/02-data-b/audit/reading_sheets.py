#!/usr/bin/env python3
"""reading_sheets.py - Lab 5 task 0 (c): the reading sheets, one per language, for the readers' confusion table.

Each sheet holds about 100 documents of one language's CAP-1 packs (Part_1 and Heldout together):
  random   n_random documents drawn with a fixed seed from every judged document of the language (not 'short'),
           so the confusion table gets an unbiased error rate
  flagged  n_flagged more where a rule flags the document (reasons() below): a model names another language, the
           marker words do, a vote is split, the text is mostly another script, or it is Latin-heavy. Picked round-robin
           over the reasons and the packs, so no single case fills the sheet.
The two are shuffled together. The reader's sheet has no model output and no reason: the reading is blind.

Outputs, in --out-dir (outside the repo: the sheets hold document text, which is never committed):
  to_share/<lang>_reading_sheet.xlsx  for the reader: row, doc_id, chars, text, and the blank columns language,
                             mixed_with, mostly_english, romanised, notes, with drop-downs. The instructions are in the
                             tracking issue, the same for every language.
  to_share/<lang>_reading_sheet.csv   the same sheet as CSV (UTF-8 with a byte-order mark, for Excel)
  keys_do_not_share/<lang>_sheet_key.csv  not for the reader (with shown_sha256, the SHA-256 of the text the reader saw,
                             so labels can always be matched to the exact text even if max_chars or the cut changes): each row's pack, part, sample, reasons and both models' votes.
                             IDs, labels and numbers only, so it can be committed with the readers' labels later.
  keys_do_not_share/sheets_summary.csv  per language: documents, random, flagged, Part_1 / Heldout, flagged by reason

A flagged document is taken only if the excerpt the reader sees is still flagged (the reasons may come from text past
the cut), and the key holds the tools' results on that excerpt (ex_ columns) next to the whole-document ones, so the
reader and the tools are scored on the same text.

Run after `lang_label_check.py run` (its --work-dir has one <pack>_lang.csv per pack). Needs fasttext and pyarrow (the
IndicLID environment of ../romanised) and openpyxl for the .xlsx (without it only the CSV is written):
  $PY reading_sheets.py --cap1-dir <CAP-1 packs> --work-dir <run's work dir> \
      --out-dir <private folder> [--langs hi,bn,ta,te,kn,ml] [--n-random 50 --n-flagged 50 --max-chars 1500]
"""
import argparse
import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

import lang_id
import lang_label_check as llc

READER_COLS = ["row", "doc_id", "chars", "text", "language", "mixed_with", "mostly_english", "romanised", "notes"]
JUDGED = ["verdict", "lid_lang", "lid_label", "vote_share", "lid2_lang", "lid2_label", "lid2_share", "marker_lang",
          "script_share", "latin_share", "letters"]
# The key: whole-document results (from the run, used to pick) and ex_ results on the excerpt the reader sees (used to
# score the reader against the tools, so both judge the same text).
KEY_COLS = (["row", "doc_id", "pack", "part", "sample", "reasons", "cut", "chars", "shown_chars", "shown_sha256"] + JUDGED
            + ["ex_reasons"] + [f"ex_{c}" for c in JUDGED])
REASONS = ("indiclid_other", "glotlid_other", "markers_other", "split_vote", "other_script", "latin_heavy")


def num(x, default=1.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def reasons(r, cfg):
    """Why a document is worth a reader's time, by rule (empty list: nothing flags it). Thresholds from the config."""
    lang, s = r["pack_lang"], cfg["sheets"]
    out = []
    if r["verdict"] != "other_script":
        if r["lid_lang"] and r["lid_lang"] != lang:
            out.append("indiclid_other")
        if r.get("lid2_lang") and r["lid2_lang"] != lang:
            out.append("glotlid_other")
        if r["marker_lang"] not in ("", "unknown", lang):
            out.append("markers_other")
        if num(r["vote_share"]) < s["split_vote_share"] or num(r.get("lid2_share")) < s["split_vote_share"]:
            out.append("split_vote")
    else:
        out.append("other_script")
    if num(r["latin_share"], 0.0) >= s["latin_heavy_share"]:
        out.append("latin_heavy")
    return out


def pick(rows, cfg, n_random, n_flagged, seed, still_flagged=None):
    """n_random documents at random, then up to n_flagged flagged ones (round-robin over reasons, then packs).

    still_flagged(row) -> bool: a flagged document is taken only if it is still flagged on the excerpt the reader will
    see (the reasons may come from text past the cut); otherwise the next one in its queue is tried."""
    rng = random.Random(seed)
    eligible = sorted((r for r in rows if r["verdict"] != "short"), key=lambda r: (r["pack"], r["doc_id"]))
    chosen = [dict(r, sample="random", reasons=";".join(reasons(r, cfg)))
              for r in rng.sample(eligible, min(n_random, len(eligible)))]
    taken = {r["doc_id"] for r in chosen}
    pools = defaultdict(lambda: defaultdict(list))  # first reason -> pack -> rows
    for r in eligible:
        why = reasons(r, cfg)
        if why and r["doc_id"] not in taken:
            pools[why[0]][r["pack"]].append(dict(r, sample="flagged", reasons=";".join(why)))
    queues = {}  # reason -> its documents, the packs taking turns
    for why, packs in pools.items():
        for lst in packs.values():
            rng.shuffle(lst)
        lists = [packs[p] for p in sorted(packs)]
        queues[why] = [lst[i] for i in range(max(map(len, lists))) for lst in lists if i < len(lst)][::-1]
    flagged = []
    while len(flagged) < n_flagged and any(queues.values()):
        for why in REASONS:  # one document per reason per round
            while queues.get(why) and len(flagged) < n_flagged:
                r = queues[why].pop()
                if still_flagged is None or still_flagged(r):
                    flagged.append(r)
                    break
    out = chosen + flagged
    rng.shuffle(out)
    return out


def excerpt(text, max_chars):
    """The start of the text, at most max_chars, cut at a line end (or a space). Nothing is added to mark the cut: the
    readers are told they judge the first max_chars characters, and the key records cut and shown_chars."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = text.rfind(" ", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return text[:cut].rstrip()


def as_text(v):
    """A cell that a spreadsheet must not read as a formula: text starting with = + - @ gets a leading space."""
    return " " + v if isinstance(v, str) and v and v[0] in "=+-@" else v


def write_csv_bom(path, rows, cols):
    """CSV with a UTF-8 byte-order mark, so Excel shows Indic text correctly (Google Sheets reads it either way)."""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows({c: as_text(r.get(c, "")) for c in cols} for r in rows)
    print(f"wrote {path} ({len(rows)} rows)")


def write_xlsx(path, lang, options, rows):
    try:
        from openpyxl import Workbook  # noqa: PLC0415
        from openpyxl.styles import Alignment, Font  # noqa: PLC0415
        from openpyxl.worksheet.datavalidation import DataValidation  # noqa: PLC0415
    except ImportError:
        print(f"openpyxl not installed: {path.name} skipped (the CSV has the same sheet)")
        return
    wb = Workbook()
    ws = wb.active
    ws.title = f"{lang} reading"
    ws.append(READER_COLS)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append([r.get(c, "") for c in READER_COLS])
        for c in ws[ws.max_row]:
            if isinstance(c.value, str):
                c.data_type = "s"  # never a formula, even when the text starts with =
    widths = {"A": 5, "B": 18, "C": 7, "D": 80, "E": 12, "F": 12, "G": 10, "H": 10, "I": 30}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"  # row and doc_id stay in view; the text and label columns scroll
    last = len(rows) + 1
    # language, mostly_english, romanised: one value from a drop-down. mixed_with (F) is free text: one or more codes,
    # comma-separated ("en, sa"), since a document can mix several languages.
    for col, opts in (("E", options), ("G", ["yes", "no"]), ("H", ["yes", "no"])):
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")
    wb.save(path)
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cap1-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True, help="lang_label_check.py run's per-document results")
    ap.add_argument("--out-dir", type=Path, required=True, help="a private folder outside the repo")
    ap.add_argument("--langs", default="hi,bn,ta,te,kn,ml")
    ap.add_argument("--n-random", type=int)
    ap.add_argument("--n-flagged", type=int)
    ap.add_argument("--max-chars", type=int)
    a = ap.parse_args()
    cfg = lang_id.load_config()
    s = cfg["sheets"]
    n_random = s["n_random"] if a.n_random is None else a.n_random
    n_flagged = s["n_flagged"] if a.n_flagged is None else a.n_flagged
    max_chars = a.max_chars or s["max_chars"]
    predict = lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid_model"))
    predict2 = lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid2_model"))
    share, keys = (a.out_dir / d for d in ("to_share", "keys_do_not_share"))
    for d in (share, keys):
        d.mkdir(parents=True, exist_ok=True)
    summary = []
    for lang in a.langs.split(","):
        packs = [p for p, lg in cfg["packs"].items() if lg == lang]
        rows = []
        for pack in packs:
            f = a.work_dir / f"{pack}_lang.csv"
            if not f.exists():
                raise SystemExit(f"{f} missing: run lang_label_check.py run for {pack} first")
            rows += [dict(r, pack=pack, pack_lang=lang) for r in llc.read_csv(f)]
        files = [f for p in packs for f in sorted((a.cap1_dir / p).glob("*/*.parquet"))]
        texts = llc.read_texts(files)
        judged = {}

        def on_excerpt(r):
            """The check's result on the excerpt the reader sees, cached."""
            if r["doc_id"] not in judged:
                shown = excerpt(texts[r["doc_id"]], max_chars)
                j = lang_id.judge(shown, lang, predict, cfg, predict2)
                judged[r["doc_id"]] = dict(j, pack_lang=lang)
            return judged[r["doc_id"]]

        picked = pick(rows, cfg, n_random, n_flagged, cfg["seed"], lambda r: bool(reasons(on_excerpt(r), cfg)))
        for i, r in enumerate(picked, 1):
            full = texts[r["doc_id"]]
            ex = on_excerpt(r)
            r.update(row=i, text=excerpt(full, max_chars), chars=len(full), ex_reasons=";".join(reasons(ex, cfg)),
                     **{f"ex_{c}": ex[c] for c in JUDGED})
            r.update(cut="yes" if len(r["text"]) < len(full.strip()) else "no", shown_chars=len(r["text"]),
                     shown_sha256=hashlib.sha256(r["text"].encode("utf-8")).hexdigest())  # proves later what was read
        options = s["language_options"].get(lang, [lang]) + ["en", "other", "cant_tell"]
        write_xlsx(share / f"{lang}_reading_sheet.xlsx", lang, options, picked)
        write_csv_bom(share / f"{lang}_reading_sheet.csv", picked, READER_COLS)
        llc.write_csv(keys / f"{lang}_sheet_key.csv", picked, KEY_COLS)
        why = Counter(w for r in picked if r["sample"] == "flagged" for w in r["reasons"].split(";"))
        pool = Counter(w for r in rows if r["verdict"] != "short" for w in reasons(r, cfg))
        summary.append({"lang": lang, "packs": len(packs), "docs": len(rows),
                        "judged_or_other_script": sum(r["verdict"] != "short" for r in rows),
                        "sheet_rows": len(picked), "random": sum(r["sample"] == "random" for r in picked),
                        "flagged": sum(r["sample"] == "flagged" for r in picked),
                        "part_1": sum(r["part"] == "Part_1" for r in picked),
                        "heldout": sum(r["part"] == "Heldout" for r in picked),
                        "cut": sum(r["cut"] == "yes" for r in picked),
                        "flagged_still_on_excerpt": sum(bool(r["ex_reasons"]) for r in picked if r["sample"] == "flagged"),
                        "flagged_by_reason": "; ".join(f"{k}:{why[k]}" for k in REASONS if why[k]),
                        "all_docs_by_reason": "; ".join(f"{k}:{pool[k]}" for k in REASONS if pool[k])})
    llc.write_csv(keys / "sheets_summary.csv", summary, list(summary[0]))


if __name__ == "__main__":
    main()
