#!/usr/bin/env python3
"""reader_tables.py - Lab 5 task 0 (c): the readers' labels from #1060 against the tools.

Reads each returned reading sheet (<lang>__<github handle>.csv or .xlsx in --returns-dir, kept private: the readers'
files are on #1060) and the private sheet keys (reading_sheets.py's keys_do_not_share). A returned row is used when
its row and doc_id match the key and its language is one of the sheet's codes; every other row is counted with the
reason. The tools' columns are the ones on the excerpt the reader saw (ex_* in the key). IDs, codes and counts only:
no document text and no reader notes are written.

  -> task0_reader_labels.csv     one row per used reader row: lang, reader, method, row, doc_id, sample, the reader's
                                 four labels, and the tools on the excerpt (IndicLID, GlotLID, marker words, Latin share)
  -> task0_reader_summary.csv    per sheet (lang, reader): rows returned, used and not used (by reason); on the random
                                 rows, the share the reader puts in the pack's language (purity, with a Wilson 95%
                                 interval) next to the tools' share; how often each tool names the reader's language;
                                 on the flagged rows, the share the reader puts in another language or calls mostly
                                 English
  -> task0_confusion.csv         per sheet and tool: documents for each (reader language, tool language) pair
  -> task0_reader_agreement.csv  two readers of the same rows: rows in common and agreement on each label
  -> task0_rule_check.csv       lang_label_check.py's rule (keep, keep_latin_heavy, relabel) on each read excerpt,
                                 against the reader
  -> task0_english_line.csv      for each Latin-share line, how well "latin_share >= line" matches the readers'
                                 mostly_english (human sheets only), and the line with the best F1
  -> task0_mixed_line.csv        the same for "a real part of the text is English" (language en, or en in mixed_with)

  $PY reader_tables.py --returns-dir <folder> --keys-dir <keys_do_not_share> [--cap1-dir <Cap1-packs>] [--out-dir ..]
With --cap1-dir the tools are run again on each excerpt with the current config (checked against the key's SHA-256),
so marker words added after the sheets were made count. Tool agreement leaves out rows the reader calls en or
cant_tell: the models vote on the pack's script only, and English is the Latin-share line's question.
The method of each reader (human, or machine-assisted and checked by the reader) is in the config, readers.method.
"""
import argparse
import hashlib
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import lang_id
import lang_label_check as llc

FILE = re.compile(r"^([a-z]{2,3})__([A-Za-z0-9-]+)\.(csv|xlsx)$")
LABELS = ["language", "mixed_with", "mostly_english", "romanised"]
TOOLS = {"indiclid": "ex_lid_lang", "glotlid": "ex_lid2_lang", "markers": "ex_marker_lang"}


def cell(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return unicodedata.normalize("NFC", str(v)).strip()


def read_return(path):
    """The returned sheet as a list of dicts (csv or xlsx), rows with no value dropped."""
    if path.suffix == ".csv":
        rows = llc.read_csv(path)
    else:
        from openpyxl import load_workbook  # noqa: PLC0415
        vals = list(load_workbook(path, read_only=True).active.iter_rows(values_only=True))
        rows = [dict(zip([cell(h) for h in vals[0]], r)) for r in vals[1:]]
    return [{k: cell(v) for k, v in r.items() if k} for r in rows if any(cell(v) for v in r.values())]


def options(cfg, lang):
    return set(cfg["sheets"]["language_options"][lang]) | {"en", "other", "cant_tell"}


def clean(r, key, opts):
    """(row dict, None) for a usable row, or (None, reason)."""
    try:
        n = str(int(float(r.get("row", ""))))
    except ValueError:
        return None, "no row number"
    k = key.get(n)
    if k is None or k["doc_id"] != r.get("doc_id", ""):
        return None, "row and doc_id do not match the key"
    lang = r.get("language", "").lower()
    if not lang:
        return None, "language empty"
    if lang not in opts:
        return None, "language not one code"
    mixed = [m.strip().lower() for m in r.get("mixed_with", "").split(",")]
    mixed = [m for m in mixed if m and m not in ("no", "none", "-", "cant_tell", lang)]
    yn = lambda v: v.lower() if v.lower() in ("yes", "no") else ""  # noqa: E731
    return {"row": int(n), "doc_id": k["doc_id"], "language": lang, "mixed_with": ",".join(mixed),
            "mostly_english": yn(r.get("mostly_english", "")), "romanised": yn(r.get("romanised", ""))}, None


def wilson(k, n, z=1.96):
    if not n:
        return "", ""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{100 * max(0, c - h):.1f}", f"{100 * min(1, c + h):.1f}"


def rejudge(cfg, key, lang, cap1_dir, predict, predict2):
    """The check with the current config on the excerpt each reader saw (the key's ex_* columns are from the config of
    the day the sheets were made: the kn and ta marker words came later). The excerpt's SHA-256 must match the key's."""
    import reading_sheets as rs  # noqa: PLC0415
    files = [f for p in sorted({k["pack"] for k in key.values()}) for f in sorted((cap1_dir / p).glob("*/*.parquet"))]
    texts = llc.read_texts(files, {k["doc_id"] for k in key.values()})
    for k in key.values():
        shown = rs.excerpt(texts[k["doc_id"]], cfg["sheets"]["max_chars"])
        if hashlib.sha256(shown.encode("utf-8")).hexdigest() != k["shown_sha256"]:
            raise ValueError(f"{lang} row {k['row']}: the excerpt is not the one the reader saw")
        j = lang_id.judge(shown, lang, predict, cfg, predict2)
        k.update({f"ex_{c}": j[c] for c in ("verdict", "lid_lang", "lid2_lang", "marker_lang", "latin_share")},
                 ex_reasons=";".join(rs.reasons(dict(j, pack_lang=lang), cfg)))


def collect(cfg, returns_dir, keys_dir, cap1_dir=None):
    methods = cfg.get("readers", {}).get("method", {})
    labels, sheets, keys = [], [], {}
    models = None
    if cap1_dir:
        models = (lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid_model")),
                  lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid2_model")))
    for path in sorted(returns_dir.iterdir()):
        m = FILE.match(path.name)
        if not m:
            continue
        lang, reader = m.group(1), m.group(2)
        if lang not in keys:
            keys[lang] = {k["row"]: k for k in llc.read_csv(keys_dir / f"{lang}_sheet_key.csv")}
            if models:
                rejudge(cfg, keys[lang], lang, cap1_dir, *models)
        key = keys[lang]
        returned, why = read_return(path), Counter()
        for r in returned:
            row, reason = clean(r, key, options(cfg, lang))
            if reason:
                why[reason] += 1
                continue
            k = key[str(row["row"])]
            labels.append({"lang": lang, "reader": reader, "method": methods.get(reader, "human"), **row,
                           "sample": k["sample"], "ex_reasons": k["ex_reasons"],
                           **{c: k[c] for c in ("ex_lid_lang", "ex_lid2_lang", "ex_marker_lang", "ex_latin_share",
                                                "ex_verdict")}})
        sheets.append({"lang": lang, "reader": reader, "returned": len(returned), "why": why})
    return labels, sheets


def summary_row(lang, reader, rows, sheet):
    rnd = [r for r in rows if r["sample"] == "random" and r["language"] != "cant_tell"]
    flg = [r for r in rows if r["sample"] == "flagged" and r["language"] != "cant_tell"]
    told = [r for r in rows if r["language"] not in ("cant_tell", "en")]  # the tools vote on the pack's script only
    k = sum(r["language"] == lang for r in rnd)
    lo, hi = wilson(k, len(rnd))
    out = {"lang": lang, "reader": reader, "method": rows[0]["method"] if rows else "",
           "returned": sheet["returned"], "used": len(rows),
           "not_used": "; ".join(f"{w}: {n}" for w, n in sheet["why"].most_common()),
           "cant_tell": sum(r["language"] == "cant_tell" for r in rows),
           "random_read": len(rnd), "random_reader_says_pack": k, "purity_reader_pct": llc.pct(k, len(rnd)),
           "purity_ci95_low": lo, "purity_ci95_high": hi,
           "random_both_tools_say_pack_pct": llc.pct(sum(r["ex_lid_lang"] == r["ex_lid2_lang"] == lang
                                                         for r in rnd), len(rnd)),
           "random_mostly_english": sum(r["mostly_english"] == "yes" for r in rnd)}
    for tool, col in TOOLS.items():
        named = [r for r in told if r[col] and r[col] != "unknown"]
        out[f"{tool}_names_reader_lang_pct"] = llc.pct(sum(r[col] == r["language"] for r in named), len(named))
        out[f"{tool}_judged"] = len(named)
    out["flagged_read"] = len(flg)
    out["flagged_reader_other_lang"] = sum(r["language"] not in (lang, "en") for r in flg)
    out["flagged_reader_mostly_english"] = sum(r["mostly_english"] == "yes" for r in flg)
    out["flagged_reader_pack_lang_pct"] = llc.pct(sum(r["language"] == lang for r in flg), len(flg))
    return out


def agreement(labels):
    by = defaultdict(dict)
    for r in labels:
        by[(r["lang"], r["reader"])][r["row"]] = r
    out = []
    keys = sorted(by)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0] != b[0]:
                continue
            common = sorted(set(by[a]) & set(by[b]))
            if not common:
                continue
            row = {"lang": a[0], "reader_a": a[1], "reader_b": b[1], "rows_in_common": len(common)}
            for c in LABELS:
                same = sum(by[a][n][c] == by[b][n][c] for n in common)
                row[f"{c}_agree"] = same
                row[f"{c}_agree_pct"] = llc.pct(same, len(common))
            out.append(row)
    return out


def line_fit(labels, target, lines):
    """For each Latin-share line, how well "ex_latin_share >= line" finds the rows where target(row) is true, on the
    human sheets; the line with the best F1 (ties: the lower line) is marked best_f1."""
    rows = [r for r in labels if r["method"] == "human" and r["mostly_english"] and r["ex_latin_share"] != ""]
    out = []
    for t in lines:
        tp = sum(float(r["ex_latin_share"]) >= t and target(r) for r in rows)
        fp = sum(float(r["ex_latin_share"]) >= t and not target(r) for r in rows)
        fn = sum(float(r["ex_latin_share"]) < t and target(r) for r in rows)
        p, rc = (tp / (tp + fp) if tp + fp else 0.0), (tp / (tp + fn) if tp + fn else 0.0)
        out.append({"latin_share_line": t, "docs": len(rows), "reader_yes": tp + fn, "flagged": tp + fp,
                    "true_pos": tp, "false_pos": fp, "false_neg": fn, "precision_pct": f"{100 * p:.1f}",
                    "recall_pct": f"{100 * rc:.1f}", "f1": f"{2 * p * rc / (p + rc):.3f}" if p + rc else "0.000"})
    best = max(out, key=lambda r: (float(r["f1"]), -r["latin_share_line"])) if out else None
    for r in out:
        r["best_f1"] = "yes" if r is best else ""
    return out, best


def english_line(labels, lines=(0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6)):
    """The reader says mostly English."""
    return line_fit(labels, lambda r: r["mostly_english"] == "yes", lines)


def mixed_line(labels, lines=(0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3)):
    """The reader marks a real part of English (a sentence or more): language en, or en in mixed_with."""
    return line_fit(labels, lambda r: r["language"] == "en" or "en" in r["mixed_with"].split(","), lines)


def rule_check(cfg, labels):
    """lang_label_check.rule_action on each reader row's excerpt, against the reader: relabel to X is right when the
    reader says X, keep when the reader says the pack's language; for keep_latin_heavy, how many the reader calls the
    pack's language, mostly English or romanised."""
    c = defaultdict(Counter)
    for r in labels:
        if r["language"] == "cant_tell":
            continue
        ex = {"verdict": r["ex_verdict"], "lid_lang": r["ex_lid_lang"], "lid2_lang": r["ex_lid2_lang"],
              "latin_share": r["ex_latin_share"]}
        act, new = llc.rule_action(ex, r["lang"], cfg)
        c[(r["method"], act)]["rows"] += 1
        if act == "relabel":
            c[(r["method"], act)]["reader_agrees"] += r["language"] == new
        elif act == "keep":
            c[(r["method"], act)]["reader_agrees"] += r["language"] == r["lang"]
        else:  # keep_latin_heavy: how the reader sees these
            c[(r["method"], act)]["reader_agrees"] += r["language"] == r["lang"]
            c[(r["method"], act)]["reader_mostly_english"] += r["mostly_english"] == "yes"
            c[(r["method"], act)]["reader_romanised"] += r["romanised"] == "yes"
    return [{"method": m, "action": a, "rows": v["rows"], "reader_says_pack_or_new_lang": v["reader_agrees"],
             "pct": llc.pct(v["reader_agrees"], v["rows"]), "reader_mostly_english": v["reader_mostly_english"],
             "reader_romanised": v["reader_romanised"]} for (m, a), v in sorted(c.items())]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--returns-dir", type=Path, required=True)
    ap.add_argument("--keys-dir", type=Path, required=True)
    ap.add_argument("--cap1-dir", type=Path, help="re-judge each excerpt with the current config (needs the models)")
    ap.add_argument("--out-dir", type=Path, default=llc.HERE)
    a = ap.parse_args()
    cfg = lang_id.load_config()
    labels, sheets = collect(cfg, a.returns_dir, a.keys_dir, a.cap1_dir)
    cols = ["lang", "reader", "method", "row", "doc_id", "sample", "language", "mixed_with", "mostly_english",
            "romanised", "ex_reasons", "ex_verdict", "ex_lid_lang", "ex_lid2_lang", "ex_marker_lang", "ex_latin_share"]
    llc.write_csv(a.out_dir / "task0_reader_labels.csv", labels, cols)
    summ, conf = [], []
    for s in sheets:
        rows = [r for r in labels if r["lang"] == s["lang"] and r["reader"] == s["reader"]]
        summ.append(summary_row(s["lang"], s["reader"], rows, s))
        for tool, col in TOOLS.items():
            c = Counter((r["language"], r[col] or "-") for r in rows)
            conf += [{"lang": s["lang"], "reader": s["reader"], "tool": tool, "reader_language": x,
                      "tool_language": y, "docs": n} for (x, y), n in sorted(c.items())]
    llc.write_csv(a.out_dir / "task0_reader_summary.csv", summ, list(summ[0]))
    llc.write_csv(a.out_dir / "task0_confusion.csv", conf, ["lang", "reader", "tool", "reader_language",
                                                           "tool_language", "docs"])
    agr = agreement(labels)
    llc.write_csv(a.out_dir / "task0_reader_agreement.csv", agr, list(agr[0]) if agr else ["lang"])
    rc = rule_check(cfg, labels)
    llc.write_csv(a.out_dir / "task0_rule_check.csv", rc, list(rc[0]) if rc else ["method"])
    eng, best = english_line(labels)
    llc.write_csv(a.out_dir / "task0_english_line.csv", eng, list(eng[0]) if eng else ["latin_share_line"])
    if best:
        print(f"English line with the best F1 on the human sheets: latin_share >= {best['latin_share_line']} "
              f"(F1 {best['f1']}, {best['docs']} documents)")
    mix, mbest = mixed_line(labels)
    llc.write_csv(a.out_dir / "task0_mixed_line.csv", mix, list(mix[0]) if mix else ["latin_share_line"])
    if mbest:
        print(f"Mixed-with-English line with the best F1: latin_share >= {mbest['latin_share_line']} "
              f"(F1 {mbest['f1']})")


if __name__ == "__main__":
    main()
