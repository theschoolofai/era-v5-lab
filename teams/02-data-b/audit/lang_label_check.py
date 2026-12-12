#!/usr/bin/env python3
"""lang_label_check.py - Week-3 task 5: language labels of script-sharing packs, and filters that drop over 20%.

Four steps, each writes counts and doc IDs only (never document text):

  evaluate  Score the check on what readers labelled. Positives: documents a reader marked D1 (wrong language).
            Gold documents (clean by definition) show false positives. Text from the 500-document diagnosis packs.
            -> lang_label_labelled.csv (one row per reader row, the readers' labels kept, plus a same_script_d1 column)
            -> lang_label_eval_summary.csv
  run       The check on the CAP-1 tokenizer-sample packs (the inputs of the p1536 shards), every document.
            -> lang_label_by_pack.csv, lang_label_mislabelled_ids.csv; one result per document in --work-dir (not committed)
  flag      Each filter whose drop rate is over drop_threshold (0.20) in a pack, from a drop-rate table: by default the
            lead's shard audit audit_v1.csv (#523), per pack, since clean.py does not record which filter dropped a
            document. A per-filter table (pack, filter, docs_in, docs_dropped) is read the same way when one exists.
            -> lang_label_filter_flags.csv
  sample    About 20 flagged documents from the run, fixed seed, for the mr and sa readers
            -> lang_label_review_sample.csv (the readers fill reader_says_lang and reader_note)
  purity    Lab 5 task 0: per pack, part and language, how many documents are short, in another script, called the
            pack's language by both models, another language by both, or split; Latin-heavy; and clean (both models
            say the pack's language, under latin_heavy_share Latin letters). From the run step's work dir.
            -> lang_label_purity.csv, lang_label_both_say_other_ids.csv (the documents both models call another
               language: IDs and both models' labels)
  rule      Lab 5 task 0: keep, keep_latin_heavy (tagged) or relabel each document, from the tools, with the
            thresholds of cfg["rule"] (checked against the readers' labels of #1060) -> lang_label_rule_by_pack.csv,
            lang_label_rule_ids.csv (the relabelled and tagged documents: IDs, action and language)
  task0     Lab 5 task 0 (d), (d2): per pack, the share of each class and its action, with the readers' estimate
            -> task0_pack_report.csv; per pack and class, Part_1 against Heldout -> task0_train_vs_validation.csv;
            the verified label of every Heldout document -> task0_heldout_labels.csv
  thresholds  every threshold of task 0 with its value, what it decides and its source -> task0_thresholds.json
  hidden    #674: documents the check calls agree although the marker words name another language, on the
            labelled rows (from evaluate) and, with --work-dir, on the run step's results
            -> lang_label_hidden_ids.csv (IDs and labels only), lang_label_hidden_by_pack.csv
  report    The tables of all of them as Markdown -> lang_label_tables.md

Setup: the IndicLID environment of ../romanised (README, Part 2), whose Python has fasttext and pyarrow:
  PY=../romanised/.venv-lid/bin/python
  $PY lang_label_check.py evaluate
  $PY lang_label_check.py run --cap1-dir <folder with ind-*/Part_1 and ind-*/Heldout> --work-dir <scratch folder>
  $PY lang_label_check.py flag [--drop-rates <csv>] [--drop-threshold 0.2] [--drop-ids <csv> --work-dir <folder>]
  $PY lang_label_check.py sample --work-dir <the run step's work dir>
  $PY lang_label_check.py purity --work-dir <the run step's work dir>
  $PY lang_label_check.py hidden [--work-dir <the run step's work dir>]
  $PY lang_label_check.py report
Settings are in lang_label_config.json (--config to use another). Lab 5 task 0: when the config names lid2_model
(GlotLID, ../romanised/glotlid/, README there), evaluate and run also give its vote (lid2_* columns); --no-lid2 skips it.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import lang_id

HERE = Path(__file__).resolve().parent
RESULT_COLS = ["script_share", "letters", "latin_share", "lid_lang", "lid_label", "vote_share", "marker_lang", "verdict", "found_lang", "sign_letters",
               "lid2_lang", "lid2_label", "lid2_share"]  # lid2: the second language-ID model (GlotLID), Lab 5 task 0


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def read_texts(paths, ids=None):
    """{doc_id: text} from parquet files; only the given ids when ids is set."""
    import pyarrow.parquet as pq  # noqa: PLC0415
    out = {}
    for p in paths:
        t = pq.read_table(p, columns=["doc_id", "text"])
        for d, x in zip(t.column("doc_id").to_pylist(), t.column("text").to_pylist()):
            if ids is None or d in ids:
                out[d] = x
    return out


def diseases(row):
    return {d.strip() for d in (row.get("diseases") or "").replace(",", ";").split(";") if d.strip()}


def pct(n, d):
    return f"{100 * n / d:.2f}" if d else ""


# ---------------------------------------------------------------- evaluate
def evaluate(cfg, predict, out_dir, predict2=None):
    subs, gold_dir, packs_dir = (lang_id.cfg_path(cfg, k) for k in ("submissions_dir", "gold_dir", "diag_packs_dir"))
    rows, summary, d1_table = [], [], []
    for pack, lang in cfg["packs"].items():
        reader_rows = []
        for f in sorted((subs / pack).glob("*/labels.csv")):
            for r in read_csv(f):
                if r.get("doc_id"):
                    reader_rows.append(dict(r, reader=f.parent.name))
        gold_file = gold_dir / f"{pack}_gold.csv"
        gold = {r["doc_id"] for r in read_csv(gold_file)} if gold_file.exists() else set()
        pack_file = packs_dir / f"{pack}.parquet"
        if not pack_file.exists():
            print(f"{pack}: no diagnosis pack at {pack_file}, skipped", file=sys.stderr)
            continue
        want = {r["doc_id"] for r in reader_rows} | gold
        texts = read_texts([pack_file], want)
        res = {d: lang_id.judge(texts[d], lang, predict, cfg, predict2) for d in want if d in texts}
        d1_docs = {r["doc_id"] for r in reader_rows if "D1" in diseases(r)}

        def same_script(d):
            """The rule: a D1 document counts as same-script when it is judged and at least same_script_min_share of
            its letters are in the pack's script, so the readers' 'wrong language' cannot be another script."""
            j = res.get(d)
            return int(bool(j) and j["verdict"] not in ("short", "other_script")
                       and j["script_share"] >= cfg["same_script_min_share"])
        for r in reader_rows:
            j = res.get(r["doc_id"], {})
            d1 = "D1" in diseases(r)
            rows.append({"pack": pack, "doc_id": r["doc_id"], "reader": r["reader"], "reader_verdict": r.get("verdict", ""),
                         "reader_diseases": ";".join(sorted(diseases(r))), "d1": int(d1),
                         "same_script_d1": same_script(r["doc_id"]) if d1 else "",
                         "in_gold": int(r["doc_id"] in gold), **{k: j.get(k, "") for k in RESULT_COLS}})
        same = {d for d in d1_docs if same_script(d)}
        for d in sorted(d1_docs):
            d1_table.append({"pack": pack, "doc_id": d, "d1_readers": sum(r["doc_id"] == d and "D1" in diseases(r)
                                                                         for r in reader_rows),
                             "same_script_d1": same_script(d), **{k: res.get(d, {}).get(k, "") for k in RESULT_COLS}})
        neg = {r["doc_id"] for r in reader_rows} - d1_docs
        summary.append({
            "pack": pack, "lang": lang, "labelled_docs": len({r["doc_id"] for r in reader_rows}),
            "d1_docs": len(d1_docs), "same_script_d1_docs": len(same),
            "caught_mislabelled": sum(res[d]["verdict"] == "mislabelled" for d in same),
            "caught_uncertain": sum(res[d]["verdict"] == "uncertain" for d in same),
            "non_d1_docs": len(neg), "non_d1_mislabelled": sum(res.get(d, {}).get("verdict") == "mislabelled" for d in neg),
            "non_d1_uncertain": sum(res.get(d, {}).get("verdict") == "uncertain" for d in neg),
            "gold_docs": len(gold & set(res)), "gold_mislabelled": sum(res[d]["verdict"] == "mislabelled" for d in gold if d in res),
            "gold_uncertain": sum(res[d]["verdict"] == "uncertain" for d in gold if d in res)})
    cols = ["pack", "doc_id", "reader", "reader_verdict", "reader_diseases", "d1", "same_script_d1", "in_gold"] + RESULT_COLS
    write_csv(out_dir / "lang_label_labelled.csv", rows, cols)
    write_csv(out_dir / "lang_label_eval_summary.csv", summary, list(summary[0]) if summary else ["pack"])
    write_csv(out_dir / "lang_label_d1_docs.csv", d1_table, ["pack", "doc_id", "d1_readers", "same_script_d1"] + RESULT_COLS)


# ---------------------------------------------------------------- run
def run(cfg, predict, out_dir, cap1_dir, work_dir, predict2=None, only_packs=None):
    work_dir.mkdir(parents=True, exist_ok=True)
    by_pack, flagged = [], []
    for pack, lang in cfg["packs"].items():
        if only_packs and pack not in only_packs:
            continue
        files = sorted((cap1_dir / pack).glob("*/*.parquet"))
        if not files:
            print(f"{pack}: no parquet under {cap1_dir / pack}, skipped", file=sys.stderr)
            continue
        texts, part = {}, {}
        for f in files:  # Lab 5 task 0: each document's part (Part_1 = train, Heldout) is kept, to report them apart
            t = read_texts([f])
            both = set(t) & set(part)
            if both:
                raise ValueError(f"{pack}: {len(both)} doc_ids in more than one part file, e.g. {sorted(both)[0]}")
            texts.update(t)
            part.update(dict.fromkeys(t, f.parent.name))
        ids = sorted(texts)
        if cfg["max_docs_per_pack"] and len(ids) > cfg["max_docs_per_pack"]:
            ids = sorted(random.Random(cfg["seed"]).sample(ids, cfg["max_docs_per_pack"]))
        results = []
        for i, d in enumerate(ids, 1):
            results.append({"doc_id": d, "part": part[d], **lang_id.judge(texts[d], lang, predict, cfg, predict2)})
            if i % 20000 == 0:
                print(f"  {pack}: {i} of {len(ids)}", flush=True)
        write_csv(work_dir / f"{pack}_lang.csv", results, ["doc_id", "part"] + RESULT_COLS)
        v = Counter(r["verdict"] for r in results)
        judged = v["agree"] + v["mislabelled"] + v["uncertain"] + v["short_disagree"]
        as_lang = Counter(r["found_lang"] for r in results if r["verdict"] == "mislabelled")
        unc_lang = Counter(r["lid_lang"] for r in results if r["verdict"] == "uncertain")
        raw = Counter(r["lid_label"] for r in results if r["lid_label"])
        by_pack.append({"pack": pack, "lang": lang, "docs_in_pack": len(texts), "docs_checked": len(results),
                        **{k: v[k] for k in lang_id.VERDICTS}, "judged": judged,
                        "agree_pct": pct(v["agree"], judged), "mislabelled_pct": pct(v["mislabelled"], judged),
                        "uncertain_pct": pct(v["uncertain"], judged), "short_disagree_pct": pct(v["short_disagree"], judged),
                        "mislabelled_as": "; ".join(f"{k}:{n}" for k, n in as_lang.most_common()),
                        "uncertain_lid_says": "; ".join(f"{k}:{n}" for k, n in unc_lang.most_common(5)),
                        "lid_labels": "; ".join(f"{k}:{n}" for k, n in raw.most_common(6))})
        flagged += [{"pack": pack, "doc_id": r["doc_id"], "found_lang": r["found_lang"], "lid_label": r["lid_label"],
                     "vote_share": r["vote_share"], "marker_lang": r["marker_lang"]}
                    for r in results if r["verdict"] == "mislabelled"]
        print(f"{pack}: {dict(v)}", flush=True)
    write_csv(out_dir / "lang_label_by_pack.csv", by_pack, list(by_pack[0]) if by_pack else ["pack"])
    write_csv(out_dir / "lang_label_mislabelled_ids.csv", flagged,
              ["pack", "doc_id", "found_lang", "lid_label", "vote_share", "marker_lang"])


# ---------------------------------------------------------------- hidden (#674)
HIDDEN_COLS = ["pack", "pack_lang", "source", "part", "doc_id", "lid_label", "vote_share", "marker_lang",
               "sign_letters", "readers", "d1_readers", "same_script_d1", "in_gold"]


def hidden_disagreement(r, lang, cfg):
    """IndicLID agrees with the pack, but the marker words name another language (outside the pack language's marker
    group). The marker vote already needs marker_min_hits and marker_min_ratio, so a named language is a strong vote."""
    m = r.get("marker_lang") or "unknown"
    return r.get("verdict") == "agree" and m != "unknown" and lang_id.group_of(m, cfg) != lang_id.group_of(lang, cfg)


def says(rows):
    """What the marker words name in these rows, most often first: "as:4"."""
    return "; ".join(f"{k}:{n}" for k, n in Counter(r["marker_lang"] for r in rows).most_common())


def hidden(cfg, out_dir, work_dir=None):
    """#674: the documents the check calls agree although the marker words name another language. On what readers
    labelled (lang_label_labelled.csv, one row per document) and, with --work-dir, on the run step's results. Either one
    may be missing, not both."""
    found = []
    by_doc = defaultdict(list)
    labelled = out_dir / "lang_label_labelled.csv"
    if not labelled.exists() and not work_dir:
        raise FileNotFoundError(f"{labelled} is missing (run the labelled step first), and no --work-dir was given")
    for r in read_csv(labelled) if labelled.exists() else []:
        by_doc[(r["pack"], r["doc_id"])].append(r)
    for (pack, d), rs in by_doc.items():
        lang = cfg["packs"][pack]
        if hidden_disagreement(rs[0], lang, cfg):
            found.append({"pack": pack, "pack_lang": lang, "source": "labelled", "doc_id": d, **rs[0],
                          "readers": len(rs), "d1_readers": sum(r["d1"] == "1" for r in rs),
                          "same_script_d1": int(any(r["same_script_d1"] == "1" for r in rs))})
    labelled_docs = Counter(p for p, _ in by_doc)
    if work_dir:
        for pack, lang in cfg["packs"].items():
            f = work_dir / f"{pack}_lang.csv"
            if f.exists():
                found += [{"pack": pack, "pack_lang": lang, "source": "run", **r}
                          for r in read_csv(f) if hidden_disagreement(r, lang, cfg)]
    summary = []
    for pack, lang in cfg["packs"].items():
        lab = [r for r in found if r["pack"] == pack and r["source"] == "labelled"]
        run_rows = [r for r in found if r["pack"] == pack and r["source"] == "run"]
        summary.append({"pack": pack, "lang": lang, "labelled_docs": labelled_docs[pack], "labelled_hidden": len(lab),
                        "labelled_hidden_d1": sum(r["d1_readers"] > 0 for r in lab),
                        "labelled_hidden_same_script_d1": sum(r["same_script_d1"] for r in lab),
                        "labelled_hidden_gold": sum(r["in_gold"] == "1" for r in lab),
                        "labelled_marker_says": says(lab),
                        "run_hidden": len(run_rows) if work_dir else "", "run_marker_says": says(run_rows)})
    write_csv(out_dir / "lang_label_hidden_ids.csv", found, HIDDEN_COLS)
    write_csv(out_dir / "lang_label_hidden_by_pack.csv", summary, list(summary[0]))
    return found, summary


# ---------------------------------------------------------------- purity (Lab 5 task 0)
PURITY_CLASSES = ("short", "other_script", "both_say_other", "models_split", "both_say_pack")
OTHER_COLS = ["pack", "part", "doc_id", "lid_label", "lid_lang", "vote_share", "lid2_label", "lid2_lang", "lid2_share",
              "marker_lang", "verdict"]  # the both_say_other documents: IDs and the tools' labels, no text


def purity_class(r, lang):
    """One class per document, so the five counts add up to the documents. Tools only, no reader."""
    if r["verdict"] in ("short", "other_script"):
        return r["verdict"]
    if not r.get("lid2_lang"):
        raise ValueError(f"{r.get('doc_id')}: no lid2_lang; purity needs a run with the second model (lid2_model)")
    if r["lid_lang"] == r["lid2_lang"] == lang:
        return "both_say_pack"
    if r["lid_lang"] == r["lid2_lang"]:
        return "both_say_other"
    return "models_split"


def purity_row(rows, lang, latin_line):
    c = Counter(purity_class(r, lang) for r in rows)
    n = len(rows)
    judged = n - c["short"] - c["other_script"]
    heavy = [float(r["latin_share"] or 0) >= latin_line for r in rows]
    clean = sum(not h and purity_class(r, lang) == "both_say_pack" for r, h in zip(rows, heavy))
    return {"docs": n, **{k: c[k] for k in PURITY_CLASSES}, "judged": judged,
            "both_say_pack_pct_of_judged": pct(c["both_say_pack"], judged),
            "mislabelled_full_rule": sum(r["verdict"] == "mislabelled" for r in rows),
            "latin_heavy": sum(heavy), "latin_heavy_pct": pct(sum(heavy), n),
            "clean": clean, "clean_pct": pct(clean, n)}


def purity(cfg, out_dir, work_dir):
    """Per pack and part, then per language: what share of the documents the tools call clean, from the run step's
    per-document results. clean = both models say the pack's language and under latin_heavy_share Latin letters."""
    line = cfg["sheets"]["latin_heavy_share"]  # the same line as the reading sheets' latin_heavy flag
    out, by_lang, other = [], defaultdict(list), []
    for pack, lang in cfg["packs"].items():
        f = work_dir / f"{pack}_lang.csv"
        if not f.exists():
            print(f"{pack}: no {f.name} in {work_dir}, skipped", file=sys.stderr)
            continue
        rows = read_csv(f)
        by_lang[lang] += rows
        other += [{"pack": pack, **{k: r[k] for k in OTHER_COLS[1:]}} for r in rows
                  if purity_class(r, lang) == "both_say_other"]
        for part in sorted({r["part"] for r in rows}) + ["all"]:
            sel = rows if part == "all" else [r for r in rows if r["part"] == part]
            out.append({"level": "pack", "lang": lang, "pack": pack, "part": part, **purity_row(sel, lang, line)})
    if not out:
        raise SystemExit(f"no <pack>_lang.csv in {work_dir}")
    for lang, rows in by_lang.items():
        for part in sorted({r["part"] for r in rows}) + ["all"]:
            sel = rows if part == "all" else [r for r in rows if r["part"] == part]
            out.append({"level": "lang", "lang": lang, "pack": "", "part": part, **purity_row(sel, lang, line)})
    write_csv(out_dir / "lang_label_purity.csv", out, list(out[0]))
    write_csv(out_dir / "lang_label_both_say_other_ids.csv", other, OTHER_COLS)
    return out


# ---------------------------------------------------------------- rule (Lab 5 task 0)
def rule_action(r, lang, cfg):
    """(action, language) from the tools only; thresholds in cfg["rule"], the readers' evidence in the md.
    relabel to X: both models name the same other language X of the check (not a label outside it).
    keep_latin_heavy: kept in the pack but tagged, when at least latin_heavy_share of the letters are Latin; readers
      (#1060) call only some of these mostly English (the rest is romanised Indic text or English menus), so the
      tools alone do not move them.
    keep: the rest. Nothing is dropped on language alone: readers put about half of the other_script rows in the
      pack's language."""
    if r["verdict"] not in ("short", "other_script") and r["lid_lang"] == r.get("lid2_lang") \
            and r["lid_lang"] not in ("", lang) and not r["lid_lang"].startswith("other:"):
        return "relabel", r["lid_lang"]
    if float(r["latin_share"] or 0) >= cfg["rule"]["latin_heavy_share"]:
        return "keep_latin_heavy", lang
    return "keep", lang


def rule(cfg, out_dir, work_dir):
    by_pack, ids = [], []
    for pack, lang in cfg["packs"].items():
        f = work_dir / f"{pack}_lang.csv"
        if not f.exists():
            print(f"{pack}: no {f.name} in {work_dir}, skipped", file=sys.stderr)
            continue
        c = Counter()
        for r in read_csv(f):
            act, new = rule_action(r, lang, cfg)
            c[(act, new)] += 1
            if act != "keep":  # relabel and keep_latin_heavy: IDs only
                ids.append({"pack": pack, "part": r["part"], "doc_id": r["doc_id"], "action": act, "new_lang": new})
        n = sum(c.values())
        rel = {k[1]: v for k, v in c.items() if k[0] == "relabel"}
        by_pack.append({"pack": pack, "lang": lang, "docs": n, "keep": c[("keep", lang)],
                        "keep_latin_heavy": c[("keep_latin_heavy", lang)], "relabel": sum(rel.values()),
                        "relabel_to": "; ".join(f"{k}:{v}" for k, v in sorted(rel.items())),
                        "keep_pct": pct(c[("keep", lang)] + c[("keep_latin_heavy", lang)], n)})
    if not by_pack:
        raise SystemExit(f"no <pack>_lang.csv in {work_dir}")
    write_csv(out_dir / "lang_label_rule_by_pack.csv", by_pack, list(by_pack[0]))
    write_csv(out_dir / "lang_label_rule_ids.csv", ids, ["pack", "part", "doc_id", "action", "new_lang"])
    return by_pack


# ---------------------------------------------------------------- task 0 (d), (d2), (e): one table per pack
REPORT_CLASSES = [  # (class, action): exclusive, in this order; the action is lang_label_check.rule_action's
    ("another_language", "relabel"), ("english_heavy", "keep_latin_heavy"), ("short", "keep"),
    ("other_script", "keep"), ("models_split", "keep"), ("mixed_en", "keep"), ("claimed", "keep")]


def report_class(r, lang, cfg):
    """One class per document. another_language and english_heavy are the rule's relabel and keep_latin_heavy;
    then too short to judge, mostly another script, the models split, both models say the pack's language with at
    least mixed_latin_share Latin letters (code-mixed with English), or with less (the claimed language)."""
    act, _ = rule_action(r, lang, cfg)
    if act == "relabel":
        return "another_language"
    if act == "keep_latin_heavy":
        return "english_heavy"
    if r["verdict"] in ("short", "other_script"):
        return r["verdict"]
    if not (r["lid_lang"] == r.get("lid2_lang") == lang):
        return "models_split"
    return "mixed_en" if float(r["latin_share"] or 0) >= cfg["rule"]["mixed_latin_share"] else "claimed"


def two_prop_p(k1, n1, k2, n2):
    """Two-sided p of a two-proportion z-test (pooled); 1.0 when it cannot be computed."""
    if not n1 or not n2:
        return 1.0
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = abs(k1 / n1 - k2 / n2) / se
    return math.erfc(z / math.sqrt(2))


def task0_report(cfg, out_dir, work_dir, reader_labels=None):
    """task0_pack_report.csv: per pack, the share of each class and its action (d), with the readers' estimate for
    the pack's language when there is a sheet; task0_train_vs_validation.csv: per pack and class, Part_1 against
    Heldout (d2); task0_heldout_labels.csv: the verified label of every Heldout document (d2)."""
    readers = defaultdict(lambda: {"random": 0, "pack": 0, "mixed": 0, "sheets": set()})
    if reader_labels and Path(reader_labels).exists():
        for r in read_csv(reader_labels):
            if r["sample"] != "random" or r["language"] == "cant_tell":
                continue
            x = readers[r["lang"]]
            x["sheets"].add(f"{r['reader']} ({r['method']})")
            x["random"] += 1
            x["pack"] += r["language"] == r["lang"]
            x["mixed"] += r["language"] == r["lang"] and "en" in r["mixed_with"].split(",")
    rep, tv, held = [], [], []
    for pack, lang in cfg["packs"].items():
        f = work_dir / f"{pack}_lang.csv"
        if not f.exists():
            print(f"{pack}: no {f.name} in {work_dir}, skipped", file=sys.stderr)
            continue
        rows = read_csv(f)
        cls = [report_class(r, lang, cfg) for r in rows]
        c, n = Counter(cls), len(rows)
        x = readers.get(lang)
        rep.append({"pack": pack, "lang": lang, "docs": n,
                    "in_claimed_lang_pct": pct(c["claimed"] + c["mixed_en"], n),
                    **{f"{k}_pct": pct(c[k], n) for k, _ in REPORT_CLASSES},
                    **{k: c[k] for k, _ in REPORT_CLASSES},
                    "relabel": c["another_language"], "keep_latin_heavy": c["english_heavy"],
                    "keep": n - c["another_language"] - c["english_heavy"],
                    "reader_sheets": "; ".join(sorted(x["sheets"])) if x else "not reader-checked",
                    "reader_random_rows": x["random"] if x else "",
                    "reader_pack_lang_pct": pct(x["pack"], x["random"]) if x else "",
                    "reader_mixed_en_pct": pct(x["mixed"], x["random"]) if x else ""})
        by_part = defaultdict(Counter)
        for r, k in zip(rows, cls):
            by_part[r["part"]][k] += 1
            if r["part"] == "Heldout":
                act, new = rule_action(r, lang, cfg)
                held.append({"pack": pack, "doc_id": r["doc_id"], "claimed_lang": lang, "class": k, "action": act,
                             "label": new, "latin_share": r["latin_share"], "lid_lang": r["lid_lang"],
                             "lid2_lang": r["lid2_lang"], "marker_lang": r["marker_lang"]})
        n1, n2 = sum(by_part["Part_1"].values()), sum(by_part["Heldout"].values())
        for k, _ in REPORT_CLASSES:
            k1, k2 = by_part["Part_1"][k], by_part["Heldout"][k]
            pv = two_prop_p(k1, n1, k2, n2)
            tv.append({"pack": pack, "lang": lang, "class": k, "train_docs": n1, "train": k1,
                       "train_pct": pct(k1, n1), "validation_docs": n2, "validation": k2,
                       "validation_pct": pct(k2, n2), "p_value": f"{pv:.4f}",
                       "differs": "yes" if pv < cfg["rule"]["train_validation_p"] else ""})
    if not rep:
        raise SystemExit(f"no <pack>_lang.csv in {work_dir}")
    write_csv(out_dir / "task0_pack_report.csv", rep, list(rep[0]))
    write_csv(out_dir / "task0_train_vs_validation.csv", tv, list(tv[0]))
    write_csv(out_dir / "task0_heldout_labels.csv", held, list(held[0]) if held else ["pack"])
    return rep, tv, held


THRESHOLDS = [  # (config key, what it decides, where its value comes from)
    ("min_letters", "a document with fewer letters of the pack's script is 'short' (not judged)", "v1 (Week 3)"),
    ("min_paragraph_letters", "a paragraph needs this many letters to vote", "v1 (Week 3)"),
    ("min_vote_share", "IndicLID's letter-weighted vote must reach this share to count as a vote", "v1 (Week 3)"),
    ("min_letters_to_flag", "an uncertain document under this many letters is 'short_disagree'", "v2 (Week 3)"),
    ("marker_min_hits", "marker words must hit this often to name a language", "v2 (Week 3)"),
    ("marker_min_ratio", "the named language's hits must be this many times the next one's", "v2 (Week 3)"),
    ("sheets.max_chars", "readers judge the first this many characters of each document", "Lab 5 #1060"),
    ("sheets.n_random", "random documents per reading sheet", "Lab 5 #1060"),
    ("sheets.n_flagged", "flagged documents per reading sheet", "Lab 5 #1060"),
    ("sheets.split_vote_share", "a vote share under this flags a document for the sheets (split_vote)", "Lab 5 #1060"),
    ("sheets.latin_heavy_share", "Latin share that flags a document for the sheets", "Lab 5 #1060"),
    ("rule.latin_heavy_share", "Latin share from which a document is english_heavy: kept, tagged",
     "best F1 against the readers' mostly_english, task0_english_line.csv"),
    ("rule.mixed_latin_share", "Latin share from which a document both models put in the pack's language is "
     "mixed_en (code-mixed with English)", "best F1 against the readers' en in language or mixed_with, "
     "task0_mixed_line.csv"),
    ("rule.train_validation_p", "a class whose Part_1 and Heldout shares differ at this p is reported as a "
     "train/validation difference", "convention"),
    ("seed", "random seed of the sheets' pick", "v1"),
]


def cfg_get(cfg, key):
    v = cfg
    for k in key.split("."):
        v = v[k]
    return v


def thresholds(cfg, out_dir):
    """task0_thresholds.json: every threshold task 0 uses, its value (read from the config, which the code reads),
    what it decides and where the value comes from, plus the two models' revisions and the word lists' checksums."""
    out = {"_note": "Made by lang_label_check.py thresholds from lang_label_config.json, which the code reads; "
                    "test_task0 checks the two agree. Change a value in the config and run this again.",
           "thresholds": [{"key": k, "value": cfg_get(cfg, k), "decides": what, "source": src}
                          for k, what, src in THRESHOLDS],
           "models": {"lid_model": cfg["lid_model"], "lid2_model": cfg["lid2_model"],
                      "lid2_model_note": cfg.get("_lid2_model_note", "")},
           "marker_word_files": {}}
    for lang, spec in sorted(cfg["markers"].items()):
        if "words_file" in spec:
            data = (Path(cfg["_dir"]) / spec["words_file"]).read_bytes()
            out["marker_word_files"][lang] = {"file": spec["words_file"],
                                              "sha256": hashlib.sha256(data).hexdigest()}
    (out_dir / "task0_thresholds.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    print(f"wrote {out_dir / 'task0_thresholds.json'} ({len(out['thresholds'])} thresholds)")
    return out


# ---------------------------------------------------------------- flag
WHOLE_PIPELINE = "clean.py all rules (no per-filter counts)"


def normalise_drop_row(r, source):
    """One drop-rate row in either format, as {pack, lang, filter, docs_in, docs_dropped, status, source}.

    - per filter: pack, filter, docs_in, docs_dropped[, note]
    - the lead's shard audit (audit_v1.csv, #523): pack_id, lang, shards, docs_raw, docs_kept, docs_dropped, drop_rate.
      clean.py does not record which filter dropped a document, so a row is the whole pipeline of one pack. A pack
      with no shard was not cleaned (passed through as unsupported), so its "drops" are not drops.
    """
    if "pack_id" in r:
        no_shard = r.get("shards", "1") == "0" or "no shard" in r.get("drop_rate", "")
        return {"pack": r["pack_id"], "lang": r.get("lang", ""), "filter": WHOLE_PIPELINE,
                "docs_in": int(r["docs_raw"]), "docs_dropped": int(r["docs_dropped"]),
                "status": "no shard (not cleaned)" if no_shard else "cleaned", "source": source}
    return {"pack": r["pack"], "lang": "", "filter": r["filter"], "docs_in": int(r["docs_in"]),
            "docs_dropped": int(r["docs_dropped"]), "status": "cleaned", "source": r.get("note") or source}


def flag(cfg, out_dir, drop_rates, threshold, drop_ids=None, work_dir=None):
    """Flag each (pack, filter) whose drop rate is over the threshold; optionally, how many drops were mislabelled."""
    verdicts = {}
    if drop_ids and work_dir:
        for f in Path(work_dir).glob("*_lang.csv"):
            pack = f.name[:-len("_lang.csv")]
            verdicts.update({(pack, r["doc_id"]): r["verdict"] for r in read_csv(f)})
    dropped = defaultdict(list)
    if drop_ids:
        for r in read_csv(drop_ids):
            dropped[(r["pack"], r["filter"])].append(r["doc_id"])
    out = []
    for r in read_csv(drop_rates):
        r = normalise_drop_row(r, Path(drop_rates).name)
        n_in, n_drop = r["docs_in"], r["docs_dropped"]
        rate = n_drop / n_in if n_in else 0.0
        cleaned = r["status"] == "cleaned"
        row = {"pack": r["pack"], "filter": r["filter"], "docs_in": n_in, "docs_dropped": n_drop,
               "drop_rate_pct": f"{100 * rate:.2f}" if cleaned else "", "status": r["status"],
               "over_threshold": int(cleaned and rate > threshold),
               "lang": r["lang"] or cfg["packs"].get(r["pack"], ""), "source": r["source"]}
        ids = dropped.get((r["pack"], r["filter"]), [])
        if ids and verdicts:
            v = Counter(verdicts.get((r["pack"], d), "not_checked") for d in ids)
            row.update({k: v[k] for k in ("agree", "mislabelled", "uncertain", "not_checked")})
        out.append(row)
    cols = ["pack", "lang", "filter", "docs_in", "docs_dropped", "drop_rate_pct", "status", "over_threshold",
            "agree", "mislabelled", "uncertain", "not_checked", "source"]
    write_csv(out_dir / "lang_label_filter_flags.csv", out, cols)
    n = sum(r["over_threshold"] for r in out)
    print(f"{n} of {len(out)} filter/pack rows drop over {100 * threshold:g}%")
    return out


# ---------------------------------------------------------------- sample
def sample(cfg, out_dir, work_dir, size=20):
    """A fixed-seed list of flagged documents for the readers (lead, 17 Nov: about 20 from the large run).

    Every 'mislabelled' document first, then 'uncertain' ones, spread over the packs. Which reader: the language the
    check found, or the pack's language when that is the one in question (Hindi found in a Marathi pack: mr reader)."""
    rng = random.Random(cfg["seed"])
    mis, unc = [], []
    for pack, lang in cfg["packs"].items():
        f = Path(work_dir) / f"{pack}_lang.csv"
        if not f.exists():
            continue
        for r in read_csv(f):
            if r["verdict"] in ("mislabelled", "uncertain"):
                row = {"pack": pack, "pack_lang": lang, "doc_id": r["doc_id"], "verdict": r["verdict"],
                       "found_lang": r["found_lang"] if r["found_lang"] != "unknown" else r["lid_lang"],
                       "vote_share": r["vote_share"], "marker_lang": r["marker_lang"],
                       "reader": "sa" if "sa" in (lang, r["found_lang"].split("_")[0]) else lang}
                (mis if r["verdict"] == "mislabelled" else unc).append(row)
    by_pack = defaultdict(list)
    for r in unc:
        by_pack[r["pack"]].append(r)
    for rows in by_pack.values():
        rng.shuffle(rows)
    picked = list(mis)
    while len(picked) < size and any(by_pack.values()):  # round-robin over the packs
        for pack in sorted(by_pack):
            if by_pack[pack] and len(picked) < size:
                picked.append(by_pack[pack].pop())
    cols = ["pack", "pack_lang", "doc_id", "verdict", "found_lang", "vote_share", "marker_lang", "reader",
            "reader_says_lang", "reader_note"]
    write_csv(out_dir / "lang_label_review_sample.csv", picked, cols)


# ---------------------------------------------------------------- report
def md_table(rows, cols):
    if not rows:
        return "_none_\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def report(cfg, out_dir):
    parts = ["# Language-label check: tables\n",
             "Made by `lang_label_check.py report` from the CSV files in this folder. Counts and IDs only. "
             "The findings and limits are in `lang_label_check.md`.\n"]
    f = out_dir / "lang_label_eval_summary.csv"
    if f.exists():
        parts += ["\n## 1. On what readers labelled (diagnosis packs)\n\n",
                  md_table(read_csv(f), ["pack", "labelled_docs", "d1_docs", "same_script_d1_docs", "caught_mislabelled",
                                         "caught_uncertain", "non_d1_docs", "non_d1_mislabelled", "non_d1_uncertain",
                                         "gold_docs", "gold_mislabelled", "gold_uncertain"])]
    f = out_dir / "lang_label_d1_docs.csv"
    if f.exists():
        parts += [f"\n### Documents readers marked D1 (same_script_d1 = 1 when at least "
                  f"{cfg['same_script_min_share']:g} of the letters are in the pack's script)\n\n",
                  md_table(read_csv(f), ["pack", "doc_id", "d1_readers", "script_share", "same_script_d1", "verdict",
                                         "lid_label", "vote_share", "marker_lang", "sign_letters"])]
    f = out_dir / "lang_label_hidden_by_pack.csv"
    if f.exists():
        parts += ["\n### Hidden disagreements (#674): agree, but the marker words name another language\n\n",
                  md_table(read_csv(f), ["pack", "labelled_docs", "labelled_hidden", "labelled_hidden_d1",
                                         "labelled_hidden_same_script_d1", "labelled_hidden_gold",
                                         "labelled_marker_says", "run_hidden", "run_marker_says"])]
    f = out_dir / "lang_label_by_pack.csv"
    if f.exists():
        rows = read_csv(f)
        parts += ["\n## 2. CAP-1 packs (inputs of the p1536 shards)\n\n",
                  md_table(rows, ["pack", "docs_checked", "short", "other_script", "judged", "agree_pct",
                                  "mislabelled", "mislabelled_pct", "mislabelled_as", "uncertain", "uncertain_pct",
                                  "uncertain_lid_says", "short_disagree"]),
                  "\nIndicLID-FTN labels (letter-weighted top label of each judged document):\n\n",
                  md_table(rows, ["pack", "lid_labels"])]
    f = out_dir / "lang_label_purity.csv"
    if f.exists():
        rows = read_csv(f)
        cols = ["docs", "short", "other_script", "both_say_other", "models_split", "both_say_pack",
                "both_say_pack_pct_of_judged", "mislabelled_full_rule", "latin_heavy", "latin_heavy_pct", "clean",
                "clean_pct"]
        parts += ["\n## 2b. Purity (Lab 5 task 0, tools only)\n\n",
                  f"clean: both models say the pack's language and under {cfg['sheets']['latin_heavy_share']:g} of "
                  "the letters are Latin. The five classes short ... both_say_pack add up to docs.\n\n",
                  "By language, all parts:\n\n",
                  md_table([r for r in rows if r["level"] == "lang" and r["part"] == "all"], ["lang"] + cols),
                  "\nBy pack and part:\n\n",
                  md_table([r for r in rows if r["level"] == "pack"], ["pack", "part"] + cols)]
    f = out_dir / "lang_label_filter_flags.csv"
    if f.exists():
        rows = read_csv(f)
        src = sorted({r["source"] for r in rows})
        parts += [f"\n## 3. Filters that drop over {100 * cfg['drop_threshold']:g}%\n\n",
                  f"Drop rates from {', '.join(f'`{s}`' for s in src)}. A filter's drops are at most its pack's drops, "
                  "so a pack under the line has no filter over it.\n\n"]
        if any("ASSUMED" in s.upper() for s in src):
            parts += ["**These drop rates are ASSUMED placeholders**, not measurements.\n\n"]
        parts += [md_table(rows, ["pack", "lang", "filter", "docs_in", "docs_dropped", "drop_rate_pct", "status",
                                  "over_threshold"]),
                  f"\n{sum(r['over_threshold'] == '1' for r in rows)} of {len(rows)} rows are over the line.\n"]
    (out_dir / "lang_label_tables.md").write_text("".join(parts), encoding="utf-8")
    print(f"wrote {out_dir / 'lang_label_tables.md'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=HERE / "lang_label_config.json")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--no-lid2", action="store_true", help="skip the second language-ID model (lid2_model)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("evaluate")
    r = sub.add_parser("run")
    r.add_argument("--cap1-dir", type=Path, required=True)
    r.add_argument("--work-dir", type=Path, required=True, help="per-document results (not committed)")
    r.add_argument("--max-docs", type=int, help="override max_docs_per_pack (0: all)")
    r.add_argument("--packs", help="comma-separated packs to run (default: all in the config); the summary CSVs then "
                                   "hold only these, so give a different --out-dir to run packs in parallel")
    fl = sub.add_parser("flag")
    fl.add_argument("--drop-rates", type=Path)
    fl.add_argument("--drop-threshold", type=float)
    fl.add_argument("--drop-ids", type=Path, help="CSV pack,filter,doc_id of the dropped documents (optional)")
    fl.add_argument("--work-dir", type=Path, help="the run step's work dir, to look up the dropped documents")
    sm = sub.add_parser("sample")
    sm.add_argument("--work-dir", type=Path, required=True, help="the run step's work dir")
    sm.add_argument("--size", type=int, default=20)
    t0 = sub.add_parser("task0")
    t0.add_argument("--work-dir", type=Path, required=True, help="the run step's work dir")
    t0.add_argument("--reader-labels", type=Path, default=HERE / "task0_reader_labels.csv")
    sub.add_parser("thresholds")
    ru = sub.add_parser("rule")
    ru.add_argument("--work-dir", type=Path, required=True, help="the run step's work dir")
    pu = sub.add_parser("purity")
    pu.add_argument("--work-dir", type=Path, required=True, help="the run step's work dir")
    hd = sub.add_parser("hidden")
    hd.add_argument("--work-dir", type=Path, help="the run step's work dir (optional; without it, labelled rows only)")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    cfg = lang_id.load_config(a.config)
    if a.cmd in ("evaluate", "run"):
        predict = lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid_model"))
        predict2 = None if a.no_lid2 or "lid2_model" not in cfg else lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid2_model"))
        if a.cmd == "evaluate":
            evaluate(cfg, predict, a.out_dir, predict2)
        else:
            if a.max_docs is not None:
                cfg["max_docs_per_pack"] = a.max_docs
            if a.packs and a.out_dir == HERE:
                ap.error("--packs writes partial summaries: give an --out-dir outside this folder")
            run(cfg, predict, a.out_dir, a.cap1_dir, a.work_dir, predict2, a.packs.split(",") if a.packs else None)
    elif a.cmd == "flag":
        if a.drop_threshold is not None:
            cfg["drop_threshold"] = a.drop_threshold
        flag(cfg, a.out_dir, a.drop_rates or lang_id.cfg_path(cfg, "drop_rates_csv"), cfg["drop_threshold"],
             a.drop_ids, a.work_dir)
    elif a.cmd == "sample":
        sample(cfg, a.out_dir, a.work_dir, a.size)
    elif a.cmd == "purity":
        purity(cfg, a.out_dir, a.work_dir)
    elif a.cmd == "rule":
        rule(cfg, a.out_dir, a.work_dir)
    elif a.cmd == "task0":
        task0_report(cfg, a.out_dir, a.work_dir, a.reader_labels)
    elif a.cmd == "thresholds":
        thresholds(cfg, a.out_dir)
    elif a.cmd == "hidden":
        hidden(cfg, a.out_dir, a.work_dir)
    else:
        report(cfg, a.out_dir)


if __name__ == "__main__":
    main()
