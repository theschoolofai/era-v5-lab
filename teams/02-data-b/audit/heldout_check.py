#!/usr/bin/env python3
"""heldout_check.py - Lab 5 task 0 (d2): the language check on a validation set given as JSONL ({"id", "text"} per
line), by default Team 5's heldout_v1 (teams/05-architecture/heldout_v1/data/heldout_v1.jsonl).

Only the Indic FineWeb-2 slices are checked: an id fw2-<lang>-test-NNN is judged against <lang> (FineWeb-2's own
label for that slice), with both models, as lang_label_check.py run does. The English, maths, science and code slices
are counted and skipped. Counts, IDs and codes only, never text:
  -> heldout_v1_lang.csv    one row per checked document: doc_id, slice language, the check's result columns and
                            its purity class (lang_label_check.purity_class)
  -> heldout_v1_purity.csv  per slice language and in total, the purity counts of lang_label_check.py purity

  $PY heldout_check.py [--jsonl <file>] [--name heldout_v1] [--out-dir <folder>]
"""
import argparse
import hashlib
import json
import re

import lang_id
import lang_label_check as llc

DEFAULT = llc.HERE.parent.parent / "05-architecture" / "heldout_v1" / "data" / "heldout_v1.jsonl"
FW2_ID = re.compile(r"^fw2-([a-z]+)-test-\d+$")


def check(cfg, docs, predict, predict2):
    """docs: [(id, text)]. Returns (rows, skipped ids by prefix)."""
    rows, skipped = [], {}
    for doc_id, text in docs:
        m = FW2_ID.match(doc_id)
        if not m or m.group(1) not in cfg["lang_script"]:
            prefix = doc_id.rsplit("-", 1)[0]
            skipped[prefix] = skipped.get(prefix, 0) + 1
            continue
        lang = m.group(1)
        r = {"doc_id": doc_id, "slice_lang": lang, **lang_id.judge(text, lang, predict, cfg, predict2)}
        r["purity_class"] = llc.purity_class(r, lang)
        rows.append(r)
    return rows, skipped


def summary(cfg, rows):
    line = cfg["sheets"]["latin_heavy_share"]
    langs = sorted({r["slice_lang"] for r in rows})
    out = [{"slice_lang": lg, **llc.purity_row([r for r in rows if r["slice_lang"] == lg], lg, line)} for lg in langs]
    total = {"slice_lang": "all"}
    for k in out[0]:
        if isinstance(out[0][k], int):
            total[k] = sum(r[k] for r in out)
    total.update(both_say_pack_pct_of_judged=llc.pct(total["both_say_pack"], total["judged"]),
                 latin_heavy_pct=llc.pct(total["latin_heavy"], total["docs"]),
                 clean_pct=llc.pct(total["clean"], total["docs"]))
    return out + [{k: total[k] for k in out[0]}]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jsonl", type=lang_id.Path, default=DEFAULT)
    ap.add_argument("--name", default="heldout_v1", help="prefix of the output files")
    ap.add_argument("--out-dir", type=lang_id.Path, default=llc.HERE)
    a = ap.parse_args()
    cfg = lang_id.load_config()
    raw = a.jsonl.read_bytes()
    print(f"{a.jsonl.name}: sha256 {hashlib.sha256(raw).hexdigest()}")
    docs = [(d["id"], d["text"]) for d in map(json.loads, raw.decode("utf-8").splitlines()) if d]
    rows, skipped = check(cfg, docs, lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid_model")),
                          lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid2_model")))
    print(f"{len(docs)} documents: {len(rows)} checked; skipped (not an Indic FineWeb-2 slice): {skipped}")
    llc.write_csv(a.out_dir / f"{a.name}_lang.csv", rows, ["doc_id", "slice_lang"] + llc.RESULT_COLS + ["purity_class"])
    s = summary(cfg, rows)
    llc.write_csv(a.out_dir / f"{a.name}_purity.csv", s, list(s[0]))


if __name__ == "__main__":
    main()
