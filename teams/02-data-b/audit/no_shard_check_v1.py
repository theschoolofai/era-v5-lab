#!/usr/bin/env python3
"""no_shard_check_v1.py - Lab 5 task 5 (Team 2): the Indic packs with no p1536 shard yet (ml, or, ta).

Purpose. For ind-ml-fw2, ind-or-fw2, ind-ta-fw2 and ind-ta-sangraha-s, from the sample-v0 raw parts (train and
heldout): documents, characters, UTF-8 bytes, exact duplicates; the share of documents whose letters are at least
X = 0.90 and X = 0.50 in the expected script (letters and combining signs counted as D1 counts them in
filters/medicine.md, on the NFC form); D1's verdict (keep / flag / drop); ZWJ and ZWNJ counts; a stop-word check; and,
as information only, what the shared F1 rule's Indic path would mask if it ran on the pack. Then, per pack, what main
says: gold set, F1 scope in clean.py, whether lang_label_check.py covers the pack.

The stop-word lists below are Data B's own (not yet reviewed by a native reader). A document with 3 or more
hits (marker_min_hits of lang_label_config.json) is "confirmed"; fewer hits is "not confirmed", never "wrong language".

Inputs (read only): --raw  sample-v0 root (<split>/<pack>/part-*.parquet: doc_id, text)
                    --repo lab repo main (gold/, spec_v1_1/clean.py, spec_v1_1/build/f1_rule.py, audit/lang_label_config.json)
Output: --out no_shard_check_v1.csv (one row per pack and split); Markdown tables on stdout. Counts and ids only.

Command (pyarrow needs the env var on this Mac; about 20 s):
  ARROW_DEFAULT_MEMORY_POOL=system python3 -I -B no_shard_check_v1.py --raw <tok-sample-v0> --repo <main> --out no_shard_check_v1.csv
"""
import argparse, csv, functools, hashlib, importlib.util, json, re, sys, unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

PACKS = {"ind-ml-fw2": ("ml", "Malayalam"), "ind-or-fw2": ("or", "Odia"),
         "ind-ta-fw2": ("ta", "Tamil"), "ind-ta-sangraha-s": ("ta", "Tamil")}
# The ranges of D1 (filters/medicine.md, _SCRIPT_RANGES), unchanged.
RANGES = {"Devanagari": ((0x0900, 0x097F), (0xA8E0, 0xA8FF), (0x1CD0, 0x1CFF)), "Bengali": ((0x0980, 0x09FF),),
          "Gurmukhi": ((0x0A00, 0x0A7F),), "Gujarati": ((0x0A80, 0x0AFF),), "Odia": ((0x0B00, 0x0B7F),),
          "Tamil": ((0x0B80, 0x0BFF),), "Telugu": ((0x0C00, 0x0C7F),), "Kannada": ((0x0C80, 0x0CFF),),
          "Malayalam": ((0x0D00, 0x0D7F),), "Sinhala": ((0x0D80, 0x0DFF),)}
MIN_LETTERS, KEEP_AT, DROP_BELOW, HIGH = 20, 0.50, 0.30, 0.90   # D1's lines; 0.90 = same_script_min_share of the config
STOP = {  # own lists, high-frequency function words (not reviewed)
    "ta": {"மற்றும்", "ஒரு", "இந்த", "என்று", "அவர்", "இது", "அது", "என", "உள்ள", "மேலும்", "போது", "பற்றி", "ஆனால்"},
    "ml": {"ഒരു", "ഈ", "എന്ന", "അത്", "ഇത്", "ആണ്", "ഉണ്ട്", "എന്നാൽ", "മാത്രം", "വേണ്ടി", "കൂടി", "എന്നിവ"},
    "or": {"ଏବଂ", "ଓ", "ଏହି", "ପାଇଁ", "ସହ", "କରି", "ଯେ", "ଏକ", "ହୋଇ", "ନେଇ", "ଏହା", "କରିବା"}}
MIN_HITS = 3
WORD = re.compile(r"[^\s.,;:!?\"'()\[\]{}<>«»“”‘’|/\\\-–—।॥0-9]+")   # lang_id.py's word pattern without its Devanagari and Bengali digits
ZWJ, ZWNJ = chr(0x200D), chr(0x200C)


@functools.lru_cache(maxsize=None)
def script_of(ch):
    """As D1: letters and combining signs only; digits, punctuation, spaces, ZWJ and ZWNJ are not counted."""
    cat = unicodedata.category(ch)
    if cat[0] not in "LM":
        return None
    cp = ord(ch)
    for name, ranges in RANGES.items():
        if any(lo <= cp <= hi for lo, hi in ranges):
            return name
    if cat[0] == "L":
        return "Latin" if (cp < 0x250 or 0x1E00 <= cp <= 0x1EFF) else "Other"
    return None


def load_f1(repo):
    """The shared F1 rule of main (teams/01-data-a/spec_v1_1/build/f1_rule.py), loaded without writing bytecode."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("f1_rule", repo / "teams/01-data-a/spec_v1_1/build/f1_rule.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.f1


def main_facts(repo, pack, lang):
    """What main says about the pack (no data read)."""
    b = repo / "teams/02-data-b"
    gold = b / f"gold/{pack}_gold.csv"
    n_gold = sum(1 for _ in open(gold, encoding="utf-8")) - 1 if gold.exists() else 0
    clean = (repo / "teams/01-data-a/spec_v1_1/clean.py").read_text(encoding="utf-8")
    f1_line = next(l for l in clean.splitlines() if l.strip().startswith('"f1_rule.py": frozenset'))
    any_rule = re.search(rf'"{re.escape(pack)}"', clean.split("DEFERRED_RULES")[0]) is not None
    cfg = json.loads((b / "audit/lang_label_config.json").read_text(encoding="utf-8"))
    harm = (b / f"filters/harm_{pack}.md").read_text(encoding="utf-8").splitlines()[1].split("**Harm test:**")[-1].strip()
    return {"gold_docs": n_gold, "f1_in_clean_scope": "yes" if f'"{pack}"' in f1_line else "no",
            "any_clean_rule": "yes" if any_rule else "no", "lang_label_check_covers": "yes" if pack in cfg["packs"] else "no",
            "lang_label_config_has_lang": "yes" if lang in cfg["lang_script"] else "no", "databharm_md_says": harm}


COUNTS = ("docs", "chars", "bytes", "exact_dup_docs", "not_nfc_docs", "zwj", "zwnj", "docs_with_zwj", "docs_with_zwnj", "short_lt20_letters",
          "judged", "share_ge_0.90", "share_ge_0.50", "d1_flag_0.30_0.50", "d1_drop_lt_0.30_other_dominant", "stopword_confirmed",
          "f1_fix_docs", "f1_drop_docs")


def check(texts, lang, script, pack, f1):
    c = Counter(dict.fromkeys(COUNTS, 0))
    other_dom, f1_tags, seen = Counter(), Counter(), set()
    for text in texts:
        c["docs"] += 1
        c["chars"] += len(text)
        c["bytes"] += len(text.encode("utf-8"))
        h = hashlib.sha256(text.encode("utf-8")).digest()
        c["exact_dup_docs"] += h in seen
        seen.add(h)
        c["not_nfc_docs"] += not unicodedata.is_normalized("NFC", text)
        nfc = unicodedata.normalize("NFC", text)
        z, n = text.count(ZWJ), text.count(ZWNJ)
        c["zwj"], c["zwnj"], c["docs_with_zwj"], c["docs_with_zwnj"] = c["zwj"] + z, c["zwnj"] + n, c["docs_with_zwj"] + (z > 0), c["docs_with_zwnj"] + (n > 0)
        counts = Counter()
        for ch, k in Counter(nfc).items():
            s = script_of(ch)
            if s:
                counts[s] += k
        total = sum(counts.values())
        if total < MIN_LETTERS:
            c["short_lt20_letters"] += 1
        else:
            share = counts.get(script, 0) / total
            dom = max(counts, key=counts.get)
            c["judged"] += 1
            c["share_ge_0.90"] += share >= HIGH
            c["share_ge_0.50"] += share >= KEEP_AT
            c["d1_flag_0.30_0.50"] += DROP_BELOW <= share < KEEP_AT or (share < DROP_BELOW and dom == script)
            c["d1_drop_lt_0.30_other_dominant"] += share < DROP_BELOW and dom != script
            if dom != script:
                other_dom[dom] += 1
            hits = sum(w in STOP[lang] for w in WORD.findall(nfc))
            c["stopword_confirmed"] += hits >= MIN_HITS
        action, new = f1({"text": text, "pack_id": pack, "lang_label": lang})
        if action != "keep":
            c[f"f1_{action}_docs"] += 1
            for tag in ("<PHONE>", "<EMAIL>"):
                f1_tags[tag] += new.count(tag) - text.count(tag)
    c["other_dominant"] = "; ".join(f"{k}:{v}" for k, v in other_dom.most_common()) or "none"
    c["f1_would_mask"] = "; ".join(f"{k}:{v}" for k, v in f1_tags.items() if v) or "none"
    return c, seen


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("no_shard_check_v1.csv"))
    a = ap.parse_args()
    f1 = load_f1(a.repo)
    rows = []
    for pack, (lang, script) in PACKS.items():
        facts, hashes = main_facts(a.repo, pack, lang), {}
        for split in ("train", "heldout"):
            texts = []
            for part in sorted((a.raw / split / pack).glob("part-*.parquet")):
                texts += pq.read_table(part, columns=["text"]).column("text").to_pylist()
            c, hashes[split] = check(texts, lang, script, pack, f1)
            rows.append({"pack_id": pack, "language": lang, "script": script, "split": split, **c,
                         "pct_ge_0.90": round(100 * c["share_ge_0.90"] / c["judged"], 2) if c["judged"] else "",
                         "pct_ge_0.50": round(100 * c["share_ge_0.50"] / c["judged"], 2) if c["judged"] else "",
                         "pct_stopword_confirmed": round(100 * c["stopword_confirmed"] / c["judged"], 2) if c["judged"] else "",
                         "train_heldout_same_text": "", **facts})
        rows[-1]["train_heldout_same_text"] = len(hashes["train"] & hashes["heldout"])
    cols = ["pack_id", "language", "script", "split", "docs", "chars", "bytes", "exact_dup_docs", "train_heldout_same_text", "not_nfc_docs",
            "short_lt20_letters", "judged", "share_ge_0.90", "pct_ge_0.90", "share_ge_0.50", "pct_ge_0.50", "d1_flag_0.30_0.50",
            "d1_drop_lt_0.30_other_dominant", "other_dominant", "zwj", "zwnj", "docs_with_zwj", "docs_with_zwnj", "stopword_confirmed",
            "pct_stopword_confirmed", "f1_fix_docs", "f1_drop_docs", "f1_would_mask", "gold_docs", "f1_in_clean_scope", "any_clean_rule",
            "lang_label_check_covers", "lang_label_config_has_lang", "databharm_md_says"]
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", restval=0)
        w.writeheader()
        w.writerows(rows)
    print("| pack | split | docs | chars | judged | >= 0.90 own script | >= 0.50 | D1 flag | D1 drop | other script largest | ZWJ (docs) | ZWNJ (docs) | not NFC | stop words >= 3 | exact dups |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['pack_id']} | {r['split']} | {r['docs']:,} | {r['chars']:,} | {r['judged']:,} | {r['share_ge_0.90']:,} ({r['pct_ge_0.90']}%) | "
              f"{r['share_ge_0.50']:,} ({r['pct_ge_0.50']}%) | {r['d1_flag_0.30_0.50']} | {r['d1_drop_lt_0.30_other_dominant']} | {r['other_dominant']} | "
              f"{r['zwj']:,} ({r['docs_with_zwj']}) | {r['zwnj']:,} ({r['docs_with_zwnj']}) | {r['not_nfc_docs']} | "
              f"{r['stopword_confirmed']:,} ({r['pct_stopword_confirmed']}%) | {r['exact_dup_docs']} |")
    print("\n| pack | gold docs | F1 in clean.py scope | any clean.py rule | lang_label_check covers | F1 Indic path would change (train+heldout) | Data B harm file says |")
    print("|---|---:|---|---|---|---|---|")
    for pack in PACKS:
        tr, ho = [r for r in rows if r["pack_id"] == pack]
        print(f"| {pack} | {tr['gold_docs']} | {tr['f1_in_clean_scope']} | {tr['any_clean_rule']} | {tr['lang_label_check_covers']} | "
              f"{tr['f1_fix_docs'] + ho['f1_fix_docs']} docs fixed, {tr['f1_drop_docs'] + ho['f1_drop_docs']} dropped; train {tr['f1_would_mask']}, heldout {ho['f1_would_mask']} | "
              f"{tr['databharm_md_says']} |")
    print(f"train/heldout documents with the same text: " + ", ".join(f"{r['pack_id']} {r['train_heldout_same_text']}" for r in rows if r["split"] == "heldout"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
