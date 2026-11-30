"""Rows per (language, dataset_name, kind) in aya_collection_language_split, all splits summed.

Usage: python3 -I aya_ls_table.py <downloads_dir> <counts_dir> <out.tsv>
Reads datasets-server /statistics files stats/aya_ls_<lang>_<split>.json (dataset_name frequencies);
where a statistics file is an error, reads <counts_dir>/aya_ls_<lang>_<split>_counts.txt (remote_parquet counts).
Kind: translated = name ends "(T)" (NLLB-3.3B per the card); human = Aya-Dataset (same rows as aya_dataset);
benchmark = IndicSentiment-inst / IndicXParaphrase-inst (#970 finding); templated = the rest.
"""
import collections
import json
import os
import sys

LANGS = ["telugu", "tamil", "kannada", "marathi", "gujarati", "malayalam", "panjabi", "bengali", "hindi"]
SPLITS = ["train", "validation", "test"]


def kind(name):
    if name.endswith("(T)"):
        return "translated"
    if name == "Aya-Dataset":
        return "human (aya_dataset copy)"
    if name in ("IndicSentiment-inst", "IndicXParaphrase-inst"):
        return "benchmark"
    return "templated"


def freqs(d, cdir, lang, split):
    p = os.path.join(d, "stats", f"aya_ls_{lang}_{split}.json")
    if os.path.exists(p):
        j = json.load(open(p, encoding="utf-8"))
        for c in j.get("statistics", []):
            if c["column_name"] == "dataset_name":
                return c["column_statistics"]["frequencies"], "stats"
    cp = os.path.join(cdir, f"aya_ls_{lang}_{split}_counts.txt")
    if os.path.exists(cp):
        out = {}
        for line in open(cp, encoding="utf-8"):
            if "\t" in line:
                n, name = line.rstrip("\n").split("\t", 1)
                out[name] = int(n)
        return out, "col-scan"
    return None, "missing"


def main():
    d, cdir, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = collections.defaultdict(lambda: [0, 0, 0])
    methods = []
    for lang in LANGS:
        for i, sp in enumerate(SPLITS):
            fr, how = freqs(d, cdir, lang, sp)
            methods.append(f"{lang}/{sp}:{how}")
            for name, n in (fr or {}).items():
                rows[(lang, name)][i] += n
    with open(outp, "w", encoding="utf-8") as f:
        f.write("language\tdataset_name\tkind\ttrain\tvalidation\ttest\ttotal\n")
        for (lang, name), v in sorted(rows.items()):
            f.write(f"{lang}\t{name}\t{kind(name)}\t{v[0]}\t{v[1]}\t{v[2]}\t{sum(v)}\n")
    print(" ".join(methods))
    tot = collections.defaultdict(int)
    for (lang, name), v in rows.items():
        tot[(lang, kind(name))] += sum(v)
    for k in sorted(tot):
        print(k[0], k[1], tot[k])


if __name__ == "__main__":
    main()
