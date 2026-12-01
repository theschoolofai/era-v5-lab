"""Script snapshot of aya_dataset per Indic language (not task 0's language ID; counts only, no text kept).

Usage: ARROW_DEFAULT_MEMORY_POOL=system python3 -I aya_purity.py <parquet_url> <out.tsv>
For each row of the languages below: dominant script of inputs + targets and its share of letters.
Writes per language and annotation_type: rows, rows script-pure (expected script, share >= 0.8),
rows Latin-dominant, rows of another Indic script.
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from remote_parquet import open_pf  # noqa: E402
from scriptshare import dominant  # noqa: E402

EXPECT = {"tel": "Telu", "tam": "Taml", "kan": "Knda", "mar": "Deva", "guj": "Gujr", "mal": "Mlym",
          "pan": "Guru", "hin": "Deva", "ben": "Beng"}


def main():
    url, outp = sys.argv[1], sys.argv[2]
    pf = open_pf(url)
    st = collections.defaultdict(lambda: [0, 0, 0, 0])
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=["language_code", "annotation_type", "inputs", "targets"])
        for lc, at, i, o in zip(*(t.column(c).to_pylist() for c in t.column_names)):
            if lc not in EXPECT:
                continue
            s, share = dominant((i or "") + " " + (o or ""))
            a = st[(lc, at)]
            a[0] += 1
            a[1] += (s == EXPECT[lc] and share >= 0.8)
            a[2] += (s == "Latn")
            a[3] += (s not in (EXPECT[lc], "Latn", "none", "Other"))
    with open(outp, "w", encoding="utf-8") as f:
        f.write("language_code\tannotation_type\trows\tscript_pure_0.8\tlatin_dominant\tother_indic_script\n")
        for (lc, at), a in sorted(st.items()):
            f.write(f"{lc}\t{at}\t" + "\t".join(map(str, a)) + "\n")
    print(open(outp, encoding="utf-8").read())


if __name__ == "__main__":
    main()
