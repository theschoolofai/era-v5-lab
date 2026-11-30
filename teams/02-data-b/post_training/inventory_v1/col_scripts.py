"""Per-row dominant script of one column of a remote Parquet file (counts only, no text kept).

Usage: ARROW_DEFAULT_MEMORY_POOL=system python3 -I col_scripts.py <url> <column> [min_share]
Prints rows per dominant script, and how many of them have a share of at least min_share (default 0.8).
Also prints non-empty rows. Used for files without a language column (e.g. indic-align Anudesh).
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from remote_parquet import open_pf  # noqa: E402
from scriptshare import dominant, flatten  # noqa: E402


def main():
    url, col = sys.argv[1], sys.argv[2]
    thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
    pf = open_pf(url)
    rows, nonempty = 0, 0
    dom, pure = collections.Counter(), collections.Counter()
    for rg in range(pf.metadata.num_row_groups):
        for v in pf.read_row_group(rg, columns=[col]).column(col).to_pylist():
            rows += 1
            t = flatten(v)
            if t.strip():
                nonempty += 1
            s, share = dominant(t)
            dom[s] += 1
            if share >= thr:
                pure[s] += 1
    print(f"rows {rows} nonempty {nonempty}")
    for s, n in dom.most_common():
        print(f"{s}\t{n}\tshare>={thr}: {pure[s]}")


if __name__ == "__main__":
    main()
