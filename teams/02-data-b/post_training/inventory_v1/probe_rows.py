"""Script snapshot of the first rows of a Hub dataset (datasets-server /first-rows). Keeps no text.

Usage: python3 -I probe_rows.py <downloads_dir> <spec.tsv> <out.tsv> [--peek]
spec.tsv lines: dataset <TAB> config <TAB> split <TAB> expected_script (e.g. Telu) [<TAB> columns, comma list]
For each spec: fetches first-rows (up to 100 rows), joins the chosen string columns of a row (all string or
list columns if none given), and records: rows read, rows whose dominant script is the expected one with a
share of at least 0.8 ("script-pure"), rows dominated by Latin, column names. The fetch is logged to
<downloads_dir>/fetch_log.tsv; the body is not written to disk. --peek prints the first 60 characters of
the first two rows to the terminal only, to judge the kind of text by eye.
"""
import datetime as dt
import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scriptshare import dominant, flatten  # noqa: E402


def main():
    d, spec, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    peek = "--peek" in sys.argv
    with open(outp, "a", encoding="utf-8") as fo, open(os.path.join(d, "fetch_log.tsv"), "a", encoding="utf-8") as fl:
        for line in open(spec, encoding="utf-8"):
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            ds, cfg, split, exp = parts[:4]
            want = parts[4].split(",") if len(parts) > 4 and parts[4] else None
            url = "https://datasets-server.huggingface.co/first-rows?" + urllib.parse.urlencode(
                {"dataset": ds, "config": cfg, "split": split})
            t = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "era-lab-inventory/0.1"}),
                                            timeout=120) as r:
                    body = r.read()
                    status = r.status
            except urllib.error.HTTPError as e:
                body, status = e.read(), e.code
            fl.write(f"{t}\t{status}\t{len(body)}\t{hashlib.sha256(body).hexdigest()}\t{url}\t(first-rows, not stored)\n")
            if status != 200:
                fo.write(f"{ds}\t{cfg}\t{split}\t{exp}\tERR {status}\t\t\t\t{t}\n")
                print(ds, cfg, split, "ERR", status, body[:120])
                continue
            j = json.loads(body)
            feats = [f["name"] for f in j.get("features", [])]
            rows = [r["row"] for r in j.get("rows", [])]
            cols = want or [c for c in feats if rows and isinstance(rows[0].get(c), (str, list, dict))]
            pure = latn = 0
            for i, row in enumerate(rows):
                text = " ".join(flatten(row.get(c)) for c in cols)
                s, share = dominant(text)
                pure += (s == exp and share >= 0.8)
                latn += (s == "Latn")
                if peek and i < 2:
                    print("   peek:", text.replace("\n", " ")[:60])
            fo.write(f"{ds}\t{cfg}\t{split}\t{exp}\t{len(rows)}\t{pure}\t{latn}\t{','.join(cols)}\t{t}\n")
            print(f"{ds} {cfg}/{split}: rows={len(rows)} {exp}-pure={pure} latn={latn} cols={feats}")


if __name__ == "__main__":
    main()
