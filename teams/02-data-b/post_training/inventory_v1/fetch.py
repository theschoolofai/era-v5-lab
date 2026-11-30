"""Fetch URLs listed in a TSV (url <TAB> outfile) and log each fetch.

Usage: python3 -I fetch.py <list.tsv> <out_dir> [--workers 8]
Writes each body to <out_dir>/<outfile> and appends one line per fetch to
<out_dir>/fetch_log.tsv: utc_time, http_status, bytes, sha256, url, outfile.
Skips a file that already exists. Stdlib only. Sends no token.
"""
import concurrent.futures as cf
import datetime as dt
import hashlib
import os
import sys
import urllib.error
import urllib.request

UA = "era-lab-inventory/0.1 (python-urllib)"


def get(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return None
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            body, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        body, status = e.read(), e.code
    except Exception as e:  # network error: log it, write nothing
        return (now(), "ERR:" + type(e).__name__, 0, "", url, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(body)
    return (now(), str(status), len(body), hashlib.sha256(body).hexdigest(), url, path)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def main():
    lst, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    jobs = []
    for line in open(lst, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        url, name = line.split("\t")
        jobs.append((url, os.path.join(out, name)))
    with cf.ThreadPoolExecutor(workers) as ex, open(os.path.join(out, "fetch_log.tsv"), "a", encoding="utf-8") as log:
        for res in ex.map(lambda j: get(*j), jobs):
            if res:
                log.write("\t".join(map(str, res[:4])) + "\t" + res[4] + "\t" + os.path.relpath(res[5], out) + "\n")
                print(res[1], res[2], res[4])


if __name__ == "__main__":
    main()
