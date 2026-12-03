#!/usr/bin/env python3
"""source_list_v1.py - T02 R2: the source list of Team 2's lanes (Indic, code-adjacent), one row per source.

TSAI's production-readiness task 2 for Team 2 (3 Dec): "Source list per lane: dataset, pinned revision, files, size in
GB, licence, gated or not. One table."

Input: `source_list_v1_sources.csv`, one row per source: lane, pack_id, status, hub_id, revision (the pin), paths
(';'-separated folders or files on the Hub), licence, licence_source.
- The corpus-v1 packs take their pins from Team 1's dataset list (`teams/01-data-a/supply/dataset_list.csv`, #959);
  FineWeb-2 packs pin the `train` split only.
- The new Indic languages take theirs from #1223.

For every source, the script reads from the Hugging Face Hub API, without downloading any file:
- the dataset's `gated` flag, its card licence, and the sha of its main branch today (`/api/datasets/<id>`);
- every file under the paths **at the pinned revision**, with its size and LFS sha256 (`/tree/<revision>/<path>`).

It writes:
- `source_list_v1.csv`: one row per source: files, bytes, GB, gated, whether the pin is still the dataset's main, and
  the sha256 of the source's file list (`path size sha256` lines, sorted), which pins the file set itself;
- `source_list_v1_files.csv`: one row per file: pack_id, hub_id, revision, path, bytes, sha256. This is the part list
  for a downloader (T02 R1), and a downloaded file can be checked against its sha256.

A source that is not on the Hub (HPLT 3.0) is listed with its URL and no files.

Usage:
    python3 -I source_list_v1.py --sources source_list_v1_sources.csv --out-dir .
Standard library only; needs network access to huggingface.co.
"""
import argparse
import csv
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

HUB = "https://huggingface.co/api/datasets"
DATA_EXT = (".parquet", ".jsonl", ".json", ".jsonl.gz", ".json.gz", ".txt", ".txt.gz", ".zst", ".arrow")


def get(url, tries=6):
    """JSON from url and the Link header (long listings come in pages). One request per second at most; on HTTP 429
    and 5xx it waits 20, 40, 60 ... s and tries again."""
    for attempt in range(tries):
        time.sleep(1)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "era-v5-data-b-source-list"})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8")), r.headers.get("Link", "")
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            time.sleep(20 * (attempt + 1))


def is_data(path):
    return path.endswith(DATA_EXT)


def list_files(hub_id, revision, path):
    """Data files under the folder `path`, or the one file `path`, at revision: [(path, bytes, sha256)]. The sha256 is
    the LFS object id; a file stored outside LFS has none ('')."""
    one_file = is_data(path)
    folder = path.rsplit("/", 1)[0] if one_file and "/" in path else ("" if one_file else path)
    url = f"{HUB}/{hub_id}/tree/{revision}/{urllib.parse.quote(folder)}?recursive=true"
    out = []
    while url:
        items, link = get(url)
        for it in items:
            if it["type"] != "file" or not is_data(it["path"]) or (one_file and it["path"] != path):
                continue
            out.append((it["path"], int(it["size"]), (it.get("lfs") or {}).get("oid", "")))
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def file_list_sha256(files):
    """sha256 of the sorted 'path size sha256' lines: two sources have the same value only if they name the same
    files with the same bytes."""
    lines = "".join(f"{p} {n} {s}\n" for p, n, s in sorted(files))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def gated_text(flag):
    """The Hub's `gated` field: False, 'auto' (access granted on request at once) or 'manual' (an owner approves)."""
    return "no" if flag in (False, None) else f"yes ({flag})"


def build(sources, fetch_info=None, fetch_files=None):
    """Rows for source_list_v1.csv and source_list_v1_files.csv. fetch_info(hub_id) -> the dataset's API info;
    fetch_files(hub_id, revision, path) -> [(path, bytes, sha256)] (both replaceable in tests)."""
    fetch_info = fetch_info or (lambda h: get(f"{HUB}/{h}")[0])
    fetch_files = fetch_files or list_files
    info, rows, file_rows = {}, [], []
    for s in sources:
        r = dict(s)
        if s["hub_id"].count("/") != 1:  # a Hub dataset id is owner/name; HPLT's is a web path
            r.update(files=0, bytes=0, size_gb="", gated="no (not on the Hub)", pin_is_main="", file_list_sha256="",
                     card_licence="", note="not on the Hugging Face Hub: files not listed")
            rows.append(r)
            continue
        if s["hub_id"] not in info:
            info[s["hub_id"]] = fetch_info(s["hub_id"])
        i = info[s["hub_id"]]
        files = []
        for p in s["paths"].split(";"):
            files += fetch_files(s["hub_id"], s["revision"], p)
        total = sum(n for _, n, _ in files)
        r.update(files=len(files), bytes=total, size_gb=f"{total / 1e9:.3f}", gated=gated_text(i.get("gated")),
                 pin_is_main="yes" if i.get("sha") == s["revision"] else f"no (main is {str(i.get('sha'))[:8]})",
                 file_list_sha256=file_list_sha256(files) if files else "",
                 card_licence=(i.get("cardData") or {}).get("license") or "none on the card",
                 note="" if files else "no data files at this revision and path")
        rows.append(r)
        file_rows += [dict(lane=s["lane"], pack_id=s["pack_id"], hub_id=s["hub_id"], revision=s["revision"], path=p,
                           bytes=n, sha256=h) for p, n, h in sorted(files)]
    return rows, file_rows


FIELDS = ["lane", "pack_id", "status", "hub_id", "revision", "paths", "files", "bytes", "size_gb", "licence",
          "licence_source", "card_licence", "gated", "pin_is_main", "file_list_sha256", "note"]
FILE_FIELDS = ["lane", "pack_id", "hub_id", "revision", "path", "bytes", "sha256"]


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None, fetch_info=None, fetch_files=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="source_list_v1_sources.csv")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args(argv)
    with open(a.sources, encoding="utf-8") as f:
        sources = list(csv.DictReader(f))
    rows, file_rows = build(sources, fetch_info, fetch_files)
    write_csv(f"{a.out_dir}/source_list_v1.csv", rows, FIELDS)
    write_csv(f"{a.out_dir}/source_list_v1_files.csv", file_rows, FILE_FIELDS)
    for lane in sorted({r["lane"] for r in rows}):
        lr = [r for r in rows if r["lane"] == lane]
        print(f"{lane}: {len(lr)} sources, {sum(r['files'] for r in lr)} files, "
              f"{sum(r['bytes'] for r in lr) / 1e9:.1f} GB")
    print(f"wrote source_list_v1.csv ({len(rows)} rows) and source_list_v1_files.csv ({len(file_rows)} rows)")


if __name__ == "__main__":
    main()
