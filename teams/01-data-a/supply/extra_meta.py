"""Add descriptive columns to a dataset list (either layout). No data is downloaded.

files                   number of data files under the row's paths (Hub listing, or the HPLT .map)
format                  file types found (parquet, jsonl, jsonl.zst, txt, ...)
revision_date           date of the pinned Hub revision (last commit)
docs_est                estimated documents (rows) = stored bytes x rows per byte in the same 3 files the
                        token count used: Parquet footers (num_rows), or complete lines in the first 4 MB
                        of jsonl files; blank for plain .txt (no document boundaries) and unread rows
tokens_per_doc          tokens / docs_est (average document length in p1536 tokens)
max_share_20T_4reads    tokens x 4 / 20T: the largest share of Stage 1 this row alone can fill at 4 reads
max_share_20T_3reads    the same at 3 reads

Usage: python extra_meta.py dataset_list.csv|new_sources_preliminary.csv
Rows whose `files` is already filled are skipped; blank it to refresh a row.
"""
import csv, sys
import pyarrow.parquet as pq
from jsonl_sample import HEAD, decode, list_files, api, fs

STAGE1 = 20e12
NEW = ["files", "format", "revision_date", "docs_est", "tokens_per_doc", "max_share_20T_4reads", "max_share_20T_3reads"]
DATA_EXT = (".parquet", ".jsonl", ".json", ".jsonl.gz", ".json.gz", ".jsonl.zst", ".zst", ".txt", ".arrow")


def fmt(path):
    for e in sorted(DATA_EXT, key=len, reverse=True):
        if path.endswith(e):
            return e.lstrip(".")
    return path.rsplit(".", 1)[-1]


def hub_files(repo, rev, paths):
    out = []
    for p in paths.split(";"):
        info = api.get_paths_info(repo, [p], repo_type="dataset", revision=rev or None)
        items = info if info and getattr(info[0], "size", None) is not None else api.list_repo_tree(
            repo, repo_type="dataset", path_in_repo=None if p == "." else p, revision=rev or None, recursive=True)
        out += [f for f in items if getattr(f, "size", None) and f.path.endswith(DATA_EXT)]
    return out


def rows_per_byte(repo, rev, files):
    """Rows per stored byte over up to 3 files (first, middle, last)."""
    pick = [files[i * (len(files) - 1) // 2] for i in range(3)] if len(files) >= 3 else files
    rows = size = 0
    for path, nbytes, reader in pick:
        if path.endswith(".parquet"):
            rows += pq.ParquetFile(fs.open(f"datasets/{repo}@{rev or 'main'}/{path}", block_size=256 * 1024)).metadata.num_rows
            size += nbytes
        elif path.endswith((".jsonl", ".jsonl.gz", ".jsonl.zst", ".zst", ".json.gz")):
            raw = reader(min(HEAD, nbytes))
            rows += decode(path, raw).count(b"\n")
            size += len(raw)
        else:
            return None  # .txt / .json array: no document boundaries to count
    return rows / size if size else None


def main(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    cols = list(rows[0].keys())
    new = "tokens_p1536_B" in cols
    for c in NEW:
        if c not in cols:
            cols.insert(cols.index("licence"), c)
    dates = {}
    for r in rows:
        for c in NEW:
            r.setdefault(c, "")
        if r["files"]:
            continue
        repo, rev = r["hub_id"], r["revision"]
        paths = r["subset" if new else "hub_paths"]
        stored = float(r["stored_size_GB"] or 0) * 1e9 if new else float(r["stored_bytes"] or 0)
        tok = float(r["tokens_p1536_B"] or 0) * 1e9 if new else float(r["tokens_p1536"] or 0)
        if tok:
            r["max_share_20T_4reads"], r["max_share_20T_3reads"] = f"{tok * 4 / STAGE1:.2%}", f"{tok * 3 / STAGE1:.2%}"
        if not (repo and paths) or paths.startswith("("):
            continue
        try:
            if repo.startswith("data.hplt-project.org"):
                files = list_files(repo, rev, paths)
            else:
                hf = hub_files(repo, rev, paths)
                files = [(f.path, f.size, lambda n, f=f: fs.open(f"datasets/{repo}@{rev or 'main'}/{f.path}", block_size=n).read(n)) for f in hf]
                if repo not in dates:
                    dates[repo] = api.dataset_info(repo, revision=rev or None).last_modified.date().isoformat()
                r["revision_date"] = dates[repo]
            r["files"] = str(len(files))
            r["format"] = ", ".join(sorted({fmt(p) for p, _, _ in files}))
            rpb = rows_per_byte(repo, rev, files)
            if rpb and stored:
                docs = stored * rpb
                r["docs_est"] = f"{docs:,.0f}"
                if tok:
                    r["tokens_per_doc"] = f"{tok / docs:,.0f}"
        except Exception as e:  # gated without access, or a file that cannot be read
            msg = f"extra_meta not read: {type(e).__name__}"
            if msg not in r["notes"]:
                r["notes"] = "; ".join(x for x in [r["notes"], msg] if x)
        print(f"{r['dataset'][:40]:40} files={r['files']:>6} {r['format']:18} docs={r['docs_est']:>16} tok/doc={r['tokens_per_doc']}", flush=True)
    w = csv.DictWriter(open(path, "w", newline="", encoding="utf-8"), fieldnames=cols)
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
