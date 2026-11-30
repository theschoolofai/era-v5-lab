"""Fill token counts that text_bytes.py left empty: rows stored as jsonl (plain, .gz or .zst) or plain .txt, and gated Parquet rows.
HPLT rows (hub_id data.hplt-project.org/...) are read over HTTP: file list from <lang>.map, sizes from HEAD, Range reads.

jsonl rows: reads only the first 4 MB of up to 3 files per row (first, middle, last), in memory; nothing is saved.
  ratio = UTF-8 bytes of the text field(s) in the complete lines / file bytes those lines take, then
  text bytes = stored bytes x ratio. Text field = "text" or "content"; if a record has neither
  (for example commits or chat messages), all its string values, nested ones included, are counted.
Parquet rows: same footer method as text_bytes.py (needs a Hub token that accepted the terms for gated repos).
Tokens = text bytes / p1536 bytes per token: the row's own pack rate (pack_id, or rate_pack for new Indic rows:
  the same language's pack), else the mean of its part's packs.

Usage: python jsonl_sample.py dataset_list.csv|new_sources_preliminary.csv ../../03-tokenizer/results/fertility_domains.json
Handles both CSV layouts; rows that already have a token count are skipped.
"""
import csv, json, sys, zlib
from statistics import mean
import requests, zstandard
from huggingface_hub import HfApi, HfFileSystem
from text_bytes import PART_PACKS, TEXT_COLS, text_ratio

HEAD = 4 * 2**20
EXT = (".jsonl", ".json", ".jsonl.gz", ".json.gz", ".jsonl.zst", ".zst", ".txt")
api, fs = HfApi(), HfFileSystem()


def decode(name, raw):
    if name.endswith(".gz"):
        return zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw)
    if name.endswith(".zst"):
        return zstandard.ZstdDecompressor().decompressobj().decompress(raw)
    return raw


def strings(x):
    """Every string inside x, including inside nested lists and dicts (chat messages, tool calls)."""
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        x = x.values()
    return [s for v in x for s in strings(v)] if isinstance(x, (list, type({}.values()))) else []


def text_of(rec):
    vals = [rec[k] for k in TEXT_COLS if isinstance(rec.get(k), str)]
    return vals or strings(rec)


def list_files(repo, rev, paths):
    """(path, size, reader) for each data file; reader(n) returns the first n bytes."""
    if repo.startswith("data.hplt-project.org"):  # HPLT is not on the Hub: file list from its .map, sizes from HEAD
        base = f"https://{repo}/"
        urls = [u for p in paths.split(";") for u in requests.get(f"{base}{p}.map", timeout=60).text.split()]
        return [(u, int(requests.head(u, timeout=60).headers["Content-Length"]),
                 lambda n, u=u: requests.get(u, headers={"Range": f"bytes=0-{n - 1}"}, timeout=120).content) for u in urls]
    out = []
    for p in paths.split(";"):
        info = api.get_paths_info(repo, [p], repo_type="dataset", revision=rev or None)
        items = info if info and getattr(info[0], "size", None) is not None else api.list_repo_tree(
            repo, repo_type="dataset", path_in_repo=None if p == "." else p, revision=rev or None, recursive=True)
        out += [(f.path, f.size, lambda n, f=f: fs.open(f"datasets/{repo}@{rev or 'main'}/{f.path}", block_size=n).read(n))
                for f in items if getattr(f, "size", None) and f.path.endswith(EXT)]
    return out


def jsonl_ratio(repo, rev, paths):
    files = list_files(repo, rev, paths)
    if not files:
        return None, "no jsonl files"
    pick = list({f[0]: f for f in ([files[i * (len(files) - 1) // 2] for i in range(3)] if len(files) >= 3 else files)}.values())
    text = used = 0
    for path, size, read in pick:
        raw = read(min(HEAD, size))
        d = decode(path, raw)
        if d.lstrip()[:1] == b"[":  # one JSON array, not one record per line: take the complete records in the sample
            s, dec, i, n = d.decode("utf-8", "ignore"), json.JSONDecoder(), d.decode("utf-8", "ignore").index("[") + 1, 0
            while True:
                while i < len(s) and s[i] in " \t\r\n,":
                    i += 1
                try:
                    rec, i = dec.raw_decode(s, i)
                except ValueError:
                    break
                text += sum(len(x.encode("utf-8")) for x in text_of(rec))
                n = i
            used += len(s[:n].encode("utf-8")) * len(raw) / len(d)
            continue
        whole = d[: d.rfind(b"\n") + 1] if len(raw) < size else d
        for line in whole.splitlines():
            if line.strip():
                text += len(line) if path.endswith(".txt") else sum(len(s.encode("utf-8")) for s in text_of(json.loads(line)))
        used += len(raw) * len(whole) / len(d)  # file bytes behind the complete lines
    return text / used, f"first 4 MB of {len(pick)} files ({pick[0][0].rsplit('.', 1)[-1]}), read in memory"


def main(csv_path, fert_path):
    packs = json.load(open(fert_path, encoding="utf-8"))["packs"]
    rate = {k: v["p1536_bytes_per_token"] for k, v in packs.items()}
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    cols = list(rows[0].keys())
    new = "tokens_p1536_B" in cols  # new_sources_preliminary.csv layout
    for r in rows:
        if r["tokens_p1536_B" if new else "tokens_p1536"]:
            continue
        paths = r["subset" if new else "hub_paths"]
        stored = float(r["stored_size_GB"]) * 1e9 if new and r["stored_size_GB"] else float(r.get("stored_bytes") or 0)
        if not (paths and stored):
            continue
        try:
            ratio, how = jsonl_ratio(r["hub_id"], r["revision"], paths)
            if ratio is None:
                ratio, how = text_ratio(r["hub_id"], r["revision"] or "main", paths)
        except Exception as e:  # gated without access, or unreadable file
            ratio, how = None, f"not read: {type(e).__name__}"
        bpt = rate.get(r.get("pack_id") or r.get("rate_pack")) or mean(rate[p] for p in PART_PACKS[r["part"]])
        print(f"{r['dataset'][:38]:38} ratio={ratio and round(ratio, 3)}  {how}", flush=True)
        if not ratio:
            continue
        tok = stored * ratio / bpt
        if new:
            r["tokens_p1536_B"] = f"{tok / 1e9:.1f}" if tok >= 1e9 else f"{tok / 1e9:.3f}"
            note = f"tokens from {how}"
            r["notes"] = "; ".join(x for x in [note, r["notes"].replace("tokens not measured (jsonl or gated, no Parquet footer read)", "").strip("; ")] if x)
        else:
            r["text_bytes"], r["tokens_p1536"], r["text_source"] = str(int(stored * ratio)), str(int(tok)), how
    w = csv.DictWriter(open(csv_path, "w", newline="", encoding="utf-8"), fieldnames=cols)
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
