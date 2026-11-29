"""Fill token counts that text_bytes.py left empty: rows stored as jsonl (plain, .gz or .zst), and gated Parquet rows.

jsonl rows: reads only the first 4 MB of up to 3 files per row (first, middle, last), in memory; nothing is saved.
  ratio = UTF-8 bytes of the text field(s) in the complete lines / file bytes those lines take, then
  text bytes = stored bytes x ratio. Text field = "text" or "content"; if a record has neither
  (for example commits), all its string values are counted.
Parquet rows: same footer method as text_bytes.py (needs a Hub token that accepted the terms for gated repos).
Tokens = text bytes / p1536 bytes per token: the row's own pack rate if it has one, else the mean of its part's packs.

Usage: python jsonl_sample.py dataset_list.csv|new_sources_preliminary.csv ../../03-tokenizer/results/fertility_domains.json
Handles both CSV layouts; rows that already have a token count are skipped.
"""
import csv, json, sys, zlib
from statistics import mean
import zstandard
from huggingface_hub import HfApi, HfFileSystem
from text_bytes import PART_PACKS, TEXT_COLS, text_ratio

HEAD = 4 * 2**20
EXT = (".jsonl", ".json", ".jsonl.gz", ".json.gz", ".jsonl.zst", ".zst")
api, fs = HfApi(), HfFileSystem()


def decode(name, raw):
    if name.endswith(".gz"):
        return zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw)
    if name.endswith(".zst"):
        return zstandard.ZstdDecompressor().decompressobj().decompress(raw)
    return raw


def text_of(rec):
    vals = [rec[k] for k in TEXT_COLS if isinstance(rec.get(k), str)]
    return vals or [v for v in rec.values() if isinstance(v, str)]


def jsonl_ratio(repo, rev, paths):
    files = []
    for p in paths.split(";"):
        files += [f for f in api.list_repo_tree(repo, repo_type="dataset", path_in_repo=None if p == "." else p,
                                                revision=rev or None, recursive=True)
                  if getattr(f, "size", None) and f.path.endswith(EXT)]
    if not files:
        return None, "no jsonl files"
    pick = list({f.path: f for f in ([files[i * (len(files) - 1) // 2] for i in range(3)] if len(files) >= 3 else files)}.values())
    text = used = 0
    for f in pick:
        with fs.open(f"datasets/{repo}@{rev or 'main'}/{f.path}", block_size=HEAD) as fh:
            raw = fh.read(HEAD)
        d = decode(f.path, raw)
        whole = d[: d.rfind(b"\n") + 1] if len(raw) < f.size else d
        for line in whole.splitlines():
            if line.strip():
                text += sum(len(s.encode("utf-8")) for s in text_of(json.loads(line)))
        used += len(raw) * len(whole) / len(d)  # file bytes behind the complete lines
    return text / used, f"first 4 MB of {len(pick)} files ({pick[0].path.rsplit('.', 1)[-1]}), read in memory"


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
        if not (paths and stored) or r["access"] == "gated-manual":
            continue
        try:
            ratio, how = jsonl_ratio(r["hub_id"], r["revision"], paths)
            if ratio is None:
                ratio, how = text_ratio(r["hub_id"], r["revision"] or "main", paths)
        except Exception as e:  # gated without access, or unreadable file
            ratio, how = None, f"not read: {type(e).__name__}"
        bpt = rate.get(r.get("pack_id")) or mean(rate[p] for p in PART_PACKS[r["part"]])
        print(f"{r['dataset'][:38]:38} ratio={ratio and round(ratio, 3)}  {how}", flush=True)
        if not ratio:
            continue
        tok = stored * ratio / bpt
        if new:
            r["tokens_p1536_B"] = f"{tok / 1e9:.1f}"
            note = f"tokens from {how}"
            r["notes"] = "; ".join(x for x in [note, r["notes"].replace("tokens not measured (jsonl or gated, no Parquet footer read)", "").strip("; ")] if x)
        else:
            r["text_bytes"], r["tokens_p1536"], r["text_source"] = str(int(stored * ratio)), str(int(tok)), how
    w = csv.DictWriter(open(csv_path, "w", newline="", encoding="utf-8"), fieldnames=cols)
    w.writeheader()
    w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
