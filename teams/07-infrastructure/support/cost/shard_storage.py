"""Shard count, storage size, shard listing and streaming rate, from Team 1's shards_summary.json (Lab 5, core task 2).

In simple words: the brief's formula is unique tokens / 2^26. Team 1's sharder does not fill shards to 2^26: it writes
each pack's part into its own shards and opens a new one only when a part passes 2^26 tokens (a document is never
split). So the real count is per part, and most shards are part-full. This script reports both counts from the shard
stage's own summary, then the bytes on disk, the number of files to list, and the read rate a training run needs.

    python support/cost/shard_storage.py --summary <run>/shards/shards_summary.json \\
        --label "corpus-v1" --rate "8 GPUs at 50k tokens/s each=400000"

Sizes follow Team 1's shard format (teams/01-data-a/shards/shard_writer.py, format brahmic_u32_v2+doc_index):
  <shard>.bin        1,024-byte header + 4 bytes per token (uint32; the p1536 vocabulary has 131,072 ids, so uint16
                     cannot hold them). Every document ends with one EOS, so tokens here include one EOS per document.
  <shard>.idx.npy    int64 start of each document plus the end: 8 x (docs + 1) bytes + a 128-byte .npy header.
  <shard>.docs.parquet, .quality_report.json, .dump.md, .json (manifest): small, not in the summary; not counted here.
Only the stdlib is used, so it runs anywhere the summary can be read.
"""
import argparse
import hashlib
import json
import math
import sys

SHARD_TOKENS = 2 ** 26          # Team 1's default --tokens per shard (about 67 million)
BIN_HEADER_BYTES = 1024         # 256 little-endian int32 (verify_shards.py HEADER_BYTES)
TOKEN_BYTES = 4                 # uint32
NPY_HEADER_BYTES = 128          # .npy v1.0 header of a 1-D int64 array
INDEX_BYTES = 8                 # int64 per index entry
VOCAB = 131_072                 # p1536 tokenizer (shard_writer.py VOCAB): above 65,535, so 2-byte ids cannot be used
FILES_PER_SHARD = 6             # .bin, .idx.npy, .docs.parquet, .quality_report.json, .dump.md, .json
FILES_PER_FOLDER = 1            # cleaning_pipeline.json, one per shard folder
LIST_PAGE = 1000                # keys per LIST request on S3-compatible stores
SPLITS = ("train", "validation")
VALIDATION_DIRS = ("heldout", "validation", "val")
GIB = 1024 ** 3


def split_of(part_key):
    """train/<pack>/part-*.parquet is train; heldout/ (or validation/, val/) becomes the validation split."""
    head = part_key.replace("\\", "/").split("/", 1)[0]
    if head == "train":
        return "train"
    if head in VALIDATION_DIRS:
        return "validation"
    raise ValueError(f"part {part_key!r}: unknown split folder {head!r}")


def analyse(summary, shard_tokens=None):
    """Per split: part statuses, documents, tokens, shard counts (formula and actual), fill and bytes."""
    shard_tokens = shard_tokens or summary.get("settings", {}).get("tokens") or SHARD_TOKENS
    out = {s: {"statuses": {}, "parts_written": 0, "docs": 0, "tokens": 0, "shards": 0, "per_part_ceil": 0,
               "largest_shard": 0, "smallest_shard": None, "bin_bytes": 0, "idx_bytes": 0, "problems": []}
           for s in SPLITS}
    for key, part in sorted(summary["parts"].items()):
        s = out[split_of(key)]
        status = part.get("status", "?")
        s["statuses"][status] = s["statuses"].get(status, 0) + 1
        if status != "written":
            continue
        shards = part.get("shards", [])
        tok = sum(x["tokens"] for x in shards)
        docs = sum(x["docs"] for x in shards)
        if tok != part.get("tokens", tok) or docs != part.get("docs", docs):
            s["problems"].append(f"{key}: shard tokens/docs {tok:,}/{docs:,} != part {part.get('tokens'):,}/{part.get('docs'):,}")
        for x in shards:
            if x["tokens"] > shard_tokens:
                s["problems"].append(f"{x['shard_id']}: {x['tokens']:,} tokens, above {shard_tokens:,}")
            s["largest_shard"] = max(s["largest_shard"], x["tokens"])
            s["smallest_shard"] = x["tokens"] if s["smallest_shard"] is None else min(s["smallest_shard"], x["tokens"])
            s["bin_bytes"] += BIN_HEADER_BYTES + TOKEN_BYTES * x["tokens"]
            s["idx_bytes"] += NPY_HEADER_BYTES + INDEX_BYTES * (x["docs"] + 1)
        s["parts_written"] += 1
        s["docs"] += docs
        s["tokens"] += tok
        s["shards"] += len(shards)
        s["per_part_ceil"] += math.ceil(tok / shard_tokens)
    for s in out.values():
        s["formula_shards"] = math.ceil(s["tokens"] / shard_tokens)
        s["fill"] = s["tokens"] / (s["shards"] * shard_tokens) if s["shards"] else None
        s["uint16_bin_bytes"] = s["bin_bytes"] - (TOKEN_BYTES - 2) * s["tokens"]
    total = {k: sum(out[s][k] for s in SPLITS) for k in
             ("parts_written", "docs", "tokens", "shards", "per_part_ceil", "bin_bytes", "idx_bytes", "uint16_bin_bytes")}
    total["formula_shards"] = math.ceil(total["tokens"] / shard_tokens)
    total["fill"] = total["tokens"] / (total["shards"] * shard_tokens) if total["shards"] else None
    total["files"] = total["shards"] * FILES_PER_SHARD + FILES_PER_FOLDER
    total["list_requests"] = math.ceil(total["files"] / LIST_PAGE)
    return {"shard_tokens": shard_tokens, "splits": out, "total": total}


def streaming(train_tokens, mean_shard_tokens, rate_tokens_s):
    """What a run reading the train shards at this rate needs: payload read rate, time per shard, time per pass."""
    return {"tokens_per_s": rate_tokens_s,
            "read_mib_s": rate_tokens_s * TOKEN_BYTES / 1024 ** 2,
            "s_per_mean_shard": mean_shard_tokens / rate_tokens_s if mean_shard_tokens else None,
            "s_per_full_shard": SHARD_TOKENS / rate_tokens_s,
            "h_per_train_pass": train_tokens / rate_tokens_s / 3600}


def parse_rate(text):
    """'label=tokens_per_s' (or just a number) -> (label, float)."""
    label, _, value = text.rpartition("=")
    return (label or f"{float(value):,.0f} tokens/s"), float(value.replace(",", "").replace("_", ""))


def fmt_int(n):
    return "n/a" if n is None else f"{n:,}"


def fmt_gib(n):
    return f"{n / GIB:,.2f}"


def report(path, summary, result, label, rates):
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    st = summary.get("settings", {})
    sp, tot, S = result["splits"], result["total"], result["shard_tokens"]
    cols = [*SPLITS, "total"]
    row = lambda name, f: f"| {name} | " + " | ".join(f(sp[c]) if c in sp else f(tot) for c in cols) + " |"
    lines = [
        f"## Shard count and storage: {label}", "",
        f"Input: `{path}` (sha256 `{sha[:16]}…`), run `{summary.get('run_id')}`, dataset `{st.get('dataset_version')}`, "
        f"tokenizer `{str(st.get('tokenizer_sha256'))[:12]}…`, shard limit {S:,} tokens.", "",
        "Part statuses: " + "; ".join(
            f"{s} " + ", ".join(f"{k} {v}" for k, v in sorted(sp[s]["statuses"].items())) for s in SPLITS if sp[s]["statuses"]), "",
        "### Shard count", "",
        "| | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols),
        row("Parts written", lambda d: fmt_int(d["parts_written"])),
        row("Documents", lambda d: fmt_int(d["docs"])),
        row("Tokens (incl. one EOS per document)", lambda d: fmt_int(d["tokens"])),
        row(f"Formula: ceil(tokens / {S:,})", lambda d: fmt_int(d["formula_shards"])),
        row(f"Per part: sum of ceil(part tokens / {S:,})", lambda d: fmt_int(d["per_part_ceil"])),
        row("**Actual shards written**", lambda d: f"**{fmt_int(d['shards'])}**"),
        row("Mean fill (tokens / (shards x limit))", lambda d: "n/a" if d["fill"] is None else f"{d['fill']:.1%}"),
    ]
    lines += [f"| Largest / smallest shard | " + " | ".join(
        f"{fmt_int(sp[s]['largest_shard'])} / {fmt_int(sp[s]['smallest_shard'])}" for s in SPLITS) + " | |", ""]
    lines += [
        "### Storage (bytes the summary determines)", "",
        "| | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols),
        row(".bin payload, uint32 (GiB)", lambda d: fmt_gib(d["bin_bytes"])),
        row(".idx.npy document index (GiB)", lambda d: fmt_gib(d["idx_bytes"])),
        row("**.bin + .idx.npy (GiB)**", lambda d: f"**{fmt_gib(d['bin_bytes'] + d['idx_bytes'])}**"),
        row(".bin if ids were uint16 (GiB), not usable", lambda d: fmt_gib(d["uint16_bin_bytes"])), "",
        f"uint16 is not usable: the p1536 vocabulary has {VOCAB:,} ids (above 65,535), so ids are 4 bytes and the payload "
        "is twice the 2-byte size. Not counted: `.docs.parquet`, `.quality_report.json`, `.dump.md` and the manifest `.json` "
        "per shard (IDs and counts only; measure them on disk).", "",
        "### Shard listing", "",
        f"Shard files sit flat in one folder: {tot['shards']:,} shards x {FILES_PER_SHARD} files + {FILES_PER_FOLDER} "
        f"`cleaning_pipeline.json` = **{tot['files']:,} files**, {tot['list_requests']:,} LIST request(s) at "
        f"{LIST_PAGE:,} keys each on an S3-compatible store. A loader needs only the `.json` manifests to plan "
        f"({tot['shards']:,} small reads), then the `.bin` and `.idx.npy` of each shard it reads.", "",
    ]
    if rates:
        train = sp["train"]
        mean = train["tokens"] / train["shards"] if train["shards"] else 0
        lines += ["### Streaming (train split)", "",
                  "| Rate | Tokens/s | Read MiB/s (payload) | s per mean shard | s per full 2^26 shard | h per pass over train |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, r in rates:
            x = streaming(train["tokens"], mean, r)
            per_mean = "n/a" if x["s_per_mean_shard"] is None else f"{x['s_per_mean_shard']:,.0f}"
            lines.append(f"| {name} | {r:,.0f} | {x['read_mib_s']:,.2f} | {per_mean} | "
                         f"{x['s_per_full_shard']:,.0f} | {x['h_per_train_pass']:,.2f} |")
        lines += ["", f"Read rate = tokens/s x {TOKEN_BYTES} bytes; the index adds 8 bytes per document. "
                  "A pass is one read of every train token; the token budget sets how many passes.", ""]
    problems = [p for s in SPLITS for p in sp[s]["problems"]]
    if problems:
        lines += ["### Problems", "", *[f"- {p}" for p in problems], ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--summary", required=True, help="Team 1's shards_summary.json")
    ap.add_argument("--label", default=None, help="what the summary is, e.g. 'corpus-v1' or 'sample v0 rehearsal'")
    ap.add_argument("--shard-tokens", type=int, default=None, help="shard limit; default: settings.tokens in the summary")
    ap.add_argument("--rate", action="append", default=[], metavar="LABEL=TOKENS_PER_S",
                    help="a training read rate for the streaming table (repeatable); give its source in the label")
    ap.add_argument("--json", default=None, help="also write the numbers as JSON here (for the cost table)")
    a = ap.parse_args(argv)
    summary = json.load(open(a.summary, encoding="utf-8"))
    result = analyse(summary, a.shard_tokens)
    rates = [parse_rate(r) for r in a.rate]
    print(report(a.summary, summary, result, a.label or summary.get("run_id", "?"), rates))
    if a.json:
        train = result["splits"]["train"]
        mean = train["tokens"] / train["shards"] if train["shards"] else 0
        result["streaming"] = {name: streaming(train["tokens"], mean, r) for name, r in rates}
        result["input"] = {"summary": a.summary, "label": a.label, "run_id": summary.get("run_id")}
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    return 1 if any(result["splits"][s]["problems"] for s in SPLITS) else 0


if __name__ == "__main__":
    sys.exit(main())
