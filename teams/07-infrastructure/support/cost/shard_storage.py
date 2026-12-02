"""Shard count, storage size, shard listing and streaming rate, from Team 1's shards_summary.json (Lab 5, core task 2).

In simple words: the brief's formula is unique tokens / 2^26. Team 1's sharder does not fill shards to 2^26: it writes
each pack's part into its own shards and opens a new one only when a part passes 2^26 tokens (a document is never
split). So the real count is per part, and most shards are part-full. This script reports both counts from the shard
stage's own summary, then the bytes on disk, the number of files to list, and the read rate a training run needs.

    python teams/07-infrastructure/support/cost/shard_storage.py      # the inputs file next to this script
    python teams/07-infrastructure/support/cost/shard_storage.py --summary <corpus-v1>/shards_summary.json --label corpus-v1

The shared inputs file (data_capacity_inputs.json) names the summary, the dry run whose measured rates set the
streaming table, the full supply (a token total with no shards yet), token budgets and GPUs per node, each with its
source. Paths in it are relative to the repository root.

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
import os
import statistics
import sys
from pathlib import Path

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
DRYRUN_LABEL = "dry run 2 shape, not the production model"
MIB, GIB, TIB = 1024 ** 2, 1024 ** 3, 1024 ** 4
MB, TB = 1000 ** 2, 1000 ** 4
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]  # support/cost -> support -> 07-infrastructure -> teams -> repo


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


def project(tokens, shard_tokens=SHARD_TOKENS):
    """A token total with no shards_summary yet (e.g. the full supply): the formula count, a lower bound, and its payload."""
    shards = math.ceil(tokens / shard_tokens)
    return {"tokens": tokens, "min_shards": shards, "bin_bytes": TOKEN_BYTES * tokens + BIN_HEADER_BYTES * shards}


def dryrun_rates(metrics, wall_seconds):
    """Training rates from a run's metrics.jsonl: scored tokens (the real tokens, read from the shards and in the loss)
    and input positions (scored tokens plus right padding: train_week2.py counts x.numel()), over the wall clock (what a
    node-hour pays for: steps, evals and saves) and inside steps (median per step, step 1 left out: it holds the warm-up)."""
    steps = [r for r in metrics if "perf/step_ms" in r]
    if not steps:
        raise ValueError("metrics: no line with perf/step_ms")
    pos = sum(r["train/input_positions"] for r in steps)
    scored = sum(r["train/scored_tokens"] for r in steps)
    timed = [r for r in steps if r["step"] > 1] or steps
    per_step = lambda key: statistics.median(r[key] * 1000 / r["perf/step_ms"] for r in timed)
    positions_per_step = sorted({r["train/input_positions"] for r in steps})
    return {
        "steps": len(steps), "wall_seconds": wall_seconds, "positions": pos, "scored": scored,
        "positions_per_step": positions_per_step, "scored_share": scored / pos,
        "rates": {
            "wall_positions": {"value": pos / wall_seconds, "formula": f"{pos:,} positions / {wall_seconds:,.1f} s wall"},
            "wall_scored": {"value": scored / wall_seconds, "formula": f"{scored:,} scored tokens / {wall_seconds:,.1f} s wall"},
            "step_positions": {"value": per_step("train/input_positions"),
                               "formula": f"median over {len(timed):,} steps of input_positions / step_ms x 1000"},
            "step_scored": {"value": per_step("train/scored_tokens"),
                            "formula": f"median over {len(timed):,} steps of scored_tokens / step_ms x 1000"},
        }}


def streaming(rate_tokens_s, shard_tokens=SHARD_TOKENS):
    """What a run reading real tokens at this rate needs from the shards: payload read rate, and how long one full shard
    lasts (how often the next shard must be ready)."""
    return {"tokens_per_s": rate_tokens_s, "read_mib_s": rate_tokens_s * TOKEN_BYTES / MIB,
            "h_per_full_shard": shard_tokens / rate_tokens_s / 3600}


def budget(tokens):
    """A token budget: the average read rate it needs is (tokens x 4 bytes) / run time, i.e. read_mb_s_x_days / days."""
    return {"tokens": tokens, "read_mb_s_x_days": tokens * TOKEN_BYTES / 86400 / MB}


def burst(ranks, shard_tokens=SHARD_TOKENS):
    """Start or restore of one node, if each rank opens its own full shard and keeps the next one on local disk."""
    shard = BIN_HEADER_BYTES + TOKEN_BYTES * shard_tokens
    return {"ranks": ranks, "shard_bytes": shard, "burst_bytes": ranks * shard, "local_disk_bytes": 2 * ranks * shard}


def fmt_int(n):
    return "n/a" if n is None else f"{n:,}"


def fmt_bytes(n):
    """GiB below 1 TiB, else TiB with decimal TB beside it."""
    if n < TIB:
        return f"{n / GIB:,.2f} GiB"
    return f"{n / TIB:,.1f} TiB ({n / TB:,.1f} TB)"


def build(summary, shard_tokens=None, projections=(), dryrun=None, rates=(), budgets=(), ranks=8):
    """Every number of the report, as one dict (also what --json writes).
    projections: [{name, tokens, source}]; rates: [{name, tokens_per_s, source}]; budgets: [{name, tokens, source,
    example_days}]."""
    result = analyse(summary, shard_tokens)
    S = result["shard_tokens"]
    result["projections"] = [{**p, **project(p["tokens"], S)} for p in projections]
    stream_rates = []
    if dryrun:
        result["dryrun"] = dryrun
        r = dryrun["rates"]
        # only real tokens come from the shards; the padding is made in memory, so it is not read
        stream_rates += [{"name": "real tokens, wall clock", "tokens_per_s": r["wall_scored"]["value"]},
                         {"name": "real tokens, inside steps", "tokens_per_s": r["step_scored"]["value"]}]
    stream_rates += list(rates)
    result["streaming"] = [{**x, **streaming(x["tokens_per_s"], S)} for x in stream_rates]
    result["budgets"] = []
    for b in budgets:
        x = {**b, **budget(b["tokens"])}
        x["examples"] = {str(d): x["read_mb_s_x_days"] / d for d in b.get("example_days", [])}
        x["passes"] = {p["name"]: b["tokens"] / p["tokens"] for p in projections}
        result["budgets"].append(x)
    result["burst"] = burst(ranks, S)
    return result


def report(path, summary, result, label):
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    inside = os.path.abspath(path).startswith(str(REPO) + os.sep)
    path = os.path.relpath(os.path.abspath(path), REPO) if inside else path  # shown from the repository root
    st = summary.get("settings", {})
    sp, tot, S = result["splits"], result["total"], result["shard_tokens"]
    cols = [*SPLITS, "total"]
    row = lambda name, f: f"| {name} | " + " | ".join(f(sp[c]) if c in sp else f(tot) for c in cols) + " |"
    lines = [
        f"Shard summary: {label}: `{path}` (sha256 `{sha[:16]}…`), run `{summary.get('run_id')}`, dataset "
        f"`{st.get('dataset_version')}`, tokenizer `{str(st.get('tokenizer_sha256'))[:12]}…`, shard limit {S:,} tokens. "
        "Part statuses: " + "; ".join(
            f"{s} " + ", ".join(f"{k} {v}" for k, v in sorted(sp[s]["statuses"].items())) for s in SPLITS if sp[s]["statuses"])
        + ".", "",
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
    # storage: the summary (measured, from its shards) beside each projection (estimated from its token total)
    heads = [f"{label} (measured)"] + [f"{p['name']} (estimate)" for p in result["projections"]]
    srow = lambda name, cells: f"| {name} | " + " | ".join(cells) + " |"
    proj = result["projections"]
    lines += [
        "### Storage", "",
        "| | " + " | ".join(heads) + " |", "|---|" + "---:|" * len(heads),
        srow("Tokens", [fmt_int(tot["tokens"])] + [f"{p['tokens']:,.0f}" for p in proj]),
        srow("Shards", [f"{tot['shards']:,} written ({tot['formula_shards']:,} by formula)"]
             + [f"at least {p['min_shards']:,} (formula)" for p in proj]),
        srow(".bin payload, uint32", [fmt_bytes(tot["bin_bytes"])] + [fmt_bytes(p["bin_bytes"]) for p in proj]),
        srow(".idx.npy document index", [fmt_bytes(tot["idx_bytes"])] + ["needs the document count" for _ in proj]),
        srow(".bin if ids were uint16 (not usable)", [fmt_bytes(tot["uint16_bin_bytes"])]
             + [fmt_bytes(p["bin_bytes"] - (TOKEN_BYTES - 2) * p["tokens"]) for p in proj]), "",
        f".bin = 4 bytes x tokens + {BIN_HEADER_BYTES:,} bytes x shards. A projection has no shards yet, so its count is the "
        "formula's, the fewest possible: the sharder fills shards only partly, so the real count is higher. uint16 cannot "
        f"hold the p1536 vocabulary's {VOCAB:,} ids. Not counted: each shard's `.docs.parquet`, `.quality_report.json`, "
        "`.dump.md` and manifest `.json` (IDs and counts only; measure them on disk).", "",
        "### Shard listing", "",
        f"Shard files sit flat in one folder: {tot['shards']:,} shards x {FILES_PER_SHARD} files + {FILES_PER_FOLDER} "
        f"`cleaning_pipeline.json` = **{tot['files']:,} files**, {tot['list_requests']:,} LIST request(s) at "
        f"{LIST_PAGE:,} keys each on an S3-compatible store. A loader needs only the `.json` manifests to plan "
        f"({tot['shards']:,} small reads), then the `.bin` and `.idx.npy` of each shard it reads.", "",
    ]
    if "dryrun" in result:
        d = result["dryrun"]
        lines += [f"### Training rate ({DRYRUN_LABEL})", "",
                  f"{d['steps']:,} steps, {d['wall_seconds']:,.1f} s wall clock, "
                  f"{', '.join(f'{p:,}' for p in d['positions_per_step'])} input positions a step; "
                  f"{d['scored_share']:.1%} of positions are scored tokens (row fill).", "",
                  "| Rate | Tokens/s | Formula |", "|---|---:|---|"]
        names = {"wall_scored": "Real (scored) tokens/s, wall clock", "step_scored": "Real (scored) tokens/s, inside steps",
                 "wall_positions": "Input positions/s, wall clock", "step_positions": "Input positions/s, inside steps"}
        for key, name in names.items():
            r = d["rates"][key]
            lines.append(f"| {name} | {r['value']:,.0f} | {r['formula']} |")
        lines += ["", "Real (scored) tokens are read from the shards, predicted and counted in the loss. Input positions "
                  "add the right padding that fills each row (made in memory, not read). Wall clock includes evaluations "
                  "and saves, which a node-hour also pays for.", ""]
    if result["streaming"]:
        lines += ["### Streaming", ""]
        if "dryrun" in result:
            lines += [f"Rates: {DRYRUN_LABEL}.", ""]
        lines += ["| Rate | Tokens/s | Read MiB/s | Hours to read one full shard |", "|---|---:|---:|---:|"]
        lines += [f"| {x['name']} | {x['tokens_per_s']:,.0f} | {x['read_mib_s']:,.3f} | {x['h_per_full_shard']:,.1f} |"
                  for x in result["streaming"]]
        lines += ["", f"Read MiB/s = tokens/s x {TOKEN_BYTES} bytes (the index adds 8 bytes per document). Hours per full "
                  f"shard = {S:,} tokens / tokens/s: how long the next shard has to be ready.", ""]
    for b in result["budgets"]:
        ex = ", ".join(f"{v:,.1f} MB/s over {d} days" for d, v in b["examples"].items())
        passes = "; ".join(f"{v:,.2f} passes over the {name[:1].lower() + name[1:]}" for name, v in b["passes"].items())
        size = f"{b['tokens'] / 1e12:g}T" if b["tokens"] >= 1e12 else f"{b['tokens']:,.0f}"
        lines += ["### Token budget", "",
                  f"{b['name']}, {size} tokens ({b['source']}): trained over D days, it reads on average "
                  f"**{b['read_mb_s_x_days']:,.1f} / D MB/s**" + (f" ({ex})" if ex else "") + "."
                  + (f" That is {passes}." if passes else ""), "",
                  "Read rate = tokens x 4 bytes / (D x 86,400 s). Passes = budget / unique tokens.", ""]
    b = result["burst"]
    lines += ["### Start and restore burst (one node)", "",
              f"If each of {b['ranks']} ranks opens its own full shard ({b['shard_bytes'] / MIB:,.0f} MiB) at start or "
              f"restore, a node reads **{b['burst_bytes'] / GIB:,.1f} GiB** at once, and keeping the next shard too needs "
              f"**{b['local_disk_bytes'] / GIB:,.1f} GiB** of local disk. Part-full shards need less; this is the upper bound.", ""]
    problems = [p for s in SPLITS for p in sp[s]["problems"]]
    if problems:
        lines += ["### Problems", "", *[f"- {p}" for p in problems], ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", default=str(HERE / "data_capacity_inputs.json"),
                    help="the shared inputs file (default: next to this script)")
    ap.add_argument("--summary", default=None, help="another shards_summary.json than the inputs file's (e.g. corpus-v1)")
    ap.add_argument("--label", default=None, help="what that summary is")
    ap.add_argument("--json", default=None, help="also write the numbers as JSON here")
    a = ap.parse_args(argv)
    inp = json.load(open(a.inputs, encoding="utf-8"))
    sh = inp["shards"]
    summary_path = a.summary or str(REPO / sh["summary"])
    label = a.label or (sh.get("label") if not a.summary else None)
    summary = json.load(open(summary_path, encoding="utf-8"))
    dryrun = None
    if inp.get("dry_run"):
        with open(REPO / inp["dry_run"]["metrics"], encoding="utf-8") as f:
            metrics = [json.loads(line) for line in f if line.strip()]
        dryrun = dryrun_rates(metrics, json.load(open(REPO / inp["dry_run"]["summary"], encoding="utf-8"))["wall_seconds"])
    supply = inp.get("supply")
    projections = [{"name": supply["name"], "tokens": supply["cleaned_tokens"], "source": supply["source"]}] if supply else []
    result = build(summary, sh.get("shard_tokens"), projections, dryrun, sh.get("rates", []),
                   sh.get("budgets", []), inp.get("node", {}).get("gpus", 8))
    print(report(summary_path, summary, result, label or summary.get("run_id", "?")))
    if a.json:
        result["input"] = {"inputs": a.inputs, "summary": summary_path, "label": label}
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    return 1 if any(result["splits"][s]["problems"] for s in SPLITS) else 0


if __name__ == "__main__":
    sys.exit(main())
