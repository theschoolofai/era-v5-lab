"""Shard count, storage size, shard listing and streaming rate, from Team 1's shards_summary.json (Lab 5, core task 2).

In simple words: the brief's formula is unique tokens / 2^26. Team 1's sharder does not fill shards to 2^26: it writes
each pack's part into its own shards and opens a new one only when a part passes 2^26 tokens (a document is never
split). So the real count is per part, and most shards are part-full. This script reports both counts from the shard
stage's own summary, then the bytes on disk, the number of files to list, and the read rate a training run needs.

    python support/cost/shard_storage.py --summary <run>/shards/shards_summary.json --label "corpus-v1" \\
        --dryrun-metrics <dryrun2>/metrics.jsonl --dryrun-summary <dryrun2>/summary.json \\
        --tokens "full supply=7080.8e9" --budget "Stage 1=20e12@30"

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
import statistics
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
DRYRUN_LABEL = "dry run 2 shape, not the production model"
MIB, GIB, TIB = 1024 ** 2, 1024 ** 3, 1024 ** 4
MB, TB = 1000 ** 2, 1000 ** 4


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


def streaming(train_tokens, mean_shard_tokens, rate_tokens_s):
    """What a run reading the train shards at this rate needs: payload read rate, time per shard, time per pass."""
    return {"tokens_per_s": rate_tokens_s,
            "read_mib_s": rate_tokens_s * TOKEN_BYTES / MIB,
            "s_per_mean_shard": mean_shard_tokens / rate_tokens_s if mean_shard_tokens else None,
            "s_per_full_shard": SHARD_TOKENS / rate_tokens_s,
            "h_per_train_pass": train_tokens / rate_tokens_s / 3600}


def budget(tokens, days):
    """A token budget trained in so many days: the average read rate it implies."""
    rate = tokens / (days * 86400)
    return {"tokens": tokens, "days": days, "tokens_per_s": rate,
            "read_mb_s": rate * TOKEN_BYTES / MB, "read_mib_s": rate * TOKEN_BYTES / MIB}


def burst(ranks, shard_tokens=SHARD_TOKENS):
    """Start or restore of one node, if each rank opens its own full shard and keeps the next one on local disk."""
    shard = BIN_HEADER_BYTES + TOKEN_BYTES * shard_tokens
    return {"ranks": ranks, "shard_bytes": shard, "burst_bytes": ranks * shard, "local_disk_bytes": 2 * ranks * shard}


def parse_named(text, what="value"):
    """'label=number' (or just a number) -> (label, float). Commas and underscores in the number are ignored."""
    label, _, value = text.rpartition("=")
    number = float(value.replace(",", "").replace("_", ""))
    return (label or f"{number:,.0f} {what}"), number


def parse_budget(text):
    """'label=tokens@days' -> (label, tokens, days)."""
    label, _, value = text.rpartition("=")
    tokens, _, days = value.partition("@")
    if not days:
        raise ValueError(f"--budget {text!r}: use label=tokens@days, e.g. 'Stage 1=20e12@30'")
    tokens, days = float(tokens.replace(",", "").replace("_", "")), float(days)
    return (label or f"{tokens:,.0f} tokens in {days:g} days"), tokens, days


def fmt_int(n):
    return "n/a" if n is None else f"{n:,}"


def fmt_gib(n):
    return f"{n / GIB:,.2f}"


def build(summary, shard_tokens=None, projections=(), dryrun=None, rates=(), budgets=(), ranks=8):
    """Every number of the report, as one dict (also what --json writes)."""
    result = analyse(summary, shard_tokens)
    S = result["shard_tokens"]
    train = result["splits"]["train"]
    mean = train["tokens"] / train["shards"] if train["shards"] else 0
    result["projections"] = {name: project(t, S) for name, t in projections}
    stream_rates = []
    if dryrun:
        result["dryrun"] = dryrun
        r = dryrun["rates"]
        # only real tokens come from the shards; the padding is made in memory, so it is not read
        stream_rates += [(f"{DRYRUN_LABEL}: scored tokens/s, wall clock", r["wall_scored"]["value"]),
                         (f"{DRYRUN_LABEL}: scored tokens/s, inside steps", r["step_scored"]["value"])]
    stream_rates += list(rates)
    result["streaming"] = {name: streaming(train["tokens"], mean, v) for name, v in stream_rates}
    result["budgets"] = {}
    for name, tokens, days in budgets:
        b = budget(tokens, days)
        # passes over a projection when one is given (the sample's train split is far too small to read as a supply)
        b["passes"] = ({p: tokens / t for p, t in projections} if projections else
                       {"summary train split": tokens / train["tokens"] if train["tokens"] else None})
        result["budgets"][name] = b
    result["burst"] = burst(ranks, S)
    return result


def report(path, summary, result, label):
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
    if result["projections"]:
        lines += ["### Projection: token totals with no shards yet", "",
                  "| Scenario | Tokens | Shards, formula (lower bound) | .bin payload (TiB) | (TB) |", "|---|---:|---:|---:|---:|"]
        for name, p in result["projections"].items():
            lines.append(f"| {name} | {p['tokens']:,.0f} | {p['min_shards']:,} | {p['bin_bytes'] / TIB:,.1f} | "
                         f"{p['bin_bytes'] / TB:,.1f} |")
        fill = sp["train"]["fill"]
        lines += ["", f"Shards = ceil(tokens / {S:,}); payload = 4 bytes x tokens + {BIN_HEADER_BYTES:,} bytes x shards. "
                  "The count is a lower bound: the sharder writes per part, and the summary above shows "
                  f"{tot['shards']:,} shards where the formula gives {tot['formula_shards']:,}"
                  + (f" (mean fill {fill:.1%})." if fill else "."), ""]
    if "dryrun" in result:
        d = result["dryrun"]
        lines += [f"### Training rate ({DRYRUN_LABEL})", "",
                  f"{d['steps']:,} steps, {d['wall_seconds']:,.1f} s wall clock, "
                  f"{', '.join(f'{p:,}' for p in d['positions_per_step'])} input positions a step; "
                  f"{d['scored_share']:.1%} of positions are scored tokens (row fill).", "",
                  "| Rate | Tokens/s | Formula |", "|---|---:|---|"]
        names = {"wall_scored": "Scored tokens/s, wall clock", "step_scored": "Scored tokens/s, inside steps",
                 "wall_positions": "Input positions/s, wall clock", "step_positions": "Input positions/s, inside steps"}
        for key, name in names.items():
            r = d["rates"][key]
            lines.append(f"| {name} | {r['value']:,.0f} | {r['formula']} |")
        lines += ["", "Scored tokens are the real tokens: read from the shards, predicted and counted in the loss. "
                  "Input positions add the right padding that fills each row (made in memory, not read). "
                  "Wall clock includes evaluations and saves, which a node-hour also pays for.", ""]
    if result["streaming"]:
        lines += ["### Streaming (train split of the summary)", "",
                  "| Rate | Tokens/s | Read MiB/s (payload) | s per mean shard | s per full 2^26 shard | h per pass over train |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, x in result["streaming"].items():
            per_mean = "n/a" if x["s_per_mean_shard"] is None else f"{x['s_per_mean_shard']:,.0f}"
            lines.append(f"| {name} | {x['tokens_per_s']:,.0f} | {x['read_mib_s']:,.3f} | {per_mean} | "
                         f"{x['s_per_full_shard']:,.0f} | {x['h_per_train_pass']:,.2f} |")
        lines += ["", f"Read rate = tokens/s x {TOKEN_BYTES} bytes; the index adds 8 bytes per document.", ""]
    if result["budgets"]:
        heads = list(next(iter(result["budgets"].values()))["passes"])
        lines += ["### Token budget", "",
                  "| Budget | Tokens | Days | Average tokens/s | Read MB/s | Read MiB/s | " +
                  " | ".join(f"Passes over {h}" for h in heads) + " |",
                  "|---|---:|---:|---:|---:|---:|" + "---:|" * len(heads)]
        for name, b in result["budgets"].items():
            passes = " | ".join("n/a" if b["passes"][h] is None else f"{b['passes'][h]:,.2f}" for h in heads)
            lines.append(f"| {name} | {b['tokens']:,.0f} | {b['days']:g} | {b['tokens_per_s']:,.0f} | "
                         f"{b['read_mb_s']:,.1f} | {b['read_mib_s']:,.1f} | {passes} |")
        lines += ["", "Average tokens/s = tokens / (days x 86,400); read = that x 4 bytes. Passes = budget / unique tokens.", ""]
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
    ap.add_argument("--summary", required=True, help="Team 1's shards_summary.json")
    ap.add_argument("--label", default=None, help="what the summary is, e.g. 'corpus-v1' or 'sample v0 rehearsal'")
    ap.add_argument("--shard-tokens", type=int, default=None, help="shard limit; default: settings.tokens in the summary")
    ap.add_argument("--tokens", action="append", default=[], metavar="LABEL=TOKENS",
                    help="a token total with no shards yet, for the projection table (repeatable); give its source in the label")
    ap.add_argument("--dryrun-metrics", default=None, help="a run's metrics.jsonl, for measured training rates")
    ap.add_argument("--dryrun-summary", default=None, help="the same run's summary.json (wall_seconds)")
    ap.add_argument("--rate", action="append", default=[], metavar="LABEL=TOKENS_PER_S",
                    help="another training read rate for the streaming table (repeatable); give its source in the label")
    ap.add_argument("--budget", action="append", default=[], metavar="LABEL=TOKENS@DAYS",
                    help="a token budget and the days to train it, e.g. 'Stage 1=20e12@30' (repeatable)")
    ap.add_argument("--ranks", type=int, default=8, help="ranks (GPUs) per node, for the start/restore burst")
    ap.add_argument("--json", default=None, help="also write the numbers as JSON here (for the cost table)")
    a = ap.parse_args(argv)
    if bool(a.dryrun_metrics) != bool(a.dryrun_summary):
        ap.error("--dryrun-metrics and --dryrun-summary go together")
    summary = json.load(open(a.summary, encoding="utf-8"))
    dryrun = None
    if a.dryrun_metrics:
        with open(a.dryrun_metrics, encoding="utf-8") as f:
            metrics = [json.loads(line) for line in f if line.strip()]
        dryrun = dryrun_rates(metrics, json.load(open(a.dryrun_summary, encoding="utf-8"))["wall_seconds"])
        dryrun["source"] = {"metrics": a.dryrun_metrics, "summary": a.dryrun_summary, "label": DRYRUN_LABEL}
    result = build(summary, a.shard_tokens, [parse_named(t, "tokens") for t in a.tokens], dryrun,
                   [parse_named(r, "tokens/s") for r in a.rate], [parse_budget(b) for b in a.budget], a.ranks)
    print(report(a.summary, summary, result, a.label or summary.get("run_id", "?")))
    if a.json:
        result["input"] = {"summary": a.summary, "label": a.label, "run_id": summary.get("run_id")}
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    return 1 if any(result["splits"][s]["problems"] for s in SPLITS) else 0


if __name__ == "__main__":
    sys.exit(main())
