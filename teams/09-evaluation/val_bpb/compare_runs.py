#!/usr/bin/env python3
"""Compare two val_bpb.py runs pack by pack and lane by lane (Team 9 task 2: coverage and score differences).

Typical use: A = the held-out text of the sample packs (--packs), B = Team 1's validation shards of the same docs
(--shards). Each row shows docs, UTF-8 bytes, scored tokens and bits per byte for A and B, and B minus A.

Usage (Git Bash):
    python compare_runs.py out_text/val_bpb.json out_shards/val_bpb.json --out compare_text_vs_shards
    python compare_runs.py A.json B.json --label-a "raw text" --label-b "B4 shards" --out <dir>

Writes <out>/compare.json and <out>/compare.md. Reads only the two val_bpb.json files.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("mode") not in ("packs", "shards"):
        sys.exit(f"{path}: mode {doc.get('mode')!r}; compare_runs.py compares --packs and --shards runs")
    return doc


def pct(b, a):
    return None if not a else 100.0 * (b - a) / a


def fmt(x, spec):
    return "" if x is None else format(x, spec)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path, help="first run's val_bpb.json (e.g. the text run)")
    ap.add_argument("b", type=Path, help="second run's val_bpb.json (e.g. the shard run)")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    da, db = load(args.a), load(args.b)
    for doc, path in ((da, args.a), (db, args.b)):
        if doc["header"]["weights"].get("random_init"):
            print(f"note: {path} used random weights, so its bits per byte mean nothing (counts still compare)")
    wa = da["header"]["weights"].get("weights_sha256", "random init")
    wb = db["header"]["weights"].get("weights_sha256", "random init")
    if wa != wb:
        print(f"WARNING: the two runs used different weights ({wa[:16]} vs {wb[:16]}); score differences mix both causes")

    pa = {r["pack"]: r for r in da["result"]["packs"]}
    pb = {r["pack"]: r for r in db["result"]["packs"]}
    rows = []
    for pack in sorted(set(pa) | set(pb)):
        a, b = pa.get(pack), pb.get(pack)
        row = {"pack": pack, "lane": (a or b)["lane"], "in": "both" if a and b else ("A only" if a else "B only")}
        for key in ("docs", "utf8_bytes", "scored_tokens", "bpb"):
            row[f"a_{key}"] = a[key] if a else None
            row[f"b_{key}"] = b[key] if b else None
        if a and b:
            row["docs_diff"] = b["docs"] - a["docs"]
            row["bytes_diff_pct"] = pct(b["utf8_bytes"], a["utf8_bytes"])
            row["tokens_diff_pct"] = pct(b["scored_tokens"], a["scored_tokens"])
            row["bpb_diff"] = b["bpb"] - a["bpb"]
        rows.append(row)

    lanes = []
    for lane in sorted(set(da["result"]["lanes"]) | set(db["result"]["lanes"])) + ["ALL"]:
        a = da["result"]["all"] if lane == "ALL" else da["result"]["lanes"].get(lane)
        b = db["result"]["all"] if lane == "ALL" else db["result"]["lanes"].get(lane)
        lanes.append({
            "lane": lane,
            "a_packs": a and a["packs"], "b_packs": b and b["packs"],
            "a_docs": a and a["docs"], "b_docs": b and b["docs"],
            "a_bytes": a and a["utf8_bytes"], "b_bytes": b and b["utf8_bytes"],
            "a_bpb": a and a["bpb_pooled"], "b_bpb": b and b["bpb_pooled"],
            "bpb_diff": (b["bpb_pooled"] - a["bpb_pooled"]) if a and b else None,
            "a_pack_mean": a and a["bpb_pack_mean"], "b_pack_mean": b and b["bpb_pack_mean"],
        })

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    out = {"a": {"file": str(args.a), "sha256": sha(args.a), "label": args.label_a, "mode": da["mode"],
                 "input": da["header"]["input"], "weights": wa},
           "b": {"file": str(args.b), "sha256": sha(args.b), "label": args.label_b, "mode": db["mode"],
                 "input": db["header"]["input"], "weights": wb},
           "packs": rows, "lanes": lanes}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "compare.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")

    A, B = args.label_a, args.label_b
    md = [f"# compare: {A} vs {B}", "",
          f"- {A}: `{args.a}` ({da['mode']}, input `{da['header']['input']}`), weights `{wa[:16]}`",
          f"- {B}: `{args.b}` ({db['mode']}, input `{db['header']['input']}`), weights `{wb[:16]}`", ""]
    if da["header"]["weights"].get("random_init") or db["header"]["weights"].get("random_init"):
        md += ["**Random weights in at least one run: compare the counts only; bits per byte mean nothing.**", ""]
    md += [f"| pack | lane | docs {A} | docs {B} | Δ docs | bytes {A} | bytes {B} | Δ bytes % | tokens Δ % "
           f"| bpb {A} | bpb {B} | Δ bpb |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['pack']} | {r['lane']} | {fmt(r['a_docs'], ',')} | {fmt(r['b_docs'], ',')} "
                  f"| {fmt(r.get('docs_diff'), '+,')} | {fmt(r['a_utf8_bytes'], ',')} | {fmt(r['b_utf8_bytes'], ',')} "
                  f"| {fmt(r.get('bytes_diff_pct'), '+.2f')} | {fmt(r.get('tokens_diff_pct'), '+.2f')} "
                  f"| {fmt(r['a_bpb'], '.4f')} | {fmt(r['b_bpb'], '.4f')} | {fmt(r.get('bpb_diff'), '+.4f')} |")
    md += ["", f"| lane | packs {A} | packs {B} | docs {A} | docs {B} | bpb pooled {A} | bpb pooled {B} | Δ bpb "
               f"| pack mean {A} | pack mean {B} |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in lanes:
        md.append(f"| {r['lane']} | {fmt(r['a_packs'], ',')} | {fmt(r['b_packs'], ',')} | {fmt(r['a_docs'], ',')} "
                  f"| {fmt(r['b_docs'], ',')} | {fmt(r['a_bpb'], '.4f')} | {fmt(r['b_bpb'], '.4f')} "
                  f"| {fmt(r['bpb_diff'], '+.4f')} | {fmt(r['a_pack_mean'], '.4f')} | {fmt(r['b_pack_mean'], '.4f')} |")
    only = [r["pack"] for r in rows if r["in"] != "both"]
    if only:
        md += ["", f"Packs in only one run: {', '.join(only)}"]
    text = "\n".join(md) + "\n"
    (args.out / "compare.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {args.out / 'compare.json'} and {args.out / 'compare.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
