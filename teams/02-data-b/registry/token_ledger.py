#!/usr/bin/env python3
"""Measured token ledger (PK-008): what the shards really hold, against the 10T ledger.

    python3 token_ledger.py --store <folder> --ledger TEN_T_LEDGER.md [--registry source_registry_v1.csv]
                            [--consumed-csv pack,tokens] [--json-out ledger.json]

Reads every shard manifest (*.json with token_count and pack_id; see teams/01-data-a/shards/shard_writer.py) under --store.
Counts native tokens emitted per pack, per language and in total. A shard's token_count has no padding, so the ledger has none.
The stage of a pack is the registry's recommended_stage when it names one stage; otherwise 'stage unknown'. Stage ceilings
come from the ledger's table (D1 8.30 T and so on). Unique documents are the sum of doc_count.
With --consumed-csv (pack,tokens): repeat exposure of a source = tokens consumed / unique tokens emitted.
Only train and val splits that appear in the manifests are counted; a manifest is counted once per shard_id.
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stage_ceilings(ledger_md):
    """{'D1': 8.3e12, ...} from the ledger's table rows `| D1 | 8.30 |`; the total row is under 'Total'."""
    out = {}
    for line in Path(ledger_md).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*([^|]+?)\s*\|\s*([0-9.]+)\s*\|", line)
        if m:
            name = m.group(1)
            key = name if name == "Total" else name.split()[0]
            out[key] = round(float(m.group(2)) * 1e12)
    return out


def pack_stages(registry_csv):
    """{pack: 'D1' or None}; None when the registry names no stage or several."""
    out = {}
    if not registry_csv:
        return out
    with open(registry_csv, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            st = [s for s in (r.get("recommended_stage") or "").split("/") if s]
            for p in (x.strip() for x in (r.get("packs") or "").split(";")):
                if p:
                    out[p] = st[0] if len(st) == 1 else None
    return out


def read_manifests(store):
    seen, out = set(), []
    for p in sorted(Path(store).rglob("*.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(m, dict) or "token_count" not in m or "pack_id" not in m:
            continue
        sid = m.get("shard_id") or str(p)
        if sid in seen:
            continue
        seen.add(sid)
        out.append(m)
    return out


def build(store, ledger_md, registry_csv=None, consumed=None):
    ceil = stage_ceilings(ledger_md)
    total_cap = ceil.get("Total", 10e12)
    stages = pack_stages(registry_csv)
    packs = defaultdict(lambda: {"tokens": 0, "docs": 0, "shards": 0, "language": set()})
    langs = defaultdict(int)
    for m in read_manifests(store):
        t, d = int(m["token_count"]), int(m.get("doc_count") or 0)
        v = packs[m["pack_id"]]
        v["tokens"] += t
        v["docs"] += d
        v["shards"] += 1
        v["language"].add(m.get("language") or "unknown")
        langs[m.get("language") or "unknown"] += t
    by_stage = defaultdict(int)
    rows = []
    for p in sorted(packs):
        v, st = packs[p], stages.get(p)
        by_stage[st or "stage unknown"] += v["tokens"]
        row = {"pack": p, "language": ",".join(sorted(v["language"])), "tokens": v["tokens"], "documents": v["docs"],
               "shards": v["shards"], "stage": st or "stage unknown",
               "stage_ceiling": ceil.get(st) if st else None}
        if consumed is not None and p in consumed:
            row["consumed_tokens"] = consumed[p]
            row["repeat_exposure"] = consumed[p] / v["tokens"] if v["tokens"] else None
        rows.append(row)
    total = sum(v["tokens"] for v in packs.values())
    return {"packs": rows, "languages": dict(sorted(langs.items())), "total_tokens": total,
            "total_documents": sum(v["docs"] for v in packs.values()),
            "stages": {s: {"tokens": t, "ceiling": ceil.get(s), "fraction_of_ceiling": (t / ceil[s]) if ceil.get(s) else None}
                       for s, t in sorted(by_stage.items())},
            "ceiling_total": total_cap, "fraction_of_10T": total / total_cap if total_cap else None,
            "padding_tokens_counted": 0}


def read_consumed(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if rows and rows[0] and rows[0][0].strip().lower() == "pack":
        rows = rows[1:]
    return {r[0].strip(): int(r[1]) for r in rows if len(r) >= 2 and r[0].strip()}


def render(led):
    f = lambda x: "-" if x is None else f"{x:,.0f}"
    pct = lambda x: "-" if x is None else f"{100 * x:.4f}%"
    out = ["| pack | language | tokens | documents | stage | stage ceiling | repeat exposure |", "|---|---|---:|---:|---|---:|---:|"]
    for r in led["packs"]:
        rep = r.get("repeat_exposure")
        out.append(f"| {r['pack']} | {r['language']} | {r['tokens']:,} | {r['documents']:,} | {r['stage']} | {f(r['stage_ceiling'])} | "
                   f"{'-' if rep is None else f'{rep:.2f}'} |")
    out += ["", "| language | tokens |", "|---|---:|", *(f"| {k} | {v:,} |" for k, v in led["languages"].items()), "",
            "| stage | tokens | ceiling | fraction of ceiling |", "|---|---:|---:|---:|",
            *(f"| {s} | {v['tokens']:,} | {f(v['ceiling'])} | {pct(v['fraction_of_ceiling'])} |" for s, v in led["stages"].items()), "",
            f"Total native tokens: {led['total_tokens']:,}. Unique documents: {led['total_documents']:,}. "
            f"Fraction of the 10T used: {pct(led['fraction_of_10T'])}. Padding tokens counted: 0."]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, help="a folder with shard manifests (*.json), searched recursively")
    ap.add_argument("--ledger", default=str(HERE / "TEN_T_LEDGER.md"))
    ap.add_argument("--registry", default=str(HERE / "source_registry_v1.csv"), help="gives each pack's stage")
    ap.add_argument("--consumed-csv", help="pack,tokens consumed: gives the repeat exposure per source")
    ap.add_argument("--json-out", help="the ledger as JSON (default: <store>/token_ledger.json)")
    a = ap.parse_args(argv)
    if not Path(a.store).is_dir():
        print(f"token_ledger: {a.store} is not a folder", file=sys.stderr)
        return 2
    led = build(a.store, a.ledger, a.registry if Path(a.registry).exists() else None,
                read_consumed(a.consumed_csv) if a.consumed_csv else None)
    print(render(led))
    out = Path(a.json_out) if a.json_out else Path(a.store) / "token_ledger.json"
    out.write_text(json.dumps(led, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
