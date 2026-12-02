#!/usr/bin/env python3
"""How much the documents that are not NFC would change the bits-per-byte denominator (Team 9, Lab 5 task 2).

metric_v1 divides by the UTF-8 bytes of the text as stored. val_bpb.py counts the documents whose stored text is not
NFC; this script measures what that means: per pack and lane, the stored bytes, the bytes after NFC, the difference
(and so the relative change a pooled bpb would see if the denominator used NFC bytes instead), and which characters
NFC changes. It reads only the held-out parquet parts; no model, no GPU.

Usage (Git Bash, from the repo root):
    python teams/09-evaluation/val_bpb/nfc_effect.py --packs ../../week5/heldout_v0 \
        --out teams/09-evaluation/val_bpb/results/2026-11-30_nfc_effect

Writes <out>/nfc_effect.json and <out>/nfc_effect.md.
"""
import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from val_bpb import PACK_TABLE, find_parts, find_repo, read_docs  # noqa: E402


def lane_table(path: Path) -> dict:
    table = json.loads(path.read_text(encoding="utf-8"))
    rows = table if isinstance(table, list) else table.get("packs", table)
    if isinstance(rows, dict):
        rows = [dict(pack_id=k, **v) for k, v in rows.items()]
    return {r["pack_id"]: r["lane"] for r in rows}


def changed_chars(text: str) -> Counter:
    """What NFC rewrites: characters NFC changes on their own (decomposed or replaced), and combining marks that
    NFC joins with, or reorders around, the character before them."""
    out = Counter()
    for i, c in enumerate(text):
        if unicodedata.normalize("NFC", c) != c:
            out[name(c)] += 1
        elif i and unicodedata.combining(c) and unicodedata.normalize("NFC", text[i - 1:i + 1]) != text[i - 1:i + 1]:
            out[name(c) + " (joined with the character before)"] += 1
    return out


def summarise(rows: list[dict]) -> dict:
    out = {k: sum(r[k] for r in rows) for k in ("docs", "non_nfc_docs", "stored_bytes", "nfc_bytes")}
    out["byte_change"] = out["nfc_bytes"] - out["stored_bytes"]
    out["relative_change"] = out["byte_change"] / out["stored_bytes"] if out["stored_bytes"] else 0.0
    return out


def name(c: str) -> str:
    return f"U+{ord(c):04X} {unicodedata.name(c, '?')}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packs", type=Path, required=True, help="folder with the held-out parquet parts")
    ap.add_argument("--repo", type=Path, help="lab checkout (for the pack table); default: found from this file")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    repo = find_repo(a.repo)
    lane_of = lane_table(repo / PACK_TABLE)
    parts = find_parts(a.packs)
    if not parts:
        sys.exit(f"no held-out parquet parts under {a.packs}")
    packs, chars_all = [], Counter()
    for pack in sorted(parts):
        row = {"pack": pack, "lane": lane_of.get(pack, "?"), "docs": 0, "non_nfc_docs": 0, "stored_bytes": 0,
               "nfc_bytes": 0}
        chars = Counter()
        for d in read_docs(parts[pack], None):
            text = d["text"]
            stored = len(text.encode("utf-8"))
            row["docs"] += 1
            row["stored_bytes"] += stored
            if unicodedata.is_normalized("NFC", text):
                row["nfc_bytes"] += stored
            else:
                row["non_nfc_docs"] += 1
                row["nfc_bytes"] += len(unicodedata.normalize("NFC", text).encode("utf-8"))
                chars.update(changed_chars(text))
        row.update(summarise([row]))
        row["top_chars"] = [{"char": c, "count": n} for c, n in chars.most_common(5)]
        chars_all.update(chars)
        packs.append(row)
        if row["non_nfc_docs"]:
            print(f"{pack:24s} {row['non_nfc_docs']:5d} of {row['docs']:5d} docs not NFC; bytes "
                  f"{row['stored_bytes']:,} -> {row['nfc_bytes']:,} ({row['byte_change']:+,})", flush=True)

    lanes = {lane: summarise([r for r in packs if r["lane"] == lane]) for lane in sorted({r["lane"] for r in packs})}
    total = summarise(packs)
    doc = {"input": str(a.packs), "packs": packs, "lanes": lanes, "all": total,
           "top_chars": [{"char": c, "count": n} for c, n in chars_all.most_common(10)]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "nfc_effect.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = ["# Documents not in NFC, and what NFC would do to the bpb denominator", "",
             "Stored bytes are metric_v1's denominator. NFC bytes are the same documents after "
             "unicodedata.normalize('NFC'). A pooled bpb with NFC bytes as the denominator would be "
             "stored/NFC times the reported one, so the relative change below is the size of the effect.", "",
             "| pack | lane | docs | not NFC | stored bytes | NFC bytes | change | relative | top characters NFC changes |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in packs:
        if r["non_nfc_docs"]:
            top = "; ".join(f"{t['char']} ×{t['count']:,}" for t in r["top_chars"][:3])
            lines.append(f"| {r['pack']} | {r['lane']} | {r['docs']:,} | {r['non_nfc_docs']:,} | {r['stored_bytes']:,} "
                         f"| {r['nfc_bytes']:,} | {r['byte_change']:+,} | {r['relative_change']:+.4%} | {top} |")
    lines += ["", "| lane | docs | not NFC | stored bytes | NFC bytes | change | relative |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for lane, r in dict(lanes, ALL=total).items():
        lines.append(f"| {lane} | {r['docs']:,} | {r['non_nfc_docs']:,} | {r['stored_bytes']:,} | {r['nfc_bytes']:,} "
                     f"| {r['byte_change']:+,} | {r['relative_change']:+.4%} |")
    lines += ["", "Characters NFC changes, all packs: "
              + "; ".join(f"{t['char']} ×{t['count']:,}" for t in doc["top_chars"]), ""]
    md = "\n".join(lines)
    (a.out / "nfc_effect.md").write_text(md, encoding="utf-8")
    print()
    print(md)
    print(f"wrote {a.out / 'nfc_effect.json'} and {a.out / 'nfc_effect.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
