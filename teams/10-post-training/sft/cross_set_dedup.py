"""Cross-dataset prompt dedup for the SFT sets.

Reads converted chat-format JSONL files (one per SFT set) and removes
duplicate prompts across sets, keeping the first occurrence in a
deterministic set order. Writes a JSON report with counts per source pair.

Usage:
    python cross_set_dedup.py --in-dir out/ --out out/dedup_report.json [--kept out/kept.jsonl]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

_WS = re.compile(r"\s+")


def normalize_prompt(text: str) -> str:
    """Normalise a prompt for comparison: NFKC, lower, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = _WS.sub(" ", text).strip()
    return text


def prompt_key(record: dict) -> str:
    """Return the dedup key for a converted record.

    Expects the chat-format v0 shape: {"messages": [{"role": "user", ...}, ...]}.
    The key is the first user turn's content, normalised and sha256-hashed.
    """
    msgs = record.get("messages") or []
    for m in msgs:
        if m.get("role") == "user":
            content = m.get("content") or ""
            return hashlib.sha256(normalize_prompt(content).encode("utf-8")).hexdigest()
    return hashlib.sha256(normalize_prompt(json.dumps(record, sort_keys=True)).encode("utf-8")).hexdigest()


def set_name(path: Path) -> str:
    return path.stem


def dedup_files(files: list[Path]) -> tuple[dict, list[dict]]:
    seen: dict[str, str] = {}
    kept: list[dict] = []
    total = 0
    per_set_in = Counter()
    per_set_kept = Counter()
    pair_removed = Counter()

    for path in sorted(files):
        src = set_name(path)
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                total += 1
                per_set_in[src] += 1
                key = prompt_key(rec)
                if key in seen:
                    pair_removed[(seen[key], src)] += 1
                    continue
                seen[key] = src
                per_set_kept[src] += 1
                kept.append(rec)

    report = {
        "total_rows_in": total,
        "duplicates_removed": total - len(kept),
        "kept": len(kept),
        "per_set_in": dict(per_set_in),
        "per_set_kept": dict(per_set_kept),
        "duplicates_by_pair": {f"{a}->{b}": n for (a, b), n in sorted(pair_removed.items())},
    }
    return report, kept


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kept")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    files = sorted(in_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"no .jsonl files in {in_dir}")

    report, kept = dedup_files(files)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.kept:
        Path(args.kept).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.kept).open("w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
