"""Training text for the free-GPU screen, from public data: Team 3's public stand-in for sample v0, as JSONL.

The screen needs one training text that both arms read. The TSAI-staged bundle is not available outside the lab, so
this builds Team 3's public stand-in (teams/03-tokenizer/harness/build_public_sample.py: FineWeb-2 for 11 Indic
languages and Sanskrit, FineWeb-Edu for English; no code, math or science) and writes its train/ part as the JSONL
that Team 5's trainer reads ({"id", "text"} per line). Its heldout/ part is not used: the screen scores heldout_v1.

Any training document whose text equals a heldout_v1 document (as stored, or after NFC) is dropped, so the trainer's
overlap check passes; the count is reported.

    python teams/04-ke2/src/units/public_text.py --work <dir> --out train_public.jsonl --total-mb 200 \
        --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl

Needs internet access to huggingface.co, and pyarrow and huggingface_hub (both preinstalled on Kaggle).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

TEAMS = Path(__file__).resolve().parents[3]
BUILDER = TEAMS / "03-tokenizer" / "harness" / "build_public_sample.py"


def heldout_texts(path):
    texts = set()
    with open(path, encoding="utf8") as f:
        for line in f:
            if line.strip():
                text = json.loads(line)["text"]
                texts.add(text)
                texts.add(unicodedata.normalize("NFC", text))
    return texts


def convert(work, out, heldout):
    import pyarrow.parquet as pq

    held = heldout_texts(heldout)
    packs = sorted(p.parent.name for p in (work / "train").glob("*/part-00000.parquet"))
    if not packs:
        raise SystemExit(f"no train/*/part-00000.parquet under {work}")
    stats, dropped = {}, 0
    with open(out, "w", encoding="utf8", newline="\n") as f:
        for pack in packs:
            table = pq.read_table(work / "train" / pack / "part-00000.parquet", columns=["doc_id", "text"])
            docs = nbytes = 0
            for doc_id, text in zip(table["doc_id"].to_pylist(), table["text"].to_pylist(), strict=True):
                if text in held or unicodedata.normalize("NFC", text) in held:
                    dropped += 1
                    continue
                f.write(json.dumps({"id": f"{pack}-{doc_id[:16]}", "text": text}, ensure_ascii=False) + "\n")
                docs += 1
                nbytes += len(text.encode("utf8"))
            stats[pack] = {"docs": docs, "bytes": nbytes}
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    return {
        "file": out.name,
        "sha256": h,
        "bytes_on_disk": out.stat().st_size,
        "docs": sum(s["docs"] for s in stats.values()),
        "text_bytes": sum(s["bytes"] for s in stats.values()),
        "dropped_heldout_v1_matches": dropped,
        "packs": stats,
        "builder": "teams/03-tokenizer/harness/build_public_sample.py",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True, help="folder for the builder's parquet output")
    p.add_argument("--out", type=Path, required=True, help="training JSONL to write")
    p.add_argument("--heldout-data", type=Path, required=True, help="heldout_v1.jsonl (documents to keep out)")
    p.add_argument("--total-mb", type=int, default=200, help="training text size passed to the builder")
    p.add_argument("--skip-build", action="store_true", help="convert an existing --work folder only")
    a = p.parse_args(argv)
    if not a.skip_build:
        subprocess.run([sys.executable, BUILDER, "--out", a.work, "--total-mb", str(a.total_mb)], check=True)
    record = convert(a.work, a.out, a.heldout_data)
    record["total_mb_requested"] = a.total_mb
    source = a.work / "SOURCE.json"
    if source.exists():
        record["source"] = json.loads(source.read_text(encoding="utf8"))
    a.out.with_suffix(".source.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in record.items() if k not in ("packs", "source")}, indent=2))


if __name__ == "__main__":
    main()
