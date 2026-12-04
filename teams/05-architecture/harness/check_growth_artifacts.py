#!/usr/bin/env python3
"""Produce the complete lab artifact-validation receipt for CPU growth checks."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from week2.artifacts import Artifacts, P1536_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    artifacts = Artifacts(args.tokenizer, args.table, expected_tokenizer_sha=P1536_SHA256)
    report = {
        "tokenizer_path": str(args.tokenizer.resolve()),
        "table_path": str(args.table.resolve()),
        "lab_artifact_validation": "PASS: full vocabulary raw-byte comparison and content hash",
        "identity": artifacts.identity(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("PASS: complete frozen-p1536 tokenizer/raw-table validation")


if __name__ == "__main__":
    main()
