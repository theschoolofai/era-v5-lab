#!/usr/bin/env python3
"""Create a native step-zero growth checkpoint from pinned parent/template files."""
import argparse
import json
from pathlib import Path
from week2.artifacts import Artifacts, P1536_SHA256
from week2.growth_native import convert_native_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "template", "out", "tokenizer", "byte-table"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    artifacts = Artifacts(args.tokenizer, args.byte_table, expected_tokenizer_sha=P1536_SHA256)
    print(json.dumps(convert_native_stage(args.parent, args.template, args.out, artifacts), indent=2))


if __name__ == "__main__":
    main()
