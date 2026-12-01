"""CPU-only audit of pinned V4 GSA; no model import, training or CUDA launches.

python -B jobs/gsa_audit.py --v4-root /path/to/LLM --out /tmp/gsa_audit.json
Reuses models.v4_kas provenance checks. Does not download or modify V4.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.v4_kas import default_root
from perfkit.gsa_audit import DEFAULT_CONFIG, inspect


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--v4-root", type=Path, default=default_root())
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, help="Optional JSON evidence; otherwise print JSON only")
    args = parser.parse_args(argv)
    report = inspect(args.v4_root, args.config)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
