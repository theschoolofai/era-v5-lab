#!/usr/bin/env python3
"""Does a job request for the next stage pass its run's gates? (TSAI's review of #893, 30 Nov.)

A request for the next stage names the run it follows, on a line of its text block:

    Follows:         teams/05-architecture/results/<run folder>

This check reads `<run folder>/gates.json` (written by run_report.py, see gate_record.py) and refuses the request when:
  - the run has no gates.json (the report was not run),
  - gates.json no longer matches the run (its metrics.jsonl changed after the gates ran), or
  - any gate is FAIL or PENDING (the sheet: "PENDING is a no-go"),
unless the request has an override line that names both approvers:

    Gate override:   lead <name or handle>; TSAI <where TSAI approved it>

    python3 teams/05-architecture/lab5/go_no_go/check_request.py <job request .md> [--root <repository root>]

Exit code: 0 the request may go ahead (all gates pass, or an override names both), 1 refused, 2 the request names no
run (it does not claim to follow one; nothing to check). Prints one line saying why.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

GATES_FILE = "gates.json"
FOLLOWS = re.compile(r"^\s*Follows:\s*(\S.*?)\s*$", re.M)
OVERRIDE = re.compile(r"^\s*Gate override:\s*(.*?)\s*$", re.M)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def override_ok(text):
    """An override counts only when it names the lead and TSAI, each with something after the word."""
    m = OVERRIDE.search(text)
    if not m:
        return False
    parts = {p.strip().split(None, 1)[0].lower(): p.strip() for p in m.group(1).split(";") if p.strip()}
    return all(k in parts and len(parts[k].split(None, 1)) == 2 for k in ("lead", "tsai"))


def check(request_text, root):
    """(code, message) for a request's text, its run resolved under `root`."""
    m = FOLLOWS.search(request_text)
    if not m:
        return 2, "the request names no run (no 'Follows:' line): nothing to check"
    run = Path(root) / m.group(1)
    record_path = run / GATES_FILE
    if not record_path.exists():
        return 1, f"refused: {run} has no {GATES_FILE}; run run_report.py on it first"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    metrics = run / "metrics.jsonl"
    if not metrics.exists() or sha256(metrics) != record.get("metrics_sha256"):
        return 1, f"refused: {GATES_FILE} does not match {metrics} (changed after the gates ran); run run_report.py again"
    blocking = [g for g in record.get("gates", []) if g.get("status") != "PASS"]
    if not blocking:
        return 0, f"ok: every gate passes for {run.name}"
    names = "; ".join(f"{g['gate']}: {g['status']}" for g in blocking)
    if override_ok(request_text):
        return 0, f"ok by override (lead and TSAI named): {names}"
    return 1, f"refused: {names}. A FAIL or PENDING gate blocks the next stage unless the request has a " \
              "'Gate override: lead <who>; TSAI <where>' line"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("request", type=Path)
    ap.add_argument("--root", type=Path, default=Path("."), help="repository root the Follows: path is relative to")
    a = ap.parse_args(argv)
    code, message = check(a.request.read_text(encoding="utf-8"), a.root)
    print(message)
    return code


if __name__ == "__main__":
    sys.exit(main())
