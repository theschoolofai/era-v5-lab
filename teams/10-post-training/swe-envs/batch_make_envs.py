"""Build many SWE environments from a candidate list (the output of rl-data/build_hub_tasks.py for swe_gym, swe_rebench or swe_rebench_v2).

A candidate is only a discovery row. This driver turns each one into the call `make_env.py --repo OWNER/REPO --pr N`, runs the calls in parallel with a time limit each, and
writes one line per candidate to a results file. A run can stop and start again: candidates already in the results file with status ok or refused are not run twice; failed ones are
retried only with --retry-failed. make_env.py does the gold check itself and refuses what it cannot rebuild; this file never loosens a rule.

usage: python3 batch_make_envs.py --candidates swe_gym.jsonl --out-dir ENVS --results results.jsonl [--workers 4] [--limit N] [--timeout 1800] [--retry-failed] [--dry-run]
needs: Docker, network, and `gh` logged in on the machine that runs it (make_env.py reads the PR and the issue from GitHub).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ID = re.compile(r"^(?P<owner>[^/\s]+?)__(?P<repo>[^/\s]+)-(?P<pr>\d+)$")


def parse_candidate(rec: dict) -> tuple[str, int]:
    """(owner/repo, pr number) of a candidate row. The id is OWNER__REPO-N (SWE-bench style); the repo field must agree with it."""
    m = ID.match(rec.get("id") or rec.get("instance_id") or "")
    if not m:
        raise ValueError(f"id {rec.get('id')!r} is not OWNER__REPO-N")
    repo = f"{m['owner']}/{m['repo']}"
    if rec.get("repo") and rec["repo"].lower() != repo.lower():
        raise ValueError(f"repo {rec['repo']!r} does not match the id {rec.get('id')!r}")
    return repo, int(m["pr"])


def command(repo: str, pr: int, out_dir: Path, python: str = sys.executable) -> list[str]:
    return [python, str(HERE / "make_env.py"), "--repo", repo, "--pr", str(pr), "--out-dir", str(out_dir)]


def run_one(rec: dict, out_dir: Path, timeout: int, runner=subprocess.run) -> dict:
    try:
        repo, pr = parse_candidate(rec)
    except ValueError as exc:
        return {"id": rec.get("id"), "status": "refused", "why": str(exc)}
    try:
        p = runner(command(repo, pr, out_dir), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"id": rec["id"], "repo": repo, "pr": pr, "status": "failed", "why": f"timeout after {timeout}s"}
    tail = ((p.stdout or "") + (p.stderr or "")).strip().splitlines()[-1:] or [""]
    if p.returncode == 0:
        return {"id": rec["id"], "repo": repo, "pr": pr, "status": "ok", "why": ""}
    # make_env.py exits non-zero when it refuses a PR (a rule) and when something broke; the last line says which
    status = "refused" if re.search(r"refus|not allowed|marker|licen[cs]e|benchmark", tail[0], re.I) else "failed"
    return {"id": rec["id"], "repo": repo, "pr": pr, "status": status, "why": tail[0][:300]}


def load_results(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    recs = [json.loads(l) for l in a.candidates.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = load_results(a.results)
    skip = {"ok", "refused"} | (set() if a.retry_failed else {"failed"})
    todo = [r for r in recs if done.get(r.get("id"), {}).get("status") not in skip]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(recs)} candidates, {len(recs) - len(todo)} already done or beyond --limit, {len(todo)} to run")
    if a.dry_run:
        for r in todo[:5]:
            print(" ".join(command(*parse_candidate(r), a.out_dir)))
        return 0
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.results.parent.mkdir(parents=True, exist_ok=True)
    with a.results.open("a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(lambda r: run_one(r, a.out_dir, a.timeout), todo):
            f.write(json.dumps(res, sort_keys=True) + "\n"); f.flush()
            print(res["status"], res["id"], res.get("why", "")[:100])
    final = load_results(a.results)
    counts = {s: sum(1 for r in final.values() if r["status"] == s) for s in ("ok", "refused", "failed")}
    print(json.dumps(counts))
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
