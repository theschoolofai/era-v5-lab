"""Save the GitHub answers make_env.py needs, for a run node with no GitHub login.
usage (on a machine where `gh` is logged in):  python3 fetch_gh_cache.py --candidates swe_gym.jsonl --cache-dir GH_CACHE [--limit N]
then copy GH_CACHE to the run node and run batch_make_envs.py there with  G10_GH_CACHE=GH_CACHE G10_GH_OFFLINE=1.
Per candidate it asks for the pull request, its linked issues, its commits and the repository (licence): exactly the four calls make_env.py makes. A candidate that fails is
reported and skipped; the others are still saved. No token is read or copied: only the public GitHub answers are written."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch_make_envs as batch  # noqa: E402
import make_env  # noqa: E402


def fetch_one(repo: str, pr: int) -> None:
    owner, name = repo.split("/", 1)
    make_env.gh_json(f"repos/{repo}/pulls/{pr}")
    make_env.gh_graphql_issues(owner, name, pr)
    make_env.gh_json(f"repos/{repo}/pulls/{pr}/commits")
    make_env.gh_json(f"repos/{repo}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="parallel candidates (already saved answers are not fetched again, so a run can stop and start)")
    a = ap.parse_args(argv)
    os.environ["G10_GH_CACHE"] = str(a.cache_dir)
    os.environ.pop("G10_GH_OFFLINE", None)
    rows = [(i, l) for i, l in enumerate(a.candidates.read_text(encoding="utf-8").splitlines()) if l.strip()]
    if a.limit:
        rows = rows[:a.limit]

    def one(item):
        i, line = item
        try:
            repo, pr = batch.parse_candidate(json.loads(line))
            fetch_one(repo, pr)
            return True
        except Exception as e:  # one bad candidate must not stop the rest
            print(f"skipped line {i + 1}: {str(e)[:160]}", file=sys.stderr)
            return False

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        results = list(ex.map(one, rows))
    ok, bad = sum(results), len(results) - sum(results)
    print(json.dumps({"saved": ok, "skipped": bad, "cache_dir": str(a.cache_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
