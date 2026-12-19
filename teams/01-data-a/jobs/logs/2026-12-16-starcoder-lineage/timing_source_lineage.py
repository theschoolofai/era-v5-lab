"""Time shard_writer.source_lineage, the per-document call this change touches, on metas shaped like three converter rows:
starcoderdata (the new keys), stack-v3-train (an element plus repository fields), swallow-code-v2 (scalar rows) and commitpackft
(repos: a fifth of the commits in two repositories, a fifth naming one repository three times). Best of 3.

    python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-starcoder-lineage/timing_source_lineage.py [--docs 1000000]

Run from the repository root; it reads the shard_writer.py of the checkout it runs in.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "teams/01-data-a/shards"))
import shard_writer as sw  # noqa: E402

SHAPES = {
    "starcoderdata": lambda i: {"max_stars_repo_path": f"pkg/m{i}.go", "max_stars_repo_name": f"org{i % 50}/repo", "max_stars_count": 3,
                                "id": f"sc{i}", "_id": f"sc{i}", "_row": i, "_part": "go/train-00000-of-00024.parquet"},
    "stack-v3-train": lambda i: {"repo_path": "acme/tool", "repo_id": 4242, "commit_id": "c" * 40, "num_files": 2, "_id": f"id{i}", "_row": i,
                                 "_part": "data/s.parquet", "_element_index": 0,
                                 "_element": {"content_id": f"id{i}", "file_path": f"src/f{i}.py", "language": "Python",
                                              "license_type": "permissive", "detected_licenses": ["mit"]}},
    "swallow-code-v2": lambda i: {"blob_id": f"b{i}", "path": f"lib/m{i}.py", "detected_licenses": ["bsd-3-clause"], "license_type": "permissive",
                                  "repo_name": "org/lib", "language": "Python", "_id": f"cid{i}", "_row": i, "_part": "data/t.jsonl"},
    "commitpackft": lambda i: {"commit": f"{i:040x}", "old_file": f"lib/x{i}.py", "new_file": f"lib/y{i}.py", "subject": "Bump x",
                               "message": "Bump x\n", "lang": "Python", "license": "mit",
                               "repos": "acme/tool,fork/tool" if i % 5 == 0 else "acme/tool,acme/tool,acme/tool" if i % 5 == 1 else "acme/tool", "_id": f"{i:040x}", "_row": i,
                               "_part": "data/python/data.jsonl"},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=int, default=1_000_000)
    n = ap.parse_args().docs
    for name, make in SHAPES.items():
        metas = [json.dumps(make(i)) for i in range(n)]
        best = None
        for _ in range(3):
            t0 = time.perf_counter()
            out = [sw.source_lineage(m, "hub | path", "part", i) for i, m in enumerate(metas)]
            s = time.perf_counter() - t0
            best = s if best is None else min(best, s)
        with_attrs = sum(o["source_attrs"] is not None for o in out)
        with_parent = sum(o["source_attrs"] is not None and "source_parent" in json.loads(o["source_attrs"]) for o in out)
        print(f"{name}: {n} docs, best of 3 {best:.2f} s ({best / n * 1e6:.2f} us a doc); with source_attrs: {with_attrs}; "
              f"with source_parent: {with_parent}")


if __name__ == "__main__":
    main()
