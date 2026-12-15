"""Time part_invariants.check_store before and after the run-pin change (Team 1 tasks 5 and 6, 14 Dec 2026).

Builds a store of N made-up parts with test_store_invariants.py's add_part (real shard writer, real done_record), then
times check_store with main's part_invariants.py (read from git) and with this checkout's, R rounds each, files hashed.

  python -m pytest -q -s teams/01-data-a/jobs/logs/2026-12-14-part-invariants-run-pins/bench_check_store.py
"""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "teams" / "01-data-a" / "shards" / "tests"))
from test_streaming_provenance import TABLE, cfg, dictionary, run  # noqa: E402,F401  (pytest fixtures)
from test_store_invariants import add_part  # noqa: E402

N, R = int(os.environ.get("BENCH_PARTS", 24)), int(os.environ.get("BENCH_ROUNDS", 5))


def load(name, source):
    path = Path(os.environ.get("TMP", "/tmp")) / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench(tmp_path, cfg, dictionary):  # noqa: F811  (pytest fixtures)
    table = tmp_path / "pack_table.json"  # N English packs, each like the test table's pk-b
    table.write_text(json.dumps({"packs": {f"pk-{i:03d}": TABLE["packs"]["pk-b"] for i in range(N)}}), encoding="utf-8")
    store = tmp_path / "store"
    for i in range(N):
        add_part(store, tmp_path / "work", cfg, table, dictionary, f"pk-{i:03d}", "a")
    rel = "teams/01-data-a/pipeline/part_invariants.py"
    old = load("part_invariants_main", subprocess.run(["git", "-C", str(ROOT), "show", f"origin/main:{rel}"],
                                                      capture_output=True, text=True, check=True).stdout)
    new = load("part_invariants_new", (ROOT / rel).read_text(encoding="utf-8"))
    for label, mod in (("main", old), ("this PR", new), ("main", old), ("this PR", new)):
        times = []
        for _ in range(R):
            t = time.perf_counter()
            r = mod.check_store(store, store / "queue.jsonl")
            times.append(time.perf_counter() - t)
            assert r["ok"], r["problems"]
        print(f"{label:8s} {N} parts, {R} rounds: best {min(times):.3f} s, mean {sum(times) / R:.3f} s")
