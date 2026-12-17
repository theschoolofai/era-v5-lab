"""Stage times of check_dictionary_shard.run_checks on one shard, in one process: check_shard.py's checks, then the
dictionary rows (manifest, header, one chunked pass over the ids), and run_checks itself (both, and the merge of the rows),
each timed on its own. One untimed call first, so every timed call reads the shard from the same warm file cache. Prints
each repeat and the median of each column.

    python3 -I stage_times.py <repo> <shard folder> <shard_id> [repeats, default 5]
"""
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

repo, folder, sid = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 5
spec = importlib.util.spec_from_file_location("check_dictionary_shard", repo / "teams/01-data-a/audit/check_dictionary_shard.py")
cds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cds)
low = cds.cs.special_ids_from(repo / "teams/03-tokenizer/release/tokenizer.json")
m = json.loads((folder / f"{sid}.json").read_text())
kw = dict(special_ids=low, expect_dataset_version="test")


def timed(f, *a, **k):
    t = time.perf_counter()
    f(*a, **k)
    return time.perf_counter() - t


cds.run_checks(folder, sid, **kw)  # untimed
print(f"{sid}: {m['token_count']:,} tokens, {m['doc_count']:,} docs; {reps} repeats after one untimed call")
head = ("check_shard.py checks", "dictionary rows", "the two added", "run_checks")
print("run  " + "  ".join(f"{h:>21}" for h in head) + "   (seconds)")
cols = []
for r in range(1, reps + 1):
    a = timed(cds.cs.run_checks, folder, sid, **kw)
    b = timed(cds.dictionary_rows, folder, m, None, low, False)
    c = timed(cds.run_checks, folder, sid, **kw)
    cols.append((a, b, a + b, c))
    print(f"{r:>3}  " + "  ".join(f"{v:>21.2f}" for v in cols[-1]))
print("med  " + "  ".join(f"{statistics.median(col):>21.2f}" for col in zip(*cols)))
