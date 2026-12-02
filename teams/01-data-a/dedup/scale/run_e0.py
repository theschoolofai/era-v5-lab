"""E0: run main's minhash_overlap.py unchanged and sample its main process's memory every 0.5 s.

  python3 -I run_e0.py <tree> <config json, relative to tree> <log dir>

Writes <log dir>/stdout.txt (each line with seconds since start), <log dir>/memory.csv (t, rss_mb, uss_mb,
children_rss_mb: uss_mb is the main process's owned memory (footprint.read: the physical footprint on macOS, RssAnon on
Linux), rss also counts file-backed pages; children_rss_mb is the workers' owned memory, summed) and
<log dir>/e0_summary.json: peaks overall and per stage, the stage boundaries taken from overlap_summary.json's
stage_seconds.
"""
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

tree, cfg_rel, logdir = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
logdir.mkdir(parents=True, exist_ok=True)
cfg = json.loads((tree / cfg_rel).read_text())
script = tree / "teams/01-data-a/dedup/minhash_overlap.py"
t0 = time.time()
proc = subprocess.Popen([sys.executable, "-u", str(script), "--config", cfg_rel], cwd=tree,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
rows, done = [], threading.Event()


sys.path.insert(0, str(Path(__file__).resolve().parent))
import footprint  # resident size and owned memory: macOS proc_pid_rusage, Linux /proc/<pid>/status


def sample():
    # "uss_mb" is the main process's owned memory (footprint.read), without clean file-backed pages.
    # psutil's USS is denied on macOS, so it is not used (1 Dec, first runs).
    p = psutil.Process(proc.pid)
    while not done.is_set():
        try:
            rss, foot = footprint.read(proc.pid)
            kids = 0
            for c in p.children(recursive=True):
                try:
                    kids += footprint.read(c.pid)[1]
                except OSError:
                    pass
            rows.append((round(time.time() - t0, 2), rss / 2**20, foot / 2**20, kids / 2**20))
        except (OSError, psutil.NoSuchProcess):
            pass
        time.sleep(0.5)


th = threading.Thread(target=sample, daemon=True)
th.start()
with open(logdir / "stdout.txt", "w") as out:
    for line in proc.stdout:
        out.write(f"{time.time() - t0:8.1f}  {line}")
        out.flush()
code = proc.wait()
done.set()
th.join()
with open(logdir / "memory.csv", "w") as f:
    f.write("t,rss_mb,uss_mb,children_rss_mb\n")
    f.writelines(f"{t},{r:.1f},{u:.1f},{c:.1f}\n" for t, r, u, c in rows)

summ = json.loads((tree / cfg["out"] / "overlap_summary.json").read_text()) if code == 0 else {}
stages, bounds, acc = summ.get("stage_seconds", {}), {}, 0.0
for name, sec in stages.items():
    bounds[name] = (acc, acc + sec)
    acc += sec
per_stage = {}
for name, (lo, hi) in bounds.items():
    sel = [r for r in rows if lo <= r[0] <= hi + 1.0]
    if sel:
        per_stage[name] = {"peak_rss_mb": round(max(r[1] for r in sel), 1), "peak_uss_mb": round(max(r[2] for r in sel), 1)}
result = {"exit": code, "documents": summ.get("documents_all"), "wall_seconds": round(time.time() - t0, 1),
          "stage_seconds": stages, "per_stage_sampled": per_stage,
          "peak_rss_mb_sampled": round(max((r[1] for r in rows), default=0), 1),
          "peak_uss_mb_sampled": round(max((r[2] for r in rows), default=0), 1),
          "script_peak_rss_mb": summ.get("peak_rss_mb"), "script_peak_rss_mb_after_stage": summ.get("peak_rss_mb_after_stage"),
          "candidate_pairs": summ.get("minhash", {}).get("word", {}).get("candidate_pairs"),
          "candidate_pairs_representatives": summ.get("minhash", {}).get("word", {}).get("candidate_pairs_representatives"),
          "code_candidate_pairs": summ.get("minhash", {}).get("code", {}).get("candidate_pairs"),
          "pairs_verified": summ.get("pairs_verified"), "qualifying_pairs_by_rule": summ.get("qualifying_pairs_by_rule")}
(logdir / "e0_summary.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
sys.exit(code)
