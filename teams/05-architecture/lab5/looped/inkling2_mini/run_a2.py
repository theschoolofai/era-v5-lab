#!/usr/bin/env python3
"""A2: pp512 / tg128 tokens per second at batch 1 (3 reps after a warm-up), buffer sizes and peak RSS per pass count."""
import argparse, datetime, json, os, re, subprocess, time
ap = argparse.ArgumentParser()
ap.add_argument("--bench", required=True, help="the compiled tools/bench.cpp")
ap.add_argument("--model", required=True, help="GGUF file")
ap.add_argument("--text", required=True, help="text file whose first 512 tokens form the prompt (first 512 tokens of 6 held-out C4 documents, see README)")
ap.add_argument("--arch", required=True)
ap.add_argument("--passes", default="3,1,2,4,5,6")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--out", required=True, help="result JSON")
ap.add_argument("--logdir", required=True)
a = ap.parse_args()
os.makedirs(a.logdir, exist_ok=True)
res = {}
for tag in a.passes.split(","):
    n = int(tag); ov = ["--override-kv", f"{a.arch}.loop.count=int:{n}"] + (["--override-kv", f"{a.arch}.loop.varying=bool:true"] if n == 1 else [])
    cmd = ["/usr/bin/time", "-l", a.bench, "-m", a.model, "--text", a.text, "-r", str(a.reps)] + ov
    t = time.time(); p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600); wall = time.time() - t
    open(f"{a.logdir}/a2_passes{tag}.log", "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    reps = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{") and '"rep"' in l]
    load = [json.loads(l) for l in p.stdout.splitlines() if l.startswith('{"load_s"')]
    bufs = [l.strip() for l in p.stderr.splitlines() if re.search(r"buffer size|KV buffer|compute buffer|model buffer|kv_size|MiB", l) and "llama" in l.lower() or "buffer size" in l]
    rss = re.search(r"(\d+)\s+maximum resident set size", p.stderr); foot = re.search(r"(\d+)\s+peak memory footprint", p.stderr)
    res[tag] = dict(cmd=cmd, rc=p.returncode, wall_s=round(wall, 1), reps=reps, load_s=load[0]["load_s"] if load else None,
                    pp_tps_mean=sum(r["pp_tps"] for r in reps) / len(reps) if reps else None, tg_tps_mean=sum(r["tg_tps"] for r in reps) / len(reps) if reps else None,
                    buffer_lines=bufs, max_rss_bytes=int(rss.group(1)) if rss else None, peak_footprint_bytes=int(foot.group(1)) if foot else None)
    print(tag, res[tag]["rc"], res[tag]["pp_tps_mean"], res[tag]["tg_tps_mean"], res[tag]["max_rss_bytes"], flush=True)
    json.dump(dict(arch=a.arch, model=a.model, runs=res, written=datetime.datetime.now().astimezone().isoformat()), open(a.out, "w"), indent=1)
