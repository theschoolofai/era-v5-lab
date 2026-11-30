#!/usr/bin/env python3
"""Follow-up runs V1/N1: per-document NLL per loop pass count with the nll tool at 17 significant digits (--precision 17).
Same data, ctx and tool settings as run_a1.py; only the model, output prefix and the binary differ.
tag 'base' = no override. count override is <arch>.loop.count; loop.varying=true is added for N=1 only when --force-varying."""
import argparse, datetime, json, os, subprocess, time
ap = argparse.ArgumentParser()
ap.add_argument("--nll", required=True, help="the compiled tools/nll.cpp (called with --precision 17)")
ap.add_argument("--model", required=True); ap.add_argument("--prefix", required=True, help="e.g. v1 or n1")
ap.add_argument("--arch", default="inkling2_loop"); ap.add_argument("--passes", required=True)
ap.add_argument("--data", required=True); ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--outdir", required=True); ap.add_argument("--logdir", required=True)
ap.add_argument("--force-varying", action="store_true", help="add loop.varying=bool:true for 1 pass (released model)")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True); os.makedirs(a.logdir, exist_ok=True)
for tag in a.passes.split(","):
    out = f"{a.outdir}/{a.prefix}_perdoc_passes{tag}.jsonl"
    if os.path.exists(out) and '"summary"' in open(out).read()[-600:]: print("skip existing", out, flush=True); continue
    ov = []
    if tag != "base":
        ov += ["--override-kv", f"{a.arch}.loop.count=int:{int(tag)}"]
        if int(tag) == 1 and a.force_varying: ov += ["--override-kv", f"{a.arch}.loop.varying=bool:true"]
    cmd = [a.nll, "-m", a.model, "--data", a.data, "--out", out, "-c", str(a.ctx), "--precision", "17"] + ov
    t = time.time(); print(datetime.datetime.now().isoformat(), "RUN", " ".join(cmd), flush=True)
    with open(f"{a.logdir}/{a.prefix}_passes{tag}.log", "w") as lg: rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT)
    print(tag, "rc", rc, "wall_s", round(time.time() - t, 1), flush=True)
    json.dump(dict(cmd=cmd, rc=rc, wall_s=round(time.time() - t, 1), finished=datetime.datetime.now().astimezone().isoformat()), open(out + ".meta.json", "w"))
