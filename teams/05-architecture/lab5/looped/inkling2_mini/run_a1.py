#!/usr/bin/env python3
"""A1: exact NLL / bits-per-byte per loop pass count on a fixed held-out subset, per slice.
Runs the nll tool once per pass count (kv override of <arch>.loop.count; passes=1 also sets loop.varying=true)."""
import argparse, collections, datetime, json, math, os, subprocess, sys, time
ap = argparse.ArgumentParser()
ap.add_argument("--nll", required=True, help="the compiled tools/nll.cpp")
ap.add_argument("--model", required=True, help="GGUF file")
ap.add_argument("--data", required=True, help="the TSV written by prep_data.py")
ap.add_argument("--arch", required=True, help="GGUF arch prefix, e.g. inkling2_loop")
ap.add_argument("--passes", default="3,1,2,4,5,6", help="comma list; 'base' = no override")
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--outdir", required=True)
ap.add_argument("--logdir", required=True)
ap.add_argument("--max-docs", type=int, default=-1)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True); os.makedirs(a.logdir, exist_ok=True)
summary = {}
for tag in a.passes.split(","):
    ov = []
    if tag != "base":
        n = int(tag); ov += ["--override-kv", f"{a.arch}.loop.count=int:{n}"]
        if n == 1: ov += ["--override-kv", f"{a.arch}.loop.varying=bool:true"]
    out = f"{a.outdir}/a1_perdoc_passes{tag}.jsonl"
    cmd = [a.nll, "-m", a.model, "--data", a.data, "--out", out, "-c", str(a.ctx)] + ov + (["--max-docs", str(a.max_docs)] if a.max_docs >= 0 else [])
    t = time.time(); print(datetime.datetime.now().isoformat(), "RUN", " ".join(cmd), flush=True)
    with open(f"{a.logdir}/a1_passes{tag}.log", "w") as lg: rc = subprocess.call(cmd, stdout=lg, stderr=subprocess.STDOUT)
    wall = time.time() - t
    if rc: print("FAILED rc", rc, flush=True); summary[tag] = dict(error=f"rc={rc}", cmd=cmd); continue
    per = collections.defaultdict(lambda: dict(docs=0, scored_tokens=0, scored_bytes=0, nll_nats=0.0)); tot = None
    for l in open(out):
        r = json.loads(l)
        if r.get("summary"): tot = r; continue
        s = per[r["slice"]]; s["docs"] += 1; s["scored_tokens"] += r["scored_tokens"]; s["scored_bytes"] += r["scored_bytes"]; s["nll_nats"] += r["nll_nats"]
    for s in per.values():
        s["nll_per_token"] = s["nll_nats"] / s["scored_tokens"]; s["bpb"] = s["nll_nats"] / (s["scored_bytes"] * math.log(2))
    allv = dict(docs=sum(s["docs"] for s in per.values()), scored_tokens=sum(s["scored_tokens"] for s in per.values()),
                scored_bytes=sum(s["scored_bytes"] for s in per.values()), nll_nats=sum(s["nll_nats"] for s in per.values()))
    allv["nll_per_token"] = allv["nll_nats"] / allv["scored_tokens"]; allv["bpb_pooled"] = allv["nll_nats"] / (allv["scored_bytes"] * math.log(2))
    allv["bpb_macro_mean_over_slices"] = sum(s["bpb"] for s in per.values()) / len(per)
    summary[tag] = dict(cmd=cmd, wall_s=round(wall, 1), tool_summary=tot, per_slice=per, all=allv, bpb_method="exact: total NLL (nats) / (UTF-8 bytes of scored tokens * ln 2)")
    print(tag, "all nll/tok", allv["nll_per_token"], "bpb", allv["bpb_pooled"], "wall", wall, flush=True)
    json.dump(dict(arch=a.arch, ctx=a.ctx, data=a.data, model=a.model, runs=summary, written=datetime.datetime.now().astimezone().isoformat()),
              open(f"{a.outdir}/a1_loss_per_pass.json", "w"), indent=1)
