#!/usr/bin/env python3
"""Build tables (markdown + summary_tables.json) from the A1 and A2 result files in --results.
Also a stratified (by slice) document-level bootstrap of the pooled and mean-of-slices bits-per-byte, and of the paired
difference to 3 passes. The tables print the POINT estimate on the full subset with the 95% percentile interval of the
bootstrap (an earlier version printed the mean of the bootstrap draws in the centre; fixed). A2's buffer
sizes are parsed from the buffer_lines stored in a2_speed_memory.json, so no log files are needed.
The A3 (DSpark) tables are in teams/12-quantization/serving/speculative/inkling_dspark/. Python 3.8 or later."""
import argparse, json, math, os, re
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True, help="folder with a1_perdoc_passes{1..6}.jsonl and a2_speed_memory.json")
ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
SL = ["en", "hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as", "math", "sci", "code"]
PASSES = ["1", "2", "3", "4", "5", "6"]
out = []; js = {}
def load(tag):
    docs = {}
    for l in open(f"{a.results}/a1_perdoc_passes{tag}.jsonl"):
        r = json.loads(l)
        if not r.get("summary"): docs[r["id"]] = r
    return docs
D = {t: load(t) for t in PASSES}
ids = list(D["3"].keys()); sl = np.array([D["3"][i]["slice"] for i in ids])
nll = {t: np.array([D[t][i]["nll_nats"] for i in ids]) for t in PASSES}
byt = np.array([D["3"][i]["scored_bytes"] for i in ids], float); tok = np.array([D["3"][i]["scored_tokens"] for i in ids], float)
assert all((np.array([D[t][i]["scored_bytes"] for i in ids]) == byt).all() for t in PASSES)
def stats(x, mask):  # nll vector, mask
    return x[mask].sum() / tok[mask].sum(), x[mask].sum() / (byt[mask].sum() * math.log(2))
out.append("## A1 loss per pass count (NLL nats/token ; bits per byte), exact\n")
out.append("Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp (6 digits), ctx 2048, ubatch 512, 180 held-out documents (15 slices, 532,013 scored bytes), released Inkling-2-Mini-IQ4_NL.gguf; one run per pass count. Pass counts other than 3 are out of distribution for this file (it declares loop.count 3, loop.varying false). bpb = total NLL / (scored UTF-8 bytes x ln 2); the first token of each 2,048-token window has no prediction and is not scored.\n")
out.append("| slice | docs | scored tok | scored bytes | " + " | ".join(f"{t}p nll/tok | {t}p bpb" for t in PASSES) + " |"); out.append("|" + "---|" * (4 + 2 * len(PASSES)))
js["a1"] = {}
for s in SL + ["ALL(pooled)", "ALL(mean of slices)"]:
    if s == "ALL(pooled)": m = np.ones(len(ids), bool)
    elif s == "ALL(mean of slices)": m = None
    else: m = sl == s
    row = []; js["a1"][s] = {}
    for t in PASSES:
        if m is None:
            v = [stats(nll[t], sl == q) for q in SL]; n_, b_ = np.mean([x[0] for x in v]), np.mean([x[1] for x in v])
        else: n_, b_ = stats(nll[t], m)
        row += [f"{n_:.4f}", f"{b_:.4f}"]; js["a1"][s][t] = dict(nll_per_token=n_, bpb=b_)
    mm = np.ones(len(ids), bool) if m is None else m
    out.append(f"| {s} | {mm.sum()} | {int(tok[mm].sum())} | {int(byt[mm].sum())} | " + " | ".join(row) + " |")
# bootstrap
rng = np.random.default_rng(0); idx_by = {s: np.where(sl == s)[0] for s in SL}
def boot_once():
    ii = np.concatenate([rng.choice(idx_by[s], len(idx_by[s])) for s in SL]); return ii
res = {t: [] for t in PASSES}; resm = {t: [] for t in PASSES}; diffs = {t: [] for t in PASSES}
for _ in range(a.boot):
    ii = boot_once(); s_ = sl[ii]
    for t in PASSES:
        res[t].append(nll[t][ii].sum() / (byt[ii].sum() * math.log(2)))
        resm[t].append(np.mean([nll[t][ii][s_ == q].sum() / (byt[ii][s_ == q].sum() * math.log(2)) for q in SL]))
out.append("\n## Bootstrap (stratified by slice, resampling documents, %d resamples, seed 0): point estimate and 95%% percentile interval of bpb\n" % a.boot)
out.append("Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp (6 digits), ctx 2048, ubatch 512, 180 held-out documents (15 slices, 532,013 scored bytes), released Inkling-2-Mini-IQ4_NL.gguf. Pass counts other than 3 are out of distribution for this file.\n")
out.append("| passes | pooled bpb [95% CI] | mean-of-slices bpb [95% CI] | pooled bpb minus 3-pass pooled bpb [95% CI, paired] |"); out.append("|---|---|---|---|")
js["bootstrap"] = {}
for t in PASSES:
    lo, hi = np.percentile(res[t], [2.5, 97.5]); lo2, hi2 = np.percentile(resm[t], [2.5, 97.5])
    pp, pm = js["a1"]["ALL(pooled)"][t]["bpb"], js["a1"]["ALL(mean of slices)"][t]["bpb"]       # point estimates, as in the A1 table
    dd = np.array(res[t]) - np.array(res["3"]); dl, dh = np.percentile(dd, [2.5, 97.5]); dpt = pp - js["a1"]["ALL(pooled)"]["3"]["bpb"]
    out.append(f"| {t} | {pp:.4f} [{lo:.4f}, {hi:.4f}] | {pm:.4f} [{lo2:.4f}, {hi2:.4f}] | {dpt:+.4f} [{dl:+.4f}, {dh:+.4f}] |")
    js["bootstrap"][t] = dict(pooled_point=pp, pooled=[lo, hi], macro_point=pm, macro=[lo2, hi2], diff_vs_3_point=dpt, diff_vs_3=[dl, dh])
# A2
a2 = json.load(open(f"{a.results}/a2_speed_memory.json"))["runs"]
def bufs(t):
    L = "\n".join(a2[t]["buffer_lines"])
    w = sum(float(x) for x in re.findall(r"load_tensors:\s+MTL0_Mapped model buffer size =\s+([\d.]+) MiB", L))
    wc = sum(float(x) for x in re.findall(r"load_tensors:\s+CPU_Mapped model buffer size =\s+([\d.]+) MiB", L))
    kv = sum(float(x) for x in re.findall(r"llama_kv_cache:\s+MTL0 KV buffer size =\s+([\d.]+) MiB", L))
    rs = sum(float(x) for x in re.findall(r"llama_memory_recurrent:\s+MTL0 RS buffer size =\s+([\d.]+) MiB", L))
    cm = re.findall(r"sched_reserve:\s+MTL0 compute buffer size =\s+([\d.]+) MiB", L); cc = re.findall(r"sched_reserve:\s+CPU compute buffer size =\s+([\d.]+) MiB", L)
    cells = re.findall(r"size = [\d.]+ MiB \(\s*(\d+) cells", L)
    return dict(weights_metal_mib=w, weights_cpu_mib=wc, kv_metal_mib=kv, recurrent_state_mib=rs, compute_metal_mib=float(cm[-1]) if cm else None,
                compute_cpu_mib=float(cc[-1]) if cc else None, kv_cells=int(cells[0]) if cells else None)
out.append("\n## A2 speed and memory (pp512 / tg128, batch 1, mean of 3 reps; same build and flags)\n")
out.append("Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal, -ngl 99, flash attention auto, f16 KV, 8 threads), tools/bench.cpp, one model load per pass count, n_ctx 648 (pp 512 + tg 128 + 8), one warm-up then 3 timed reps, prompt = first 512 tokens of 6 held-out C4 documents, released Inkling-2-Mini-IQ4_NL.gguf. These tools use llama_context_default_params, so the sliding-window layers hold a full-size cache (swa_full true); the KV column is at 768 cells only. Max RSS is dominated by the memory-mapped weights and the peak footprint excludes mapped file pages, so neither says how much GPU memory a pass count needs.\n")
out.append("| passes | layer visits | pp512 tok/s (reps) | tg128 tok/s (reps) | weights MiB (Metal+CPU) | KV MiB @ n_ctx=648 (768 cells) | recurrent MiB | compute MiB (Metal+CPU) | max RSS GiB | peak footprint GiB |"); out.append("|" + "---|" * 10)
js["a2"] = {}
for t in PASSES:
    r = a2[t]; b = bufs(t); n = int(t); visits = 6 + 12 * n + 6; js["a2"][t] = dict(r, **b, layer_visits=visits)
    pp_reps = ", ".join("%.0f" % x["pp_tps"] for x in r["reps"]); tg_reps = ", ".join("%.1f" % x["tg_tps"] for x in r["reps"])
    out.append(f"| {t} | {visits} | {r['pp_tps_mean']:.1f} ({pp_reps}) | {r['tg_tps_mean']:.2f} ({tg_reps}) | "
               f"{b['weights_metal_mib']+b['weights_cpu_mib']:.0f} | {b['kv_metal_mib']:.0f} | {b['recurrent_state_mib']:.1f} | {b['compute_metal_mib']:.0f}+{b['compute_cpu_mib']:.0f} | {r['max_rss_bytes']/2**30:.2f} | {r['peak_footprint_bytes']/2**30:.2f} |")
open(f"{a.results}/summary_tables.md", "w").write("\n".join(out) + "\n"); json.dump(js, open(f"{a.results}/summary_tables.json", "w"), indent=1, default=float)
print("\n".join(out))
