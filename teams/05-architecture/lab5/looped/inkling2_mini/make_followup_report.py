#!/usr/bin/env python3
"""Follow-up report: V1 (variable-loop research model per pass count), N1 (NVFP4 against IQ4_NL). Writes v1_varloop_*.json,
n1_*.json-like numbers into followups_numbers.json and summary_followups.md in --results. (The D1 section, the DSpark
near-tie check, is in teams/12-quantization/serving/speculative/inkling_dspark/ and is skipped when its file is absent.)
Bootstrap: stratified by slice, resample documents (same resampled indices for every model/pass => paired), 2000 resamples, seed 0.
Printed numbers are POINT estimates on the full subset; the bracket is the 2.5/97.5 percentile interval of the bootstrap distribution."""
import argparse, json, math, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True, help="folder with the a1_, v1_ and n1_ per-document files"); R = ap.parse_args().results
B = 2000; LN2 = math.log(2)
SL = ["en", "hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as", "math", "sci", "code"]
def complete(path): return os.path.exists(path) and '"summary"' in open(path).read()[-700:]
def load(path):
    docs = {}; summ = None
    for l in open(path):
        r = json.loads(l)
        if r.get("summary"): summ = r
        else: docs[r["id"]] = r
    return docs, summ
V = {t: load(f"{R}/v1_perdoc_passes{t}.jsonl")[0] for t in ["base", "1", "2", "3", "4", "5", "6"] if complete(f"{R}/v1_perdoc_passes{t}.jsonl")}
N = {t: load(f"{R}/n1_perdoc_passes{t}.jsonl")[0] for t in ["1", "3", "6"] if complete(f"{R}/n1_perdoc_passes{t}.jsonl")}
A = {t: load(f"{R}/a1_perdoc_passes{t}.jsonl")[0] for t in ["1", "3", "6"]}
ids = list(V["3"].keys()); sl = np.array([V["3"][i]["slice"] for i in ids])
byt = np.array([V["3"][i]["scored_bytes"] for i in ids], float); tok = np.array([V["3"][i]["scored_tokens"] for i in ids], float)
def vec(D, t):
    assert list(D[t].keys()) == ids, "doc order/ids differ"
    assert (np.array([D[t][i]["scored_bytes"] for i in ids], float) == byt).all() and (np.array([D[t][i]["scored_tokens"] for i in ids], float) == tok).all()
    return np.array([D[t][i]["nll_nats"] for i in ids])
M = {}  # model -> pass -> nll vector
M["varloop"] = {t: vec(V, t) for t in V}
if N: M["nvfp4"] = {t: vec(N, t) for t in N}
M["iq4nl"] = {t: vec(A, t) for t in A}
idx = {s: np.where(sl == s)[0] for s in SL}
def bpb(x, ii): return x[ii].sum() / (byt[ii].sum() * LN2)
def metrics(x, ii):  # per-slice bpb dict + pooled + macro, for index set ii (list of doc indices, may repeat)
    out = {}
    s_ = sl[ii]
    for s in SL:
        m = ii[s_ == s]; out[s] = bpb(x, m)
    out["pooled"] = bpb(x, ii); out["macro"] = float(np.mean([out[s] for s in SL]))
    return out
KEYS = SL + ["pooled", "macro"]
full = np.arange(len(ids))
rng = np.random.default_rng(0)
boots = [np.concatenate([rng.choice(idx[s], len(idx[s])) for s in SL]) for _ in range(B)]
cache = {}
def dist(model, t):  # list of metric dicts over bootstraps
    k = (model, t)
    if k not in cache: cache[k] = [metrics(M[model][t], ii) for ii in boots]
    return cache[k]
def point(model, t): return metrics(M[model][t], full)
def pct(a): return np.percentile(a, [2.5, 97.5])
def fmt(p, ci, d=4, sign=False):
    f = f"{{:{'+' if sign else ''}.{d}f}}"; return f"{f.format(p)} [{f.format(ci[0])}, {f.format(ci[1])}]"
def diff_stat(m1, t1, m0, t0, kind):  # point + CI of metric(m1,t1) - metric(m0,t0) ('abs') or ratio-1 ('rel') per key
    p1, p0 = point(m1, t1), point(m0, t0); d1, d0 = dist(m1, t1), dist(m0, t0); res = {}
    for k in KEYS:
        if kind == "abs": pt = p1[k] - p0[k]; bs = np.array([a[k] - b[k] for a, b in zip(d1, d0)])
        else: pt = p1[k] / p0[k] - 1; bs = np.array([a[k] / b[k] - 1 for a, b in zip(d1, d0)])
        res[k] = dict(point=pt, lo=float(pct(bs)[0]), hi=float(pct(bs)[1]))
    return res
def rel_stat(mA, tA, mB, tB):  # relative increase (bpb at tA / bpb at 3) for model mA minus the same for mB -> (rel_A - rel_B)
    res = {}; pa, pa3, pb, pb3 = point(mA, tA), point(mA, "3"), point(mB, tB), point(mB, "3")
    da, da3, db, db3 = dist(mA, tA), dist(mA, "3"), dist(mB, tB), dist(mB, "3")
    for k in KEYS:
        pt = (pa[k] / pa3[k] - 1) - (pb[k] / pb3[k] - 1)
        bs = np.array([(a[k] / a3[k] - 1) - (b[k] / b3[k] - 1) for a, a3, b, b3 in zip(da, da3, db, db3)])
        res[k] = dict(point=pt, lo=float(pct(bs)[0]), hi=float(pct(bs)[1]))
    return res
SETUP = ("Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/nll.cpp at 17 significant digits (built then as `nll_hp`), ctx 2048, ubatch 512, 180 held-out docs (the prep_data.py subset, 15 slices, 532,013 scored bytes), one run per cell, "
         "bpb = total NLL / (scored UTF-8 bytes x ln 2). Intervals: paired, slice-stratified document bootstrap, 2000 resamples, seed 0; printed value = point estimate on the full subset, bracket = 95% percentile interval.")
def row(label, cells): return f"| {label} | " + " | ".join(cells) + " |"
def fp(pt, lo, hi, d=1, sign=True): return fmt(100 * pt, (100 * lo, 100 * hi), d, sign)
NAME = {"pooled": "ALL pooled", "macro": "ALL mean of slices"}
def cell(model, t, k, d=4):
    p = point(model, t)[k]; return fmt(p, pct([a[k] for a in dist(model, t)]), d)
out = []; J = {}
vp = ["1", "2", "3", "4", "5", "6"]
out.append("# Part A follow-ups: varloop, NVFP4, DSpark divergence\n")
out.append("Run 30 Nov 2026 (IST) on the Apple M6 Mac. Models: varloop = `TML-d24-varloop-research-IQ4_NL.gguf` (loop.varying=true in the file; trained for 1 to 5 passes per the blog); "
           "released = `Inkling-2-Mini-IQ4_NL.gguf` (A1 results, 6-digit per-document output); NVFP4 = `Inkling-2-Mini-NVFP4.gguf` (native NVFP4 experts). "
           "Pass count is set with the `loop.count` override (3 = the file's own setting); 1 pass also needs `loop.varying=true` on the released and NVFP4 files.\n")
# ---------- V1a
out.append("## V1a. Varloop: bpb per slice at 1 to 6 passes\n"); out.append(SETUP + " 6 passes is OUTSIDE the training range (1 to 5).\n")
out.append("| slice | " + " | ".join(f"{t}p" + (" (outside training range)" if t == "6" else "") for t in vp) + " |"); out.append("|---|" + "---|" * len(vp))
for k in KEYS: out.append(row(NAME.get(k, k), [cell("varloop", t, k) for t in vp]))
J["v1_bpb"] = {t: {k: dict(point=point("varloop", t)[k], lo=float(pct([a[k] for a in dist("varloop", t)])[0]), hi=float(pct([a[k] for a in dist("varloop", t)])[1])) for k in KEYS} for t in vp}
# ---------- V1b
out.append("\n## V1b. Varloop: change in bpb vs 3 passes (paired), per slice\n"); out.append(SETUP + " Entry = bpb(N passes) - bpb(3 passes), point [95% CI]; positive = worse than 3 passes. 6p is outside the training range.\n")
vq = [t for t in vp if t != "3"]
D = {t: diff_stat("varloop", t, "varloop", "3", "abs") for t in vq}; Rl = {t: diff_stat("varloop", t, "varloop", "3", "rel") for t in vq}
out.append("| slice | " + " | ".join(f"{t}p - 3p" for t in vq) + " |"); out.append("|---|" + "---|" * len(vq))
for k in KEYS: out.append(row(NAME.get(k, k), [fmt(D[t][k]["point"], (D[t][k]["lo"], D[t][k]["hi"]), 4, True) for t in vq]))
J["v1_delta_vs_3"] = D; J["v1_rel_vs_3"] = Rl
# ---------- V1c
out.append("\n## V1c. Varloop: pooled curve, 1 to 6 passes\n"); out.append(SETUP + " 6p is outside the training range (1 to 5).\n")
out.append("| passes | pooled bpb [CI] | pooled - 3p [CI] | pooled rel. to 3p [CI] | mean-of-slices bpb [CI] | mean-of-slices - 3p [CI] |"); out.append("|---|---|---|---|---|---|")
for t in vp:
    if t == "3": dd = dict(pooled=dict(point=0, lo=0, hi=0), macro=dict(point=0, lo=0, hi=0)); rr = dict(pooled=dict(point=0, lo=0, hi=0))
    else: dd = D[t]; rr = Rl[t]
    out.append(row(t + "p" + (" (outside training range)" if t == "6" else ""), [cell("varloop", t, "pooled"), fmt(dd["pooled"]["point"], (dd["pooled"]["lo"], dd["pooled"]["hi"]), 4, True),
                fp(rr["pooled"]["point"], rr["pooled"]["lo"], rr["pooled"]["hi"]) + " %", cell("varloop", t, "macro"), fmt(dd["macro"]["point"], (dd["macro"]["lo"], dd["macro"]["hi"]), 4, True)]))
d = np.abs(M["varloop"]["base"] - M["varloop"]["3"]); f = open(f"{R}/v1_perdoc_passesbase.jsonl").read().splitlines(); f3 = open(f"{R}/v1_perdoc_passes3.jsonl").read().splitlines()
ident = sum(a == b for a, b in zip(f[:-1], f3[:-1]))
out.append(f"\nCheck (varloop): no override vs `loop.count=3` override: {ident}/{len(ids)} per-document lines byte-identical at 17 digits; max |delta NLL| per document = {d.max():.3g} nats.")
J["v1_base_vs_3"] = dict(identical_lines=ident, docs=len(ids), max_abs_diff_nll=float(d.max()))
# ---------- V1 8-pass failure
m8 = json.load(open(f"{R}/v1_pass8_failed.meta.json"))
out.append("\n## V1g. Varloop at 8 passes: failed to build the graph\n")
out.append(f"Setup: same command as the other passes (`nll_hp ... --override-kv inkling2_loop.loop.count=int:8`), llama.cpp aa631e0 Metal. The process aborted after {m8['wall_s']} s (rc {m8['rc']} = SIGABRT) while reserving the compute graph, before any document was scored (meta: `v1_pass8_failed.meta.json`).\n")
out.append("Cause (from the log): `ggml_new_object: not enough space in the context's memory pool (needed 9445904, available 9445536)` followed by `GGML_ASSERT(obj_new) failed` at `ggml.c:1841`, raised from `llama_model_inkling2_loop::graph::build_layer` during `sched_reserve` / `graph_reserve`. "
           "The graph-building context is sized once from the model's tensor count (`graph_max_nodes()` = max(1024, nodes-per-tensor x n_tensors); `max_nodes = 22528` in the log) and does not grow with the pass count. With 8 passes the unrolled graph (6 + 12 x 8 + 6 = 108 layer visits, `108 layers` in the recurrent-state line of the log) needs 368 bytes more object memory than the pool has (the failure is on the 1-token reserve graph, the first one built). "
           "So this is a llama.cpp sizing limit for the unrolled loop graph, not a model, weights or memory-exhaustion failure; 6 passes (84 layer visits) built fine. Not worked around here: it would need a change to llama.cpp (e.g. a larger node budget for looped models), which was not made here (the build tree is unmodified at aa631e0).")
# ---------- V1d
out.append("\n## V1d. Relative increase in bpb from 3 passes to 1 pass: varloop vs released model\n"); out.append(SETUP + " Entry = bpb(1p)/bpb(3p) - 1 (percent). Last column = varloop minus released (IQ4_NL), paired over documents, in percentage points.\n")
out.append("| slice | varloop [CI] | released IQ4_NL [CI] | varloop - released (pct points) [CI] |"); out.append("|---|---|---|---|")
RV = diff_stat("varloop", "1", "varloop", "3", "rel"); RIq = diff_stat("iq4nl", "1", "iq4nl", "3", "rel"); RVD = rel_stat("varloop", "1", "iq4nl", "1")
for k in KEYS: out.append(row(NAME.get(k, k), [fp(RV[k]["point"], RV[k]["lo"], RV[k]["hi"]), fp(RIq[k]["point"], RIq[k]["lo"], RIq[k]["hi"]), fp(RVD[k]["point"], RVD[k]["lo"], RVD[k]["hi"])]))
J["v1d_rel_increase_3_to_1"] = dict(varloop=RV, released_iq4nl=RIq, varloop_minus_released=RVD)
# ---------- V1e slice vs English
def rel_vs_en(model, s):
    p = point(model, "1"); p3 = point(model, "3"); pt = (p[s] / p3[s] - 1) - (p["en"] / p3["en"] - 1)
    bs = np.array([(a[s] / a3[s] - 1) - (a["en"] / a3["en"] - 1) for a, a3 in zip(dist(model, "1"), dist(model, "3"))])
    return dict(point=pt, lo=float(pct(bs)[0]), hi=float(pct(bs)[1]))
out.append("\n## V1e. Is the 3-to-1 relative increase different from English's, per slice?\n"); out.append(SETUP + " Entry = (bpb(1p)/bpb(3p) - 1) of the slice minus the same quantity for English, in percentage points, point [95% CI]; "
           "'resolved' = the interval excludes 0. 14 comparisons per model, no multiple-comparison correction.\n")
out.append("| slice | varloop: slice - en [CI] | varloop resolved? | released IQ4_NL: slice - en [CI] | released resolved? |"); out.append("|---|---|---|---|---|")
ve = {}; res_v = []; res_r = []
for s in SL[1:]:
    a_ = rel_vs_en("varloop", s); b_ = rel_vs_en("iq4nl", s); ve[s] = dict(varloop=a_, released_iq4nl=b_)
    ra = a_["lo"] > 0 or a_["hi"] < 0; rb = b_["lo"] > 0 or b_["hi"] < 0
    (res_v if ra else []).append(s); (res_r if rb else []).append(s)
    out.append(row(s, [fp(a_["point"], a_["lo"], a_["hi"]), "yes" if ra else "no", fp(b_["point"], b_["lo"], b_["hi"]), "yes" if rb else "no"]))
J["v1e_rel_increase_vs_english"] = ve
out.append(f"\nReading: English's own increase is {fp(RV['en']['point'], RV['en']['lo'], RV['en']['hi'])} % for varloop and {fp(RIq['en']['point'], RIq['en']['lo'], RIq['en']['hi'])} % for the released model. "
           f"Slices resolved as different from English (interval excludes 0): varloop {len(res_v)}/14 ({', '.join(res_v) or 'none'}); released {len(res_r)}/14 ({', '.join(res_r) or 'none'}). "
           f"Not resolved: varloop {', '.join(x for x in SL[1:] if x not in res_v)}; released {', '.join(x for x in SL[1:] if x not in res_r)}. In size, the varloop slices differ from English by about 1 to 3 percentage points on a base of {fp(RV['en']['point'], RV['en']['lo'], RV['en']['hi'])} %, whereas the released model's slices differ by about 20 to 42 points on a base of {fp(RIq['en']['point'], RIq['en']['lo'], RIq['en']['hi'])} %. "
           "Slices with few documents (as 4, ta 5, pa 5, mr 6) have intervals that are probably too narrow, because a bootstrap over 4 to 6 documents cannot show the spread of a real new sample.")
# ---------- V1f
out.append("\n## V1f. 6 passes vs 3: bpb(6p)/bpb(3p) - 1 (percent), varloop vs released\n"); out.append(SETUP + " 6 passes is outside the training range for both (varloop 1 to 5; released 3 only).\n")
out.append("| slice | varloop [CI] | released IQ4_NL [CI] | varloop - released (pct points) [CI] |"); out.append("|---|---|---|---|")
a_ = diff_stat("varloop", "6", "varloop", "3", "rel"); b_ = diff_stat("iq4nl", "6", "iq4nl", "3", "rel"); c_ = rel_stat("varloop", "6", "iq4nl", "6")
for k in KEYS: out.append(row(NAME.get(k, k), [fp(a_[k]["point"], a_[k]["lo"], a_[k]["hi"]), fp(b_[k]["point"], b_[k]["lo"], b_[k]["hi"]), fp(c_[k]["point"], c_[k]["lo"], c_[k]["hi"])]))
J["v1f_rel_6_vs_3"] = dict(varloop=a_, released_iq4nl=b_, varloop_minus_released=c_)
# ---------- N1
n1 = dict(bpb={}, delta_nvfp4_minus_iq4nl={})
SN = SETUP + " IQ4_NL numbers come from the A1 per-document files (same documents and tool settings; 6-digit per-document output, i.e. rounding of order 1e-6 relative); NVFP4 numbers are 17-digit. Delta = NVFP4 - IQ4_NL, paired."
for i, t in enumerate(["1", "3", "6"]):
    out.append(f"\n## N1{'abc'[i]}. NVFP4 vs IQ4_NL (released model), {t} pass{'es' if t != '1' else ''}: bpb per slice\n"); out.append(SN + ("" if t != "6" else " 6 passes is outside the released model's trained count (3).") + "\n")
    out.append("| slice | IQ4_NL [CI] | NVFP4 [CI] | NVFP4 - IQ4_NL [CI] |"); out.append("|---|---|---|---|")
    DD = diff_stat("nvfp4", t, "iq4nl", t, "abs"); n1["delta_nvfp4_minus_iq4nl"][t] = DD; n1["bpb"][t] = dict(iq4nl=point("iq4nl", t), nvfp4=point("nvfp4", t))
    for k in KEYS: out.append(row(NAME.get(k, k), [cell("iq4nl", t, k), cell("nvfp4", t, k), fmt(DD[k]["point"], (DD[k]["lo"], DD[k]["hi"]), 4, True)]))
    mx = max(SL, key=lambda s: abs(DD[s]["point"])); out.append(f"\nLargest per-slice |difference|: {mx} {DD[mx]['point']:+.4f} bpb; pooled {DD['pooled']['point']:+.4f} [{DD['pooled']['lo']:+.4f}, {DD['pooled']['hi']:+.4f}]. "
               f"Slices whose interval excludes 0: {', '.join(f'{s_} ({DD[s_]['point']:+.4f})' for s_ in SL if DD[s_]['lo'] > 0 or DD[s_]['hi'] < 0) or 'none'} (4 to 9 documents per Indic slice, so these intervals are rough).")
out.append("\n## N1d. Released model, relative increase in bpb from 3 passes to 1 pass: IQ4_NL vs NVFP4\n"); out.append(SN + " Entry = bpb(1p)/bpb(3p) - 1 (percent); last column in percentage points.\n")
out.append("| slice | IQ4_NL [CI] | NVFP4 [CI] | NVFP4 - IQ4_NL (pct points) [CI] |"); out.append("|---|---|---|---|")
RI = diff_stat("iq4nl", "1", "iq4nl", "3", "rel"); RN = diff_stat("nvfp4", "1", "nvfp4", "3", "rel"); RD = rel_stat("nvfp4", "1", "iq4nl", "1")
n1["rel_increase_3_to_1"] = dict(iq4nl=RI, nvfp4=RN, nvfp4_minus_iq4nl=RD)
for k in KEYS: out.append(row(NAME.get(k, k), [fp(RI[k]["point"], RI[k]["lo"], RI[k]["hi"]), fp(RN[k]["point"], RN[k]["lo"], RN[k]["hi"]), fp(RD[k]["point"], RD[k]["lo"], RD[k]["hi"])]))
J["n1"] = n1
# ---------- D1
D1P = f"{R}/d1_dspark_divergence.json"   # produced by the DSpark folder's analyze_d1.py; absent here
if os.path.exists(D1P):
    d1 = json.load(open(D1P)); S = d1["summary"]; PP = d1["per_prompt"]
    out.append("\n## D1. DSpark text-difference check (greedy, 20 prompts)\n")
    out.append("Setup: released `Inkling-2-Mini-IQ4_NL.gguf`, llama-server aa631e0 (Metal) `--offline -ngl 99 -c 4096 -fa on --jinja --parallel 1 --no-warmup -t 8`, explicit local paths; exactly as A3 (`run_a3.py`): same 20 prompts (first 10 chat + first 10 reason of `prompts_v1.jsonl`), the model's own chat template, `/v1/chat/completions`, temperature 0, seed 1, max_tokens 192, cache_prompt false, one request at a time; "
               "the only addition is `logprobs: true, top_logprobs: 2`, which returns each generated token's id and its top-2 log-probabilities (log-softmax of the target model's logits, so a log-probability gap equals the logit gap). Three separate server launches: alone run 1, alone run 2, DSpark `--spec-draft-n-max 3` with `dspark-Inkling-2-Mini-Q8_0.gguf`. Raw ids/text are kept only in `partA/data/d1_*.json` (local, not for commit); `results/d1_dspark_divergence.json` has numbers only. Gap = top-1 minus top-2 log-probability (nats) at the first differing position, in each path.\n")
    def line(key, title):
        c = S[key]; out.append(f"* {title}: {c['n_identical']}/{c['n_prompts']} prompts identical" + (f"; different: {', '.join(c['differing'])}" if c["differing"] else "") + ".")
    line("alone_1_vs_alone_2", "alone run 1 vs alone run 2"); line("alone_1_vs_dspark_3", "alone run 1 vs DSpark n_max 3"); line("alone_2_vs_dspark_3", "alone run 2 vs DSpark n_max 3")
    out.append(f"* DSpark drafted {S['dspark_totals']['draft_n']} tokens, accepted {S['dspark_totals']['accepted']}.\n")
    rows_ = []
    for e in PP:
        for key, lab in [("alone_1_vs_alone_2", "alone 1 vs alone 2"), ("alone_1_vs_dspark_3", "alone 1 vs DSpark")]:
            c = e[key]
            if c["identical"]: continue
            if c["kind"] != "token differs": rows_.append(f"| {e['id']} | {lab} | {c['first_diff_pos']} | {c['kind']} | n/a | n/a | n/a | {c['n_a']} / {c['n_b']} |"); continue
            rows_.append(f"| {e['id']} | {lab} | {c['first_diff_pos']} | {c['a']['gap_nats']:.4f} (p1 {c['a']['p1']:.3f}, p2 {c['a']['p2']:.3f}, chose {c['a']['chosen_is']}) | {c['b']['gap_nats']:.4f} (p1 {c['b']['p1']:.3f}, p2 {c['b']['p2']:.3f}, chose {c['b']['chosen_is']}) | "
                         f"{c['n_positions_with_smaller_gap_a']} / {c['n_positions_with_smaller_gap_b']} | {c['n_a']} / {c['n_b']} |")
    out.append("Per-prompt differences. Position = 0-based index of the first differing generated token (reasoning tokens included). First gap = first run named (alone 1), second gap = the other path (alone 2 or DSpark).\n")
    out.append("| prompt | pair | first diff position | gap path 1 (nats) | gap path 2 (nats) | positions with a smaller gap, of 3,276 in each path's run (path 1 / path 2) | tokens (path 1 / path 2) |"); out.append("|---|---|---|---|---|---|---|")
    out += rows_ if rows_ else ["| none | | | | | | |"]
    g = S["alone_1_all_positions_gap_nats"]
    out.append(f"\nReference: over all {g['n']} generated positions of alone run 1 the top-1 minus top-2 gap has median {g['median']:.2f} nats, 10th percentile {g['p10']:.3f}, 5th {g['p05']:.3f}, 1st {g['p01']:.3f}; {100*g['frac_below_0p1']:.1f}% of positions are below 0.1 nats and {100*g['frac_below_0p5']:.1f}% below 0.5.")
    dd_ = [(e, e["alone_1_vs_dspark_3"]) for e in PP if not e["alone_1_vs_dspark_3"]["identical"]]
    pl = [c["prefix_chosen_logprob_diff"] for _, c in dd_]; pl_all = [e["alone_1_vs_dspark_3"]["prefix_chosen_logprob_diff"] for e in PP if e["alone_1_vs_dspark_3"]["prefix_chosen_logprob_diff"]]
    out.append("\nFindings.")
    out.append(f"1. Model alone is deterministic across its two runs: {S['alone_1_vs_alone_2']['n_identical']}/20 prompts have identical token ids, and the top-2 log-probabilities are bit-for-bit identical at every position of every prompt (prompts with any log-probability difference: {S['alone_runs_bitwise_logprobs']['prompts_with_any_logprob_difference']}). All three D1 runs also reproduce the A3 text hashes (alone 1: {S['same_text_as_A3']['alone_1']}/20, alone 2: {S['same_text_as_A3']['alone_2']}/20, DSpark n_max 3 vs A3's default n_max 3: {S['same_text_as_A3']['dspark_3']}/20), and the DSpark drafted/accepted counts equal A3's 3876/1965.")
    out.append(f"2. DSpark n_max 3 differs from the model alone on {len(dd_)}/20 prompts ({', '.join(e['id'] for e, _ in dd_)}); the same two against both alone runs.")
    for e, c in dd_:
        out.append(f"   * {e['id']}: first difference at generated-token position {c['first_diff_pos']} (alone {c['n_a']} tokens, DSpark {c['n_b']} tokens). Top-2 gap at the split: alone {c['a']['gap_nats']:.4f} nats (p {c['a']['p1']:.3f} vs {c['a']['p2']:.3f}), DSpark verification {c['b']['gap_nats']:.4f} nats (p {c['b']['p1']:.3f} vs {c['b']['p2']:.3f}). In each path the token it chose was its own top-1 and the other path's token was its top-2 ({'yes' if c['other_token_in_a_top2'] and c['other_token_in_b_top2'] else 'NO'}). Only {c['n_positions_with_smaller_gap_a']} (alone) and {c['n_positions_with_smaller_gap_b']} (DSpark) of 3,276 positions have a smaller gap.")
    pm = max(x["max_abs"] for x in pl) if pl else float("nan")
    out.append(f"3. The splits sit at near-ties: gaps of 0.004 to 0.014 nats (top-1 and top-2 probabilities differ by 0.4 to 1.4 percent relative), against a median gap of {g['median']:.1f} nats; in each path at most 12 of the 3,276 positions have a smaller gap (rank 2 to 13). The two paths do not compute identical numbers: on the shared prefix before the split (130 to 154 tokens), the chosen-token log-probability differs between alone and DSpark verification by up to {pm:.3f} nats on these two prompts (up to {max(x['max_abs'] for x in pl_all):.3f} nats over all 20 prompts), larger than the split gaps. So the pattern is consistent with a small numerical difference between the two paths (verification evaluates several tokens in one batch, so the matmul shapes differ on Metal) flipping a near-tie; I did not test that cause directly.")
    out.append("4. Limits: one run per mode and one pass over 20 prompts (2 differences in 20); after the split the two texts diverge, so nothing is claimed about later tokens; the generation uses the model's chat template with reasoning tokens counted in the 192; the check does not prove that DSpark verification is exact in general, only that the two differences seen here are near-ties and the model alone is repeatable. The machine ran on battery power for D1 (63%, not AC as in A3); greedy decoding does not depend on that. Raw ids, text and log-probabilities: local `partA/data/d1_*.json` only.")
json.dump(dict(setup=SETUP, **J), open(f"{R}/followups_numbers.json", "w"), indent=1, default=float)
open(f"{R}/summary_followups.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
