#!/usr/bin/env python3
"""Extra statistics for the Part A note, from the per-document files only (CPU, a few seconds). Added as a follow-up to Part A:
  1. per-slice 95% intervals for the released model (A1 files): bpb at 3 passes, the 1-pass over 3-pass relative
     increase, the 6-pass minus 3-pass gap; how often 3 passes is the lowest of the six; per-document best pass count;
  2. the same 1-pass over 3-pass comparison in three units (nats per token, bits per byte, bits per character) for
     Indic (11 slices pooled), code and Hindi against English, for the released model and for the variable-loop model;
  3. A2: time per token against layer visits, a straight-line fit.
Document bootstrap stratified by slice, 10,000 resamples, seed 12345 (the 11 Indic slices are pooled by resampling inside
each slice). Intervals are 2.5/97.5 percentiles; the printed value is the point estimate on the full subset.
    python a1_extra_stats.py --results <folder with a1_ and v1_ files> --data <a1_subset.tsv from prep_data.py>
The TSV is read only to count characters per document (for bits per character); no text is printed or stored."""
import argparse, collections, json, math
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--data", required=True, help="the TSV written by prep_data.py (held-out text; only character counts are used)")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
R = a.results
SL = ["en", "hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "or", "as", "math", "sci", "code"]
IND = SL[1:12]
PASSES = ["1", "2", "3", "4", "5", "6"]
L2 = math.log(2)
B = a.boot

SETUP = ("Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), ctx 2048, ubatch 512, 180 held-out documents (15 slices, 532,013 scored bytes), one run per pass count. "
         "Released model = Inkling-2-Mini-IQ4_NL.gguf (A1 files, 6-digit per-document output); variable-loop research model = TML-d24-varloop-research-IQ4_NL.gguf (V1 files, 17 digits). "
         "Document bootstrap stratified by slice, %d resamples, seed 12345; printed value = point estimate, bracket = 95%% percentile interval. Every pass count other than 3 is out of distribution for the released model." % B)


def load(prefix, t):
    d = {}
    for line in open(f"{R}/{prefix}_perdoc_passes{t}.jsonl"):
        r = json.loads(line)
        if not r.get("summary"): d[r["id"]] = r
    return d


D = {t: load("a1", t) for t in PASSES}
V = {t: load("v1", t) for t in PASSES}
ids = list(D["3"])
assert all(list(V[t]) == ids for t in PASSES)
sl = np.array([D["3"][i]["slice"] for i in ids])
byt = np.array([D["3"][i]["scored_bytes"] for i in ids], float)
tok = np.array([D["3"][i]["scored_tokens"] for i in ids], float)
chars_per_byte = {}
for line in open(a.data):
    s, i, h = line.rstrip("\n").split("\t"); t = bytes.fromhex(h).decode(); chars_per_byte[i] = len(t) / len(t.encode())
chars = byt * np.array([chars_per_byte[i] for i in ids])
N = {"released": np.stack([[D[t][i]["nll_nats"] for i in ids] for t in PASSES]),
     "varloop": np.stack([[V[t][i]["nll_nats"] for i in ids] for t in PASSES])}   # [6 pass counts, docs]
rng = np.random.default_rng(12345)
idx = {s: np.where(sl == s)[0] for s in SL}


def draw(slices):
    return np.concatenate([idx[s][rng.integers(0, len(idx[s]), (B, len(idx[s])))] for s in slices], 1)


def q(x, scale=1.0, d=4, sign=False):
    f = "{:%s.%df}" % ("+" if sign else "", d)
    return f.format(scale * np.median(x)) + " [" + f.format(scale * np.percentile(x, 2.5)) + ", " + f.format(scale * np.percentile(x, 97.5)) + "]"


def pt_ci(point, boots, scale=1.0, d=4, sign=False):
    f = "{:%s.%df}" % ("+" if sign else "", d)
    return f.format(scale * point) + " [" + f.format(scale * np.percentile(boots, 2.5)) + ", " + f.format(scale * np.percentile(boots, 97.5)) + "]"


out, J = [], {}
# ---- 1. per-slice intervals, released model
out.append("## Per-slice intervals, released model (A1)\n")
out.append(SETUP + " Entries: bpb at 3 passes; (bpb at 1 pass / bpb at 3 passes - 1) in percent; bpb(6p) - bpb(3p); share of resamples in which 3 passes is the lowest of the six; documents (of the slice) whose lowest loss is at 3 passes. Slices with 4 to 6 documents have intervals that are too narrow (4 documents give only 35 distinct resamples).\n")
out.append("| slice | docs | 3p bpb | 1p over 3p, percent | 6p minus 3p, bpb | 3p lowest of 6 (resamples) | docs best at 3p |")
out.append("|---|---|---|---|---|---|---|")
J["per_slice_released"] = {}
Nr = N["released"]
for s in SL:
    ii = idx[s]; n = len(ii)
    pt = Nr[:, ii].sum(1) / (byt[ii].sum() * L2)
    bi = ii[rng.integers(0, n, (B, n))]
    nb = Nr[:, bi].sum(2) / (byt[bi].sum(1) * L2)
    rel = nb[0] / nb[2] - 1; d63 = nb[5] - nb[2]
    best3 = float((nb.argmin(0) == 2).mean())
    perdoc = Nr[:, ii] / byt[ii]; docs3 = int((perdoc.argmin(0) == 2).sum())
    out.append(f"| {s} | {n} | {pt_ci(pt[2], nb[2])} | {pt_ci(100 * (pt[0] / pt[2] - 1), 100 * rel, 1, 1, True)} % | {pt_ci(pt[5] - pt[2], d63, 1, 4, True)} | {100 * best3:.1f} % | {docs3}/{n} |")
    J["per_slice_released"][s] = dict(docs=n, bpb3=float(pt[2]), rel_1_over_3=float(pt[0] / pt[2] - 1), d6_minus_3=float(pt[5] - pt[2]), p_3_lowest=best3, docs_best_at_3=docs3)
best_all = collections.Counter(int(b) + 1 for b in (Nr / byt).argmin(0))
out.append(f"\nPer document, the lowest loss is at 3 passes for {best_all[3]} of {len(ids)} documents; the others are best at {', '.join(f'{k} passes ({v})' for k, v in sorted(best_all.items()) if k != 3)}.")
J["docs_best_pass_count"] = {str(k): v for k, v in sorted(best_all.items())}

# ---- 2. units
out.append("\n## The 3-to-1 pass increase in three units: Indic, code and Hindi against English\n")
out.append(SETUP + " Entry = loss(1 pass) minus loss(3 passes) for the group minus the same for English, in the unit named; 'relative' is (loss(1p)/loss(3p) - 1) of the group minus English's, in percentage points. A relative increase is the same in every unit. Bits per character uses the characters of the scored part of each document (document characters per byte times scored bytes). Indic = hi, bn, ta, te, kn, ml, mr, gu, pa, or, as pooled (82 documents).\n")
out.append("| model | group minus English | relative, points | nats per token | bits per byte | bits per character |")
out.append("|---|---|---|---|---|---|")
J["units"] = {}
for model, name in (("released", "released model"), ("varloop", "variable-loop model")):
    X = N[model]; n1, n3 = X[0], X[2]
    groups = {"en": ["en"], "indic": IND, "code": ["code"], "hi": ["hi"]}
    ii_ = {g: draw(sls) for g, sls in groups.items()}
    stat = {}
    for g, ii in ii_.items():
        a1_, a3_ = n1[ii].sum(1), n3[ii].sum(1)
        stat[g] = dict(rel=a1_ / a3_ - 1, tok=(a1_ - a3_) / tok[ii].sum(1), byte=(a1_ - a3_) / (byt[ii].sum(1) * L2), char=(a1_ - a3_) / (chars[ii].sum(1) * L2))
    point = {}
    for g, sls in groups.items():
        jj = np.concatenate([idx[s] for s in sls]); p1, p3 = n1[jj].sum(), n3[jj].sum()
        point[g] = dict(rel=p1 / p3 - 1, tok=(p1 - p3) / tok[jj].sum(), byte=(p1 - p3) / (byt[jj].sum() * L2), char=(p1 - p3) / (chars[jj].sum() * L2))
    J["units"][model] = {"point": point}
    for g in ("indic", "code", "hi"):
        row = []
        for k, scale, d in (("rel", 100, 1), ("tok", 1, 3), ("byte", 1, 4), ("char", 1, 4)):
            row.append(pt_ci(point[g][k] - point["en"][k], stat[g][k] - stat["en"][k], scale, d, True))
        out.append(f"| {name} | {g if g != 'indic' else 'Indic (11 slices)'} | " + " | ".join(row) + " |")
        J["units"][model][g + "_minus_en"] = {k: point[g][k] - point["en"][k] for k in ("rel", "tok", "byte", "char")}
    out.append(f"| {name} | English itself | {pt_ci(point['en']['rel'], stat['en']['rel'], 100, 1, True)} % | {pt_ci(point['en']['tok'], stat['en']['tok'], 1, 3, True)} | {pt_ci(point['en']['byte'], stat['en']['byte'], 1, 4, True)} | {pt_ci(point['en']['char'], stat['en']['char'], 1, 4, True)} |")

# ---- 3. A2 linear fit
a2 = json.load(open(f"{R}/a2_speed_memory.json"))["runs"]
out.append("\n## A2: time per token against layer visits\n")
out.append("Setup: Apple M6 Mac, llama.cpp aa631e0 (Metal), tools/bench.cpp, released IQ4_NL, batch 1, pp 512 / tg 128, mean of 3 repetitions per pass count (A2 table). Estimated, not a new measurement: a least-squares line through the six points, ms per token = intercept + slope x layer visits (visits = 6 + 12 x passes + 6).\n")
vis = np.array([12 + 12 * int(t) for t in PASSES], float)
out.append("| phase | intercept, ms | slope, ms per layer visit | largest residual, ms | speed at 1 pass over speed at 3 passes | exactly proportional would be |")
out.append("|---|---|---|---|---|---|")
J["a2_fit"] = {}
for name, key in (("generation (tg128)", "tg_tps_mean"), ("prompt processing (pp512)", "pp_tps_mean")):
    s = np.array([a2[t][key] for t in PASSES]); ms = 1000 / s
    A = np.vstack([np.ones_like(vis), vis]).T; c, *_ = np.linalg.lstsq(A, ms, rcond=None)
    res = float(np.max(np.abs(ms - A @ c)))
    out.append(f"| {name} | {c[0]:.2f} | {c[1]:.3f} | {res:.2f} | {s[0] / s[2]:.2f} | {48 / 24:.2f} |")
    J["a2_fit"][key] = dict(intercept_ms=float(c[0]), slope_ms_per_visit=float(c[1]), max_residual_ms=res, speed_ratio_1p_over_3p=float(s[0] / s[2]))
open(f"{R}/a1_extra_stats.md", "w").write("\n".join(out) + "\n")
json.dump(dict(setup=SETUP, **J), open(f"{R}/a1_extra_stats.json", "w"), indent=1, default=float)
print("\n".join(out))
