r"""D7: reproduce the report's numbers from the evidence files.

    # the 5-lane objective and the lane table, from D6's analyze.py output (committed in jobs/logs/2026-12-02-d7-anneal/proxy_runs/)
    python -I teams/01-data-a/quality/d7_check.py objective \
        --analysis teams/01-data-a/jobs/logs/2026-12-02-d7-anneal/proxy_runs/analysis_summary.csv

    # the per-phase tokens and repeats, from the runs' sampler_summary.json (d7_runs_v1.tar.gz on D6's d6-v1 release)
    python -I teams/01-data-a/quality/d7_check.py phases --runs <unpacked d7_runs_v1>/runs --out anneal_phases.json

objective: per seed, the mean of H1 english, code, math, science and H2 code-adjacent bits per byte, for the D7 arm minus B0; the mean
over seeds; both arms' seed ranges; and per lane the delta, its 95% interval and D6's rule (above the larger seed range and the
interval excludes 0), all as analyze.py wrote them.
phases: per seed and annealed pack, the tokens drawn before and after the switch, the share of the pack (before) and of its top tier
(after), the pack's epoch at the end (0 = no document read twice), the queued tokens dropped at the switch, and the lanes' delivered
tokens. Numbers only.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ARM = "B0+d7_anneal_top10-f1ee3070"
LANES = [("h1", "lane", "english"), ("h1", "lane", "code"), ("h1", "lane", "math"), ("h1", "lane", "science"), ("h2", "lane", "code-adjacent")]


def objective(analysis, arm=ARM, base="B0"):
    rows = list(csv.DictReader(open(analysis, encoding="utf-8")))

    def row(lvl, kind, name, a):
        for r in rows:
            if r["level"] == lvl and r["kind"] == kind and r["name"] == name and r["arm"] == a:
                return r
        sys.exit(f"ERROR: no row {lvl}/{kind}/{name} for {a} in {analysis}")

    def obj(a):
        per = [json.loads(row(*l, a)["bpb_by_seed"]) for l in LANES]
        return {s: sum(p[s] for p in per) / len(per) for s in per[0]}

    b, d = obj(base), obj(arm)
    delta = {s: d[s] - b[s] for s in sorted(d)}
    lanes = {}
    for r in rows:
        if r["arm"] == arm and r["kind"] in ("lane", "pooled"):
            lanes[f'{r["level"]}/{r["name"]}'] = {
                "delta": round(float(r["delta_vs_base"]), 4), "ci": [round(float(r["delta_ci_lo"]), 4), round(float(r["delta_ci_hi"]), 4)],
                "threshold": round(float(r["threshold"]), 4),
                "passes_rule": r["exceeds_seed_spread"] == "True" and r["ci_excludes_0"] == "True"}
    return {"arm": arm, "objective_delta_by_seed": {s: round(v, 4) for s, v in delta.items()},
            "objective_delta_mean": round(sum(delta.values()) / len(delta), 4),
            "seed_range": {base: round(max(b.values()) - min(b.values()), 4), arm: round(max(d.values()) - min(d.values()), 4)},
            "lanes": lanes}


def phases(runs, arm=ARM):
    out = {}
    seeds = sorted(Path(runs, arm).glob("s*/sampler_summary.json"))
    if not seeds:
        sys.exit(f"ERROR: no {arm}/s*/sampler_summary.json under {runs}")
    for f in seeds:
        s = json.loads(f.read_text(encoding="utf-8"))
        an = s["anneal"]
        sw, after = an["switch"], an["tokens_served_after_switch"]
        packs = {}
        for k in sorted(sw["packs"]):
            p, q = s["packs"][k], sw["packs"][k]
            packs[k] = {"lane": p["lane"], "train_tokens": p["train_tokens"], "top_tier_tokens": q["anneal_tokens"],
                        "drawn_before_switch": q["tokens_served_before_switch"], "drawn_after_switch": after[k],
                        "before_share_of_pack": round(q["tokens_served_before_switch"] / p["train_tokens"], 4),
                        "after_share_of_top_tier": round(after[k] / q["anneal_tokens"], 4), "epoch_at_end": p["epoch"]}
        out[f.parent.name] = {"switch_step": sw["step"], "steps": s["steps"], "keep_list_sha256": an["sha256"],
                              "queued_tokens_dropped": sw.get("queued_tokens_dropped", {}),
                              "lane_tokens_delivered": s["lane_tokens_delivered"],
                              "packs_with_epoch_above_0": sorted(k for k, v in s["packs"].items() if v["epoch"] > 0),
                              "annealed_packs": packs}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("objective")
    o.add_argument("--analysis", required=True)
    p = sub.add_parser("phases")
    p.add_argument("--runs", required=True)
    p.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = objective(a.analysis) if a.cmd == "objective" else phases(a.runs)
    text = json.dumps(res, indent=2) + "\n"
    if a.cmd == "phases" and a.out:
        Path(a.out).write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
