"""A8 (#1093): TSAI's six measures, plus #892's router gate, recomputed from the runs' metrics.jsonl files.

Seed 1234: A4b+A7x and A4b+A8 (this folder, Kaggle 1 Dec), with #892's A4b+A7 run (Kaggle 29 Nov, a separate run)
beside them for reference. Seed 1235: A4b+A7, A4b+A7x and A4b+A8 trained side by side in one session
(../2026-12-02-router-adamw-seed1235/, Kaggle 2 Dec). All measured with the same rules. Run from the repository root:

    python teams/05-architecture/jobs/evidence/2026-12-01-router-adamw/measures.py

Writes measures.json and prints the two tables used in lab5/router_adamw/README.md.
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
S1235 = os.path.join(HERE, "..", "2026-12-02-router-adamw-seed1235")
RUNS = {
    "seed 1234": {
        "A4b+A7 (#892, separate run)": os.path.join(HERE, "..", "2026-11-29-router-balance", "kaggle-1221", "A4b+A7", "metrics.jsonl"),
        "A4b+A7x": os.path.join(HERE, "A4b+A7x", "metrics.jsonl"),
        "A4b+A8": os.path.join(HERE, "A4b+A8", "metrics.jsonl"),
    },
    "seed 1235 (side by side)": {
        "A4b+A7": os.path.join(S1235, "A4b+A7", "metrics.jsonl"),
        "A4b+A7x": os.path.join(S1235, "A4b+A7x", "metrics.jsonl"),
        "A4b+A8": os.path.join(S1235, "A4b+A8", "metrics.jsonl"),
    },
}
LINE = 0.3125        # TSAI's line: 5 x the even share of 16 experts
IDLE_STEPS = 50      # dead: zero load for 50+ steps in a row (#892's rule)
DEAD_FROM = 300
EARLY_TO = 200


def share(c):
    return max(c) / sum(c) if sum(c) else 0.0


def dead_experts(load, lo):
    late = [r for r in load if r["step"] >= lo]
    if not late:
        return 0
    every = late[1]["step"] - late[0]["step"]
    n = 0
    for layer in range(len(late[0]["expert_load"])):
        for e in range(len(late[0]["expert_load"][layer])):
            run = best = 0
            for r in late:
                run = run + 1 if r["expert_load"][layer][e] == 0 else 0
                best = max(best, run)
            n += best * every >= IDLE_STEPS
    return n


def measures(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    load = [r for r in rows if "expert_load" in r]
    late = [r for r in load if r["step"] > EARLY_TO]
    layers = len(load[0]["expert_load"])
    drift = [r for r in rows if r.get("train/router_drift")]

    def drift_mean(rs):
        if not rs:
            return None
        return round(st.mean(st.mean(v for v in r["train/router_drift"] if v is not None) for r in rs), 4)

    above = [r["step"] for r in load if r["step"] >= 25 and max(share(c) for c in r["expert_load"]) > LINE]
    last = [r for r in rows if "val/bpb" in r][-1]
    return {
        "router_drift_to200": drift_mean([r for r in drift if r["step"] <= EARLY_TO]),
        "router_drift_after200": drift_mean([r for r in drift if r["step"] > EARLY_TO]),
        "busiest_share_avg_after200_pct": [round(100 * st.mean(share(r["expert_load"][l]) for r in late), 1) for l in range(layers)],
        "busiest_share_max_after200_pct": [round(100 * max(share(r["expert_load"][l]) for r in late), 1) for l in range(layers)],
        "max_over_mean_avg_after200": round(st.mean(max(c) / (sum(c) / len(c)) for r in late for c in r["expert_load"] if sum(c)), 2),
        "checks_after200_with_a_layer_at_50pct": [sum(any(share(c) >= 0.5 for c in r["expert_load"]) for r in late), len(late)],
        "dead_experts_from300": dead_experts(load, DEAD_FROM),
        "experts_at_zero_last_check": sum(c.count(0) for c in load[-1]["expert_load"]),
        "early_collapse_checks_to200": sum(1 for r in load if r["step"] <= EARLY_TO and any(share(c) >= LINE for c in r["expert_load"])),
        "gate_highest_share_from25_pct": round(100 * max(max(share(c) for c in r["expert_load"]) for r in load if r["step"] >= 25), 1),
        "gate_last_check_over_line": max(above) if above else None,
        "bpb": {str(r["step"]): round(r["val/bpb"], 4) for r in rows if "val/bpb" in r},
        "bpb_groups_last": {k.split("/")[2]: round(v, 3) for k, v in last.items() if k.startswith("val/groups/")},
    }


def fmt(v):
    return "-" if v is None else str(v)


if __name__ == "__main__":
    allout = {seed: {name: measures(p) for name, p in runs.items()} for seed, runs in RUNS.items()}
    json.dump(allout, open(os.path.join(HERE, "measures.json"), "w", encoding="utf-8"), indent=1)
    rows = [
        ("Router drift, to step 200 / after", lambda m: "%s / %s" % (fmt(m["router_drift_to200"]), fmt(m["router_drift_after200"]))),
        ("Busiest share per layer after step 200, average (%)", lambda m: ", ".join(map(str, m["busiest_share_avg_after200_pct"]))),
        ("Busiest share per layer after step 200, highest (%)", lambda m: ", ".join(map(str, m["busiest_share_max_after200_pct"]))),
        ("Max/mean load after step 200, average", lambda m: str(m["max_over_mean_avg_after200"])),
        ("Load checks after step 200 with a layer at 50%", lambda m: "%d of %d" % tuple(m["checks_after200_with_a_layer_at_50pct"])),
        ("Dead experts from step 300", lambda m: str(m["dead_experts_from300"])),
        ("Experts at zero at the last check", lambda m: str(m["experts_at_zero_last_check"])),
        ("Early collapse: checks to step 200 over 31.25%", lambda m: str(m["early_collapse_checks_to200"])),
        ("Router gate: highest share from step 25 (%); last check over the line", lambda m: "%s; %s" % (m["gate_highest_share_from25_pct"], fmt(m["gate_last_check_over_line"]))),
        ("Held-out bpb at 600 / 1,200 / 1,221", lambda m: " / ".join(str(m["bpb"].get(s)) for s in ("600", "1200", "1221"))),
        ("Held-out bpb at 1,221: English / code / Indic mean", lambda m: " / ".join(str(m["bpb_groups_last"].get(k)) for k in ("english_bpb", "code_bpb", "indic_mean_bpb"))),
    ]
    for seed, out in allout.items():
        names = list(out)
        print("\n**%s**\n" % seed.capitalize())
        print("| Measure | " + " | ".join(names) + " |")
        print("|---|" + "---|" * len(names))
        for label, f in rows:
            print("| %s | %s |" % (label, " | ".join(f(out[n]) for n in names)))
