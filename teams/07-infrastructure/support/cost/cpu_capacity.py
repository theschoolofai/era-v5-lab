"""CPU capacity for the data passes: download, clean, dedup hashing, F2 and tokenizing (Lab 5, core task 3).

In simple words: Team 1 measured how many p1536 tokens one CPU core gets through per second in each stage. Dividing a
corpus's tokens by that rate gives the core-hours the stage needs; dividing core-hours by a box's cores gives the
fewest hours it can take on that box (every core busy to the end, which real runs do not reach). Download is not a
CPU rate: its time is the stored bytes over the network bandwidth.

    python teams/07-infrastructure/support/cost/cpu_capacity.py [--inputs <file>] [--json out.json]

Every number comes from the inputs file, with its source: swap a rate or a scenario there when a better measurement
lands. Only the stdlib is used.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def rate(r):
    """Tokens per core-second, and the formula that gives it."""
    value = r["tokens"] / (r["seconds"] * r["cores"])
    return value, f"{r['tokens']:,} tokens / ({r['seconds']:,} s x {r['cores']} core{'s' if r['cores'] != 1 else ''})"


def plan(inputs):
    """Core-hours per stage and scenario, best-case hours per box, and download hours."""
    rates = []
    for r in inputs["rates"]:
        value, formula = rate(r)
        x = {**r, "tokens_per_core_s": value, "formula": formula}
        if "pool" in r:  # a measured pool: how close its wall time came to every worker busy at the per-core rate
            pl = r["pool"]
            x["efficiency"] = (pl["tokens"] / pl["seconds"]) / (pl["workers"] * value)
        rates.append(x)
    boxes = inputs.get("boxes_vcpu", [])
    scenarios = []
    for s in inputs["scenarios"]:
        stages = []
        for r in rates:
            tokens = s[r["input"]]
            core_h = tokens / r["tokens_per_core_s"] / 3600
            x = {"stage": r["stage"], "tokens": tokens, "core_hours": core_h,
                 "hours_on": {str(b): core_h / b for b in boxes}}
            if "efficiency" in r:
                x["hours_on_measured"] = {str(b): core_h / b / r["efficiency"] for b in boxes}
            stages.append(x)
        total = sum(x["core_hours"] for x in stages)
        # best case for every stage, except those with a measured pool efficiency
        measured = {str(b): sum(x.get("hours_on_measured", x["hours_on"])[str(b)] for x in stages) for b in boxes}
        scenarios.append({"name": s["name"], "source": s.get("source", ""), "stages": stages, "core_hours": total,
                          "hours_on": {str(b): total / b for b in boxes}, "hours_on_with_measured": measured})
    out = {"rates": rates, "scenarios": scenarios, "boxes_vcpu": boxes}
    d = inputs.get("download")
    if d:
        out["download"] = {**d, "hours_at": {str(g): d["stored_bytes"] * 8 / (g * 1e9) / 3600 for g in d["bandwidths_gbit_s"]}}
    return out


def fmt_h(h):
    if h < 1:
        return f"{h:.2f}"
    return f"{h:,.1f}" if h < 100 else f"{h:,.0f}"


def report(p):
    boxes = p["boxes_vcpu"]
    lines = ["### Measured rates (p1536 tokens per core-second)", "",
             "| Stage | Tokens/s per core | Formula | Machine | Source |", "|---|---:|---|---|---|"]
    for r in p["rates"]:
        lines.append(f"| {r['stage']} | {r['tokens_per_core_s']:,.0f} | {r['formula']} | {r['machine']} | {r['source']} |")
    lines += ["", "Caveats per rate:", ""] + [f"- **{r['stage']}:** {r['caveats']}" for r in p["rates"]] + [""]
    pooled = [r for r in p["rates"] if "efficiency" in r]
    for r in pooled:
        pl = r["pool"]
        lines += [f"Measured pool efficiency, {r['stage']}: **{r['efficiency']:.0%}** = ({pl['tokens']:,} tokens / "
                  f"{pl['seconds']:,} s) / ({pl['workers']} workers x {r['tokens_per_core_s']:,.0f}). Source: {pl['source']}.", ""]
    for s in p["scenarios"]:
        lines += [f"### {s['name']}", "", f"Tokens: {s['source']}.", "",
                  "| Stage | Tokens in | Core-hours | " + " | ".join(f"Hours on {b} vCPU (best case)" for b in boxes) + " |",
                  "|---|---:|---:|" + "---:|" * len(boxes)]
        for x in s["stages"]:
            lines.append(f"| {x['stage']} | {x['tokens']:,.0f} | {fmt_h(x['core_hours'])} | "
                         + " | ".join(fmt_h(x["hours_on"][str(b)]) for b in boxes) + " |")
        lines.append(f"| **Total** | | **{fmt_h(s['core_hours'])}** | "
                     + " | ".join(f"**{fmt_h(s['hours_on'][str(b)])}** ({s['hours_on'][str(b)] / 24:,.1f} days)" for b in boxes) + " |")
        if pooled:
            names = ", ".join(r["stage"] for r in pooled)
            lines.append(f"| Total with {names} at its measured efficiency | | | "
                         + " | ".join(f"{fmt_h(s['hours_on_with_measured'][str(b)])} "
                                      f"({s['hours_on_with_measured'][str(b)] / 24:,.1f} days)" for b in boxes) + " |")
        lines.append("")
    lines += ["Core-hours = tokens / (tokens per core-second x 3,600). Hours on a box = core-hours / its vCPUs: every core "
              "busy to the end, so a lower bound on the time.", ""]
    d = p.get("download")
    if d:
        lines += ["### Download", "",
                  f"Stored (compressed) bytes: {d['stored_bytes'] / 1e12:,.2f} TB. Source: {d['source']}.", "",
                  "| Bandwidth | Hours | Days |", "|---|---:|---:|"]
        lines += [f"| {g} Gbit/s | {fmt_h(h)} | {h / 24:,.1f} |" for g, h in d["hours_at"].items()]
        lines += ["", "Hours = bytes x 8 / bandwidth. Bandwidths are assumptions; the node's is not known yet. "
                  "Download uses little CPU; its cost is network time and disk.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", default=os.path.join(HERE, "cpu_capacity_inputs.json"),
                    help="rates, scenarios, boxes and download size (JSON; default: the file next to this script)")
    ap.add_argument("--json", default=None, help="also write the numbers as JSON here (for the cost table)")
    a = ap.parse_args(argv)
    p = plan(json.load(open(a.inputs, encoding="utf-8")))
    print(report(p))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(p, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
