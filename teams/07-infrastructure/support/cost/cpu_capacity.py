"""CPU capacity for the data passes: download, clean, dedup hashing, F2 and tokenizing.

In simple words: a Team 1 pipeline run records how long each stage took (pipeline_manifest.json) and how many tokens it
produced (shards_summary.json). Tokens / (seconds x cores) is the stage's rate per core. Dividing a corpus's tokens by
that rate gives the core-hours the stage needs; dividing core-hours by a box's cores gives the fewest hours it can
take on that box (every core busy to the end, which real runs do not reach). Download is not a CPU rate: its time is
the stored bytes over the network bandwidth.

    python teams/07-infrastructure/support/cost/cpu_capacity.py [--inputs <file>] [--json out.json]

Rates come from the run named in the inputs file ("from_run") where the run measured the stage, and from the inputs
file itself (tokens, seconds, cores, each with its source) where it did not. When corpus-v1 returns, point "run" at
its files and move each stage to "from_run". Only the stdlib is used.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))  # support/cost -> repository root
DEFAULT_INPUTS = os.path.join(HERE, "data_capacity_inputs.json")


def path(p):
    """Paths in the inputs file are relative to the repository root; absolute ones stay as they are."""
    return os.path.join(REPO, p)


def load_run(spec):
    """What a pipeline run recorded: each stage's record, the shard tokens per split, and F2's per-part seconds."""
    manifest = json.load(open(path(spec["pipeline_manifest"]), encoding="utf-8"))
    summary = json.load(open(path(spec["shards_summary"]), encoding="utf-8"))
    tokens = {"train": 0, "validation": 0}
    for key, part in summary["parts"].items():
        if part.get("status") == "written":
            tokens["train" if key.startswith("train/") else "validation"] += part["tokens"]
    run = {"spec": spec, "stages": {s["stage"]: s for s in manifest["stages"]}, "tokens": tokens}
    if spec.get("f2_part_seconds"):
        with open(path(spec["f2_part_seconds"]), encoding="utf-8") as f:
            run["f2_parts"] = list(csv.DictReader(f))
    return run


def rate(r, run=None):
    """One stage's rate: tokens per core-second, the formula, and (for a pool) its measured efficiency."""
    x = dict(r)
    src = r.get("from_run")
    if src is None:  # typed in, with its source
        x["tokens_per_core_s"] = r["tokens"] / (r["seconds"] * r["cores"])
        x["formula"] = f"{r['tokens']:,} tokens / ({r['seconds']:,} s x {r['cores']} core{'s' if r['cores'] != 1 else ''})"
        return x
    if run is None:
        raise ValueError(f"rate {r['stage']!r} is from_run, but the inputs name no run")
    stage = run["stages"][src["stage"]]
    files = run["spec"]
    if src.get("busy_seconds") == "f2_part_seconds":  # summed per-part worker time: the CPU the stage really used
        split = src.get("split", "train")
        rows = run["f2_parts"]
        busy = sum(float(p["seconds"]) for p in rows if p["split"] == split)
        tokens = run["tokens"][split]
        x["tokens_per_core_s"] = tokens / busy
        x["formula"] = (f"{tokens:,} {split} shard tokens / {busy:,.1f} worker-seconds ({split} parts of "
                        f"`{os.path.basename(files['f2_part_seconds'])}`)")
        workers, wall = stage["workers"], stage["wall_seconds"]
        all_busy = sum(float(p["seconds"]) for p in rows)
        x["efficiency"] = all_busy / (workers * wall)
        x["efficiency_formula"] = (f"{all_busy:,.1f} worker-seconds (all parts) / ({workers} workers x {wall:,.1f} s wall, "
                                   f"`pipeline_manifest.json` stage {src['stage']})")
    else:  # the stage's own seconds x the cores it ran on
        cores = src.get("workers", stage.get("workers"))
        if cores is None:
            raise ValueError(f"rate {r['stage']!r}: the run does not record the stage's workers; give \"workers\"")
        seconds = stage.get("seconds", stage.get("wall_seconds"))
        tokens = run["tokens"]["train"] + run["tokens"]["validation"]
        x["tokens_per_core_s"] = tokens / (seconds * cores)
        x["formula"] = (f"{tokens:,} shard tokens / ({seconds:,} s x {cores} core{'s' if cores != 1 else ''}) "
                        f"(`pipeline_manifest.json` stage {src['stage']})")
    x["source"] = f"{run['spec']['label']}: " + r.get("source", "")
    x["machine"] = r.get("machine", run["spec"].get("machine", ""))
    return x


def plan(inputs, run=None):
    """Core-hours per stage and scenario, best-case hours per box, and download hours."""
    cpu, supply, boxes = inputs["cpu"], inputs["supply"], inputs["node"]["boxes_vcpu"]
    rates = [rate(r, run) for r in cpu["rates"]]
    scenarios = []
    for s in cpu["scenarios"]:
        if s.get("from_run"):
            t = run["tokens"]["train"] + run["tokens"]["validation"]
            s = {"name": s["name"], "raw": t, "cleaned": t, "source": f"{run['spec']['label']}: shard tokens"}
        elif s.get("from_supply"):
            s = {"name": s["name"], "raw": supply["raw_tokens"], "cleaned": supply["cleaned_tokens"], "source": supply["source"]}
        stages = []
        for r in rates:
            tokens = s[r["input"]]
            core_h = tokens / r["tokens_per_core_s"] / 3600
            x = {"stage": r["stage"], "tokens": tokens, "core_hours": core_h, "hours_on": {str(b): core_h / b for b in boxes}}
            if "efficiency" in r:
                x["hours_on_measured"] = {str(b): core_h / b / r["efficiency"] for b in boxes}
            stages.append(x)
        total = sum(x["core_hours"] for x in stages)
        # best case for every stage, except those with a measured pool efficiency
        measured = {str(b): sum(x.get("hours_on_measured", x["hours_on"])[str(b)] for x in stages) for b in boxes}
        scenarios.append({"name": s["name"], "source": s.get("source", ""), "stages": stages, "core_hours": total,
                          "hours_on": {str(b): total / b for b in boxes}, "hours_on_with_measured": measured})
    out = {"rates": rates, "scenarios": scenarios, "boxes_vcpu": boxes}
    d = cpu.get("download")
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
        lines += [f"Measured pool efficiency, {r['stage']}: **{r['efficiency']:.0%}** = {r['efficiency_formula']}.", ""]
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
    ap.add_argument("--inputs", default=DEFAULT_INPUTS, help="the shared inputs file (default: next to this script)")
    ap.add_argument("--json", default=None, help="also write the numbers as JSON here")
    a = ap.parse_args(argv)
    inputs = json.load(open(a.inputs, encoding="utf-8"))
    run = load_run(inputs["cpu"]["run"]) if inputs["cpu"].get("run") else None
    p = plan(inputs, run)
    print(report(p))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(p, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
