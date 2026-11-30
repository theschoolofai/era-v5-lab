"""CPU capacity for the data passes: download, clean, dedup hashing, F2 and tokenizing.

In simple words: a Team 1 pipeline run records how long each stage took (pipeline_manifest.json) and how many tokens it
produced (shards_summary.json). Tokens / (seconds x cores) is the stage's rate per core. Dividing a corpus's tokens by
that rate gives the core-hours the stage needs; dividing core-hours by a box's cores gives the fewest hours it can
take on that box (every core busy to the end, which real runs do not reach). Download is not a CPU rate: its time is
the stored bytes over the network bandwidth.

    python teams/07-infrastructure/support/cost/cpu_capacity.py [--inputs <file>] [--json out.json]

Rates come from the run named in the inputs file ("from_run") where the run measured the stage: a stage's seconds and
workers from pipeline_manifest.json, or from the stage's own summary (clean_job_summary.json, overlap_summary.json) when
the manifest does not hold them. Stages the run did not measure per core are typed into the inputs file (tokens,
seconds, cores, each with its source). Only the stdlib is used.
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


def run_file(spec, name):
    """A file of the run: in the run's folder ("dir"), unless the name is a path of its own."""
    return path(os.path.join(spec["dir"], name)) if spec.get("dir") and os.sep not in name else path(name)


def load_run(spec):
    """What a pipeline run recorded: each stage's record, the shard tokens per split, the shard stage's per-part seconds,
    and F2's per-part seconds. spec may give the machine's vcpus, which caps a stage's cores and gives efficiencies."""
    manifest = json.load(open(run_file(spec, spec["pipeline_manifest"]), encoding="utf-8"))
    summary = json.load(open(run_file(spec, spec["shards_summary"]), encoding="utf-8"))
    tokens = {"train": 0, "validation": 0}
    shard_parts = []  # written parts that record their writer's wall seconds (shards_summary.json since #823)
    for key, part in summary["parts"].items():
        if part.get("status") == "written":
            tokens["train" if key.startswith("train/") else "validation"] += part["tokens"]
            if part.get("seconds") is not None:
                shard_parts.append({"part": key, "tokens": part["tokens"], "seconds": float(part["seconds"])})
    run = {"spec": spec, "stages": {s["stage"]: s for s in manifest["stages"]}, "tokens": tokens,
           "shard_parts": shard_parts, "vcpus": spec.get("vcpus")}
    if spec.get("f2_part_seconds"):
        with open(run_file(spec, spec["f2_part_seconds"]), encoding="utf-8") as f:
            run["f2_parts"] = list(csv.DictReader(f))
    return run


def workers_of(src, stage, name):
    """A stage's workers: given as a number, read from a settings file ({"json": path, "key": "workers"}), or recorded
    in the stage's own manifest record (only F2 records it today)."""
    w = src.get("workers")
    if isinstance(w, dict):
        settings = json.load(open(path(w["json"]), encoding="utf-8"))
        return settings[w.get("key", "workers")], f"`{os.path.basename(w['json'])}`"
    if w is not None:
        return w, "inputs file"
    if stage.get("workers") is not None:
        return stage["workers"], "`pipeline_manifest.json`"
    raise ValueError(f"rate {name!r}: the run does not record the stage's workers; give \"workers\" "
                     "(a number, or {\"json\": <settings file>, \"key\": \"workers\"})")


def plural(n, word):
    return f"{n} {word}{'s' if n != 1 else ''}"


def rate(r, run=None):
    """One stage's rate: tokens per core-second, the formula, and (for a pool) its measured efficiency."""
    x = dict(r)
    src = r.get("from_run")
    if src is None:  # typed in, with its source
        x["tokens_per_core_s"] = r["tokens"] / (r["seconds"] * r["cores"])
        x["formula"] = f"{r['tokens']:,} tokens / ({r['seconds']:,} s x {plural(r['cores'], 'core')})"
        return x
    if run is None:
        raise ValueError(f"rate {r['stage']!r} is from_run, but the inputs name no run")
    if "stage" in src and src["stage"] not in run["stages"]:
        raise ValueError(f"rate {r['stage']!r}: the run's manifest has no stage {src['stage']!r}")
    stage = run["stages"].get(src.get("stage"), {})  # a rate read from a stage summary ("file") needs no manifest record
    files, vcpus = run["spec"], run.get("vcpus")
    wall = stage.get("wall_seconds", stage.get("seconds"))
    if src.get("busy_seconds") == "f2_part_seconds":  # summed per-part worker time: the CPU the stage really used
        split = src.get("split", "train")
        rows = run["f2_parts"]
        busy = sum(float(p["seconds"]) for p in rows if p["split"] == split)
        tokens = run["tokens"][split]
        x["tokens_per_core_s"] = tokens / busy
        x["formula"] = (f"{tokens:,} {split} shard tokens / {busy:,.1f} worker-seconds ({split} parts of "
                        f"`{os.path.basename(files['f2_part_seconds'])}`)")
        workers, _ = workers_of(src, stage, r["stage"])
        all_busy = sum(float(p["seconds"]) for p in rows)
        x["efficiency"] = all_busy / (workers * wall)
        x["efficiency_formula"] = (f"{all_busy:,.1f} worker-seconds (all parts) / ({workers} workers x {wall:,.1f} s wall, "
                                   f"`pipeline_manifest.json` stage {src['stage']})")
    elif src.get("busy_seconds") == "shard_parts":  # each part's writer seconds x the tokenizer threads it ran with
        parts = run["shard_parts"]
        if not parts:
            raise ValueError(f"rate {r['stage']!r}: the run's shards_summary.json has no per-part seconds (before #823)")
        workers, wsrc = workers_of(src, stage, r["stage"])
        threads = src.get("threads_per_writer") or (max(1, vcpus // workers) if vcpus else None)
        if threads is None:
            raise ValueError(f"rate {r['stage']!r}: give threads_per_writer, or the run's vcpus (run_shards.py sets "
                             "RAYON_NUM_THREADS to cores / workers)")
        busy = sum(p["seconds"] for p in parts) * threads
        tokens = sum(p["tokens"] for p in parts)
        x["tokens_per_core_s"] = tokens / busy
        x["formula"] = (f"{tokens:,} shard tokens / ({sum(p['seconds'] for p in parts):,.1f} writer-seconds over "
                        f"{len(parts)} parts x {plural(threads, 'thread')} each) (`shards_summary.json`; "
                        f"{workers} writers from {wsrc})")
        if vcpus:
            x["efficiency"] = busy / (vcpus * wall)
            x["efficiency_formula"] = (f"{busy:,.1f} core-seconds / ({vcpus} vCPUs x {wall:,.1f} s wall, "
                                       f"`pipeline_manifest.json` stage {src['stage']})")
    else:  # the stage's own seconds x the cores it ran on (workers, at most the machine's vCPUs)
        where = f"`pipeline_manifest.json` stage {src.get('stage')}"
        if src.get("file"):  # the stage's own summary holds its wall time and workers (clean, MinHash)
            rec = json.load(open(run_file(files, src["file"]), encoding="utf-8"))
            stage = {"seconds": rec[src.get("seconds_key", "wall_seconds")],
                     "workers": rec.get(src.get("workers_key", "workers"))}
            where = f"`{os.path.basename(src['file'])}`"
        workers, wsrc = workers_of(src, stage, r["stage"])
        if wsrc == "`pipeline_manifest.json`" and src.get("file"):
            wsrc = where
        cores = min(workers, vcpus) if vcpus else workers
        seconds = stage.get("seconds", stage.get("wall_seconds"))
        tokens = run["tokens"]["train"] + run["tokens"]["validation"]
        x["tokens_per_core_s"] = tokens / (seconds * cores)
        capped = f", {workers} workers on {vcpus} vCPUs" if vcpus and workers > vcpus else ""
        unit = "core" if vcpus else "worker"
        x["formula"] = (f"{tokens:,} shard tokens / ({seconds:,} s x {plural(cores, unit)}) ({where}; "
                        f"workers from {wsrc}{capped})")
    x["source"] = f"{run['spec']['label']}: " + r.get("source", "")
    x["machine"] = r.get("machine", run["spec"].get("machine", ""))
    return x


def plan(inputs, run=None):
    """Core-hours per stage and scenario, best-case hours per box, and download hours."""
    cpu, supply, boxes = inputs["cpu"], inputs["supply"], inputs["node"]["boxes_vcpu"]
    rates = [rate(r, run) for r in cpu["rates"]]
    scenarios = []
    for spec in cpu["scenarios"]:
        s = spec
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
        sc = {"name": s["name"], "source": s.get("source", ""), "stages": stages, "core_hours": total,
              "hours_on": {str(b): total / b for b in boxes}, "hours_on_with_measured": measured}
        left_out = spec.get("not_as_built", [])  # stages that, as built, do not run at this size (with the reason)
        if left_out:
            unknown = set(left_out) - {x["stage"] for x in stages}
            if unknown:
                raise ValueError(f"scenario {s['name']!r}: not_as_built names no rate: {sorted(unknown)}")
            rest = sum(x["core_hours"] for x in stages if x["stage"] not in left_out)
            sc.update(not_as_built=left_out, not_as_built_reason=spec.get("not_as_built_reason", ""),
                      core_hours_as_built=rest, hours_on_as_built={str(b): rest / b for b in boxes})
        scenarios.append(sc)
    out = {"rates": rates, "scenarios": scenarios, "boxes_vcpu": boxes}
    d = cpu.get("download")
    if d:
        hours = lambda b: {str(g): b * 8 / (g * 1e9) / 3600 for g in d["bandwidths_gbit_s"]}
        out["download"] = {**d, "hours_at": hours(d["stored_bytes"])}
        if d.get("unsized_tokens"):  # datasets with no stored size: estimate them at the sized ones' bytes per token
            share = 1 - d["unsized_tokens"] / supply["raw_tokens"]
            est = d["stored_bytes"] / share
            out["download"].update(sized_token_share=share, all_bytes_estimate=est, hours_at_all_estimate=hours(est))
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
                  "| Stage | Tokens in | Core-hours | " + " | ".join(f"Hours on {b} vCPU" for b in boxes) + " |",
                  "|---|---:|---:|" + "---:|" * len(boxes)]
        for x in s["stages"]:
            lines.append(f"| {x['stage']} | {x['tokens']:,.0f} | {fmt_h(x['core_hours'])} | "
                         + " | ".join(fmt_h(x["hours_on"][str(b)]) for b in boxes) + " |")
        lines.append(f"| **Total** | | **{fmt_h(s['core_hours'])}** | "
                     + " | ".join(f"**{fmt_h(s['hours_on'][str(b)])}** ({s['hours_on'][str(b)] / 24:,.1f} days)" for b in boxes) + " |")
        if s.get("not_as_built"):  # the plan's scenario, which carries it
            lines.append(f"| Total without {', '.join(s['not_as_built'])} | | {fmt_h(s['core_hours_as_built'])} | "
                         + " | ".join(f"{fmt_h(s['hours_on_as_built'][str(b)])} "
                                      f"({s['hours_on_as_built'][str(b)] / 24:,.1f} days)" for b in boxes) + " |")
        if pooled:
            names = ", ".join(r["stage"] for r in pooled)
            lines.append(f"| Total with {names} at its measured efficiency | | | "
                         + " | ".join(f"{fmt_h(s['hours_on_with_measured'][str(b)])} "
                                      f"({s['hours_on_with_measured'][str(b)] / 24:,.1f} days)" for b in boxes) + " |")
        lines.append("")
        if s.get("not_as_built"):
            lines += [f"Not as built at this size: {s['not_as_built_reason']}", ""]
    lines += ["Core-hours = tokens / (tokens per core-second x 3,600): a linear estimate at the measured rates, not a "
              "bound. Hours on a box = core-hours / its vCPUs, with every "
              "core working at the measured rate. A rate measured over a run's wall clock already includes the idle time "
              "it had (its pool's tail, workers waiting); a rate measured per busy core does not, so for those stages the "
              "hours are a lower bound.", ""]
    d = p.get("download")
    if d:
        lines += ["### Download", "",
                  f"Stored (compressed) bytes: {d['stored_bytes'] / 1e12:,.2f} TB. Source: {d['source']}."]
        if d.get("text_bytes"):
            lines.append(f"Uncompressed text of the same datasets: {d['text_bytes'] / 1e12:,.2f} TB ({d['text_source']}).")
        est = "all_bytes_estimate" in d
        if est:
            lines.append(f"These are the sized datasets only, {d['sized_token_share']:.0%} of the supply's raw tokens; "
                         f"{d['unsized_tokens'] / 1e9:,.0f}B tokens have no size ({d['unsized_source']}). If they "
                         f"compress like the rest, all datasets are about {d['all_bytes_estimate'] / 1e12:,.1f} TB.")
        lines += ["", "| Bandwidth | Hours, sized datasets | Days |" + (" Hours, all (estimate) |" if est else ""),
                  "|---|---:|---:|" + ("---:|" if est else "")]
        lines += [f"| {g} Gbit/s | {fmt_h(h)} | {h / 24:,.1f} |"
                  + (f" {fmt_h(d['hours_at_all_estimate'][g])} |" if est else "") for g, h in d["hours_at"].items()]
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
