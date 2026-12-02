"""Cost per million tokens on two GPU types, on-demand and spot, plus what a restart costs (Lab 5, design task 5).

In simple words: a node is paid for every hour it is rented, so the cost of a million tokens is the price of a
node-hour divided by the tokens the node gets through in an hour. Prices are stated per 8-GPU node (TSAI's rule); the
per-GPU medians they come from stay in the inputs file. The rate is measured in a real run (dry run 2), over the wall
clock, which includes evaluations and saves. A restart costs node-hours (restart_cost_lab5.md), and spot is cheaper
than on-demand until reclaims come often enough to eat the saving: the break-even is printed.

    python teams/07-infrastructure/support/cost/gpu_cost.py [--inputs <file>] [--json out.json]

    price per node-hour = GPUs per node x median price per GPU-hour (the inputs file)
    cost per million tokens = price per node-hour x 1,000,000 / (tokens per second per node x 3,600)
    tokens per second per node = GPUs per node x dry run 2's rate on 1 GPU
    break-even restarts per clock hour = (1 - spot price / on-demand price) / node-hours per restart

Prices and their sources live in the shared inputs file (data_capacity_inputs.json). Only the stdlib is used.
"""
import argparse
import json
import os
import sys

try:
    from . import shard_storage  # imported as cost.gpu_cost (tests)
except ImportError:              # run as a script: shard_storage.py sits next to this file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import shard_storage

RATES = (("wall_scored", "real tokens, wall clock"), ("step_scored", "real tokens, inside steps"),
         ("wall_positions", "input positions, wall clock"))
PRIMARY = "wall_scored"


def per_million(price_per_gpu_h, tokens_per_s):
    return price_per_gpu_h * 1e6 / (tokens_per_s * 3600)


def plan(inputs, dryrun):
    """Every number of the cost section, as one dict (also what --json writes)."""
    gpus, g = inputs["node"]["gpus"], inputs["gpu"]
    rates = {k: dryrun["rates"][k] for k, _ in RATES}
    rows, restarts, breakeven = [], [], []
    for p in g["prices"]:
        for kind in ("on_demand", "spot"):
            price = p[kind]
            # per node: (gpus x price) / (gpus x rate) is the same as per GPU
            rows.append({"gpu": p["gpu"], "kind": kind, "price": price, "node_price": price * gpus,
                         "per_million": {k: per_million(price * gpus, rates[k]["value"] * gpus) for k in rates}})
            r = g["restart"]
            restarts.append({"gpu": p["gpu"], "kind": kind, "node_hour": price * gpus,
                             "unplanned": r["unplanned_node_hours"] * gpus * price,
                             "planned": r["planned_node_hours"] * gpus * price})
        ratio = p["spot"] / p["on_demand"]
        # r restarts per clock hour lose r x h of each node-hour, so a useful hour on spot costs spot / (1 - r x h);
        # it equals on-demand at r = (1 - spot / on-demand) / h. Counted per useful hour instead, it is
        # (on-demand / spot - 1) / h, which is higher; per clock hour is what a reclaim rate is quoted in.
        lost = 1 - ratio
        breakeven.append({"gpu": p["gpu"], "ratio": ratio,
                          "unplanned_per_h": lost / g["restart"]["unplanned_node_hours"],
                          "planned_per_h": lost / g["restart"]["planned_node_hours"]})
    return {"gpus_per_node": gpus, "prices": g["prices"], "cross_check": g.get("cross_check", []),
            "restart": g["restart"], "rates": rates, "dryrun_steps": dryrun["steps"],
            "scored_share": dryrun["scored_share"], "cost": rows, "restarts": restarts, "breakeven": breakeven}


def money(x):
    return f"${x:,.2f}" if x >= 0.995 else f"${x:,.3f}"


def kind_name(kind):
    return "on-demand" if kind == "on_demand" else "spot"


def report(p):
    g = p["gpus_per_node"]
    lines = [f"### Prices (per {g}-GPU node-hour, bf16)", "",
             f"| GPU | {g}-GPU node-hour, on-demand | {g}-GPU node-hour, spot | Spot / on-demand | Statistic | Source | "
             "Page updated | Read |",
             "|---|---:|---:|---:|---|---|---|---|"]
    for x in p["prices"]:
        lines.append(f"| {x['gpu']} | {money(x['on_demand'] * g)} | {money(x['spot'] * g)} | "
                     f"{x['spot'] / x['on_demand']:.0%} | {g} x the {x['statistic']} | {x['url']} | "
                     f"{x['page_updated']} | {x['read']} |")
    if p["cross_check"]:
        lines += ["", "Cross-check, a second tracker:", "",
                  f"| GPU | {g}-GPU node-hour, on-demand | {g}-GPU node-hour, spot | Statistic | Source | Page updated | "
                  "Read |", "|---|---:|---:|---|---|---|---|"]
        lines += [f"| {x['gpu']} | {money(x['on_demand'] * g)} | {money(x['spot'] * g)} | {g} x the {x['statistic']} | "
                  f"{x['url']} | {x['page_updated']} | {x['read']} |" for x in p["cross_check"]]
    lines += ["", f"Node-hour = {g} x the per-GPU-hour price in the inputs file (data_capacity_inputs.json)."]
    r = p["rates"]
    lines += ["", "### Cost per million tokens (dry run 2 shape, not the production model)", "",
              "| GPU | Price | " + " | ".join(f"Per million {name}" for _, name in RATES) + " |",
              "|---|---|" + "---:|" * len(RATES)]
    for x in p["cost"]:
        cells = [(f"**{money(x['per_million'][k])}**" if k == PRIMARY else money(x["per_million"][k])) for k, _ in RATES]
        lines.append(f"| {x['gpu']} | {kind_name(x['kind'])}, {money(x['node_price'])}/node-h | " + " | ".join(cells) + " |")
    lines += ["", f"Cost per million tokens = price per node-hour x 1,000,000 / (tokens per second per node x 3,600). "
              f"Tokens per second per node = {g} x dry run 2's measured rate on 1 GPU (it ran on 1 GPU, so {g} GPUs are "
              "assumed to scale perfectly): " + "; ".join(f"{name} {r[k]['value']:,.0f}/s per GPU ({r[k]['formula']})"
                                                          for k, name in RATES) + ".",
              f"The bold column is the one to use: real (scored) tokens over the wall clock. Dry run 2's GPU type is not "
              f"named in its record, so both GPUs get the same measured rate; the GPUs differ here only by price.", ""]
    rs = p["restart"]
    lines += ["### What a restart costs", "",
              f"| GPU | Price | {g}-GPU node-hour | Unplanned restart ({rs['unplanned_node_hours']} node-h) | "
              f"Planned stop ({rs['planned_node_hours']} node-h) |", "|---|---|---:|---:|---:|"]
    lines += [f"| {x['gpu']} | {kind_name(x['kind'])} | {money(x['node_hour'])} | {money(x['unplanned'])} | "
              f"{money(x['planned'])} |" for x in p["restarts"]]
    lines += ["", f"Restart cost = node-hours x price per {g}-GPU node-hour. Node-hours: {rs['source']}.", "",
              "### When spot stops being cheaper", "",
              "| GPU | Spot / on-demand | Break-even unplanned restarts per clock hour | Break-even planned stops per clock hour |",
              "|---|---:|---:|---:|"]
    lines += [f"| {x['gpu']} | {x['ratio']:.0%} | {x['unplanned_per_h']:,.1f} | {x['planned_per_h']:,.1f} |"
              for x in p["breakeven"]]
    lines += ["", "Break-even restarts per clock hour = (1 - spot price / on-demand price) / node-hours per restart: "
              "below it, spot plus its restarts costs less per useful hour than on-demand. (r restarts an hour leave "
              "1 - r x node-hours of useful work, so a useful hour on spot costs spot / (1 - r x node-hours).) "
              "Calendar time lost waiting for a spot node is not in node-hours.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_capacity_inputs.json"),
                    help="the shared inputs file (default: next to this script)")
    ap.add_argument("--json", default=None, help="also write the numbers as JSON here")
    a = ap.parse_args(argv)
    inp = json.load(open(a.inputs, encoding="utf-8"))
    base = str(shard_storage.REPO)  # relative dry run paths are from the repository root; absolute ones stay as they are
    with open(os.path.join(base, inp["dry_run"]["metrics"]), encoding="utf-8") as f:
        metrics = [json.loads(line) for line in f if line.strip()]
    wall = json.load(open(os.path.join(base, inp["dry_run"]["summary"]), encoding="utf-8"))["wall_seconds"]
    p = plan(inp, shard_storage.dryrun_rates(metrics, wall))
    print(report(p))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(p, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
