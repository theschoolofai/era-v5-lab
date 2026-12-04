"""TSAI closure list for 02 Data B, item 2 (Fri 4 Dec 19:20 IST): "Per-source caps for the first 1T tokens, added to
the source list for every lane (tokens or bytes per source)."

Reads the merged source list (`source_list_v1.csv`), the lane shares of the first 1T (`lane_shares_1t_v1.csv`), Data
B's per-language Indic split (`../mix/indic_share_v2.csv`) and Team 1's token counts (`../../01-data-a/supply/
dataset_list.csv`, `new_sources_preliminary.csv`). Writes `source_list_v1_caps_1t.csv`: one row per row of the source
list, in the same order, keyed by `pack_id`. Prints the tables of `caps_1t_v1.md`. Nothing is downloaded.

1. Group. An Indic source belongs to its language, and the language gets its `indic_share_v2.csv` share of the 8%.
   Code-adjacent belongs to the code group. Every other lane is its own group with its share from the lane file.
2. Demand. Inside a group, a queued source gets the group's tokens times its share of the group's supply. So every
   source in a group is read the same number of times.
3. Cap = min(demand, 3 x supply). TSAI to G6 on 28 Nov: "3 repeats" means the data is read 3 times in total. The
   tokens the cap cuts off are the source's shortfall. They are reported here, not moved to another source; that is
   TSAI's call.
4. Unique tokens to shard = min(cap, supply). Stored GB to read = those tokens / the row's tokens per stored GB.
5. Rows that #1223 proposes or holds are not queued (cap 0): TSAI has not approved their download.

Supply (p1536 tokens) per row, first rule that applies:
  (a) Team 1's `dataset_list.csv`, column `tokens_p1536` (the 38 packs);
  (b) Team 1's `new_sources_preliminary.csv` rows with the same hub_id: their tokens per stored GB x this row's GB;
  (c) the card's token count, when the row has no size (Nemotron-CC; other tokenizer);
  (d) the group's tokens per stored GB over the rows of (a) and (b), x this row's GB (an estimate, marked).
"""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parent.parent
TOTAL_B = 1000.0  # the first 1T tokens, in billions
MAX_READS = 3  # TSAI to G6, 28 Nov: "3 repeats" = read 3 times in total
GROUP_OF_LANE = {"code-adjacent": "code"}
NOT_QUEUED = ("proposed", "on hold")  # #1223 rows: download not approved
OUT_FIELDS = ["lane", "pack_id", "status", "worker", "queued", "group", "group_share_pct", "supply_tokens_b",
              "supply_basis", "tokens_per_gb", "demand_tokens_b", "cap_tokens_b", "reads_in_first_1t",
              "unique_tokens_to_shard_b", "share_of_source_pct", "stored_gb_to_read", "shortfall_tokens_b", "note"]
INPUTS = {
    "source list": HERE / "source_list_v1.csv",
    "lane shares": HERE / "lane_shares_1t_v1.csv",
    "Indic split": HERE.parent / "mix" / "indic_share_v2.csv",
    "Team 1 dataset list": TEAMS / "01-data-a" / "supply" / "dataset_list.csv",
    "Team 1 new sources": TEAMS / "01-data-a" / "supply" / "new_sources_preliminary.csv",
}


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    s = (s or "").replace(",", "").strip()
    return float(s) if s else 0.0


def card_b(s):
    """'4.4T' -> 4400.0, '133B (...)' -> 133.0; 0.0 if no count."""
    m = re.match(r"\s*([\d.]+)\s*([TB])", s or "")
    return float(m.group(1)) * (1000.0 if m.group(2) == "T" else 1.0) if m else 0.0


def group_of(row):
    lane = row["lane"]
    if lane == "indic":
        return "indic:" + row["pack_id"].split("-")[1]
    return GROUP_OF_LANE.get(lane, lane)


def lane_of_group(group):
    return group.split(":")[0]


def queued(row):
    return not row["status"].startswith(NOT_QUEUED)


def supply(rows, t1_list, t1_new):
    """{pack_id: (tokens_b, basis, tokens_per_gb or None)} for the queued rows."""
    t1 = {r["pack_id"]: r for r in t1_list}
    new = {}
    for r in t1_new:
        if num(r["tokens_p1536_B"]) and num(r["stored_size_GB"]):
            new.setdefault(r["hub_id"], []).append(r)
    out, todo = {}, []
    for r in rows:
        if not queued(r):
            continue
        pid, gb = r["pack_id"], num(r["size_gb"])
        t = t1.get(pid)
        if t and num(t["tokens_p1536"]):
            tok = num(t["tokens_p1536"]) / 1e9
            out[pid] = (tok, "(a) Team 1 dataset_list.csv tokens_p1536", tok / gb if gb else None)
        elif r["hub_id"] in new and gb:
            rate = sum(num(x["tokens_p1536_B"]) for x in new[r["hub_id"]]) / sum(
                num(x["stored_size_GB"]) for x in new[r["hub_id"]])
            out[pid] = (rate * gb, f"(b) Team 1 new_sources_preliminary.csv {r['hub_id']}: {rate:.3f} B/GB x {gb:.3f} GB",
                        rate)
        elif not gb and t and card_b(t["tokens_card"]):
            out[pid] = (card_b(t["tokens_card"]), f"(c) card count {t['tokens_card']}, not p1536 (Team 1: "
                                                  f"{t['card_tokenizer']}); size not read", None)
        else:
            todo.append(r)
    sums = {}
    for r in rows:
        if r["pack_id"] in out and out[r["pack_id"]][2] is not None:
            g = lane_of_group(group_of(r))
            tok, gb = sums.get(g, (0.0, 0.0))
            sums[g] = (tok + out[r["pack_id"]][0], gb + num(r["size_gb"]))
    for r in todo:
        g, gb = lane_of_group(group_of(r)), num(r["size_gb"])
        if g not in sums or not gb:
            raise SystemExit(f"{r['pack_id']}: no token count, no size and no {g} rate")
        rate = sums[g][0] / sums[g][1]
        out[r["pack_id"]] = (rate * gb, f"(d) estimate: {g} rate {rate:.3f} B/GB over (a)+(b) rows x {gb:.3f} GB", rate)
    return out


def group_shares(lane_rows, indic_rows):
    """{group: (share_pct, basis)}; the Indic languages must add up to the indic lane's share."""
    lanes = {r["lane"]: num(r["share_pct"]) for r in lane_rows}
    if abs(sum(lanes.values()) - 100.0) > 1e-6:
        raise SystemExit(f"lane shares add up to {sum(lanes.values())}, not 100")
    out = {lane: (pct, f"lane_shares_1t_v1.csv: {lane}") for lane, pct in lanes.items() if lane != "indic"}
    langs = {r["lang"]: num(r["share_of_batch_pct"]) for r in indic_rows}
    if abs(sum(langs.values()) - lanes["indic"]) > 1e-6:
        raise SystemExit(f"indic_share_v2.csv adds up to {sum(langs.values())}, the indic lane is {lanes['indic']}")
    for lang, pct in langs.items():
        out["indic:" + lang] = (pct, f"indic_share_v2.csv: {lang}")
    return out


def f3(x):
    return f"{x:.3f}"


def build(rows, shares, sup):
    groups = {}
    for r in rows:
        if queued(r):
            groups.setdefault(group_of(r), []).append(r["pack_id"])
    missing = sorted(set(shares) - set(groups))
    unknown = sorted(set(groups) - set(shares))
    if missing or unknown:
        raise SystemExit(f"groups with a share but no queued source: {missing}; sources with no share: {unknown}")
    out = []
    for r in rows:
        g = group_of(r)
        row = {"lane": r["lane"], "pack_id": r["pack_id"], "status": r["status"], "worker": r["worker"], "group": g}
        if not queued(r):
            out.append(dict(row, queued="no", group_share_pct="", supply_tokens_b="", supply_basis="", tokens_per_gb="",
                            demand_tokens_b=f3(0), cap_tokens_b=f3(0), reads_in_first_1t="",
                            unique_tokens_to_shard_b=f3(0), share_of_source_pct="", stored_gb_to_read=f3(0),
                            shortfall_tokens_b=f3(0), note="not queued: #1223, download not approved by TSAI"))
            continue
        tok, basis, rate = sup[r["pack_id"]]
        pct = shares[g][0]
        group_supply = sum(sup[p][0] for p in groups[g])
        demand = pct / 100 * TOTAL_B * tok / group_supply
        cap = min(demand, MAX_READS * tok)
        unique = min(cap, tok)
        note = f"over {MAX_READS} reads: capped, the rest is the shortfall" if cap < demand else ""
        out.append(dict(row, queued="yes", group_share_pct=f"{pct:.2f}", supply_tokens_b=f3(tok), supply_basis=basis,
                        tokens_per_gb=f3(rate) if rate else "", demand_tokens_b=f3(demand), cap_tokens_b=f3(cap),
                        reads_in_first_1t=f3(cap / tok), unique_tokens_to_shard_b=f3(unique),
                        share_of_source_pct=f"{100 * unique / tok:.2f}",
                        stored_gb_to_read=f3(unique / rate) if rate else "", shortfall_tokens_b=f3(demand - cap),
                        note=note))
    return out


def summary(caps, shares, lane_rows):
    """Markdown tables: per lane, then per Indic language, then the input files' sha256."""
    lines = ["| Lane (group) | Share of first 1T | Status | Demand (B) | Cap (B) | Shortfall (B) | Supply (B) | "
             "Unique to shard (B) | Stored GB to read | Queued sources |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    status = {r["lane"]: r["status"] for r in lane_rows}
    q = [c for c in caps if c["queued"] == "yes"]
    for lane in [r["lane"] for r in lane_rows]:
        cs = [c for c in q if lane_of_group(c["group"]) == lane]
        s = lambda k: sum(num(c[k]) for c in cs)  # noqa: E731
        pct = sum(v[0] for g, v in shares.items() if lane_of_group(g) == lane)
        lines.append(f"| {lane} | {pct:.2f}% | {status[lane]} | {s('demand_tokens_b'):,.1f} | {s('cap_tokens_b'):,.1f} | "
                     f"{s('shortfall_tokens_b'):,.1f} | {s('supply_tokens_b'):,.1f} | {s('unique_tokens_to_shard_b'):,.1f} | "
                     f"{s('stored_gb_to_read'):,.1f} | {len(cs)} |")
    tot = lambda k: sum(num(c[k]) for c in q)  # noqa: E731
    lines.append(f"| **all** | 100.00% | | {tot('demand_tokens_b'):,.1f} | **{tot('cap_tokens_b'):,.1f}** | "
                 f"{tot('shortfall_tokens_b'):,.1f} | {tot('supply_tokens_b'):,.1f} | {tot('unique_tokens_to_shard_b'):,.1f} | "
                 f"{tot('stored_gb_to_read'):,.1f} | {len(q)} (+{len(caps) - len(q)} not queued) |")
    lines += ["", "| Indic language | Share | Demand (B) | Supply (B) | Reads needed | Cap (B) | Shortfall (B) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for g in sorted((g for g in shares if g.startswith("indic:")), key=lambda g: -shares[g][0]):
        cs = [c for c in q if c["group"] == g]
        d, sup, cap = (sum(num(c[k]) for c in cs) for k in ("demand_tokens_b", "supply_tokens_b", "cap_tokens_b"))
        lines.append(f"| {g[6:]} | {shares[g][0]:.2f}% | {d:.2f} | {sup:.2f} | {d / sup:.2f} | {cap:.2f} | {d - cap:.2f} |")
    lines += ["", "| Input | File | sha256 |", "|---|---|---|"]
    for name, path in INPUTS.items():
        lines.append(f"| {name} | `{path.relative_to(TEAMS.parent)}` | `{hashlib.sha256(path.read_bytes()).hexdigest()}` |")
    return "\n".join(lines)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "source_list_v1_caps_1t.csv"))
    args = ap.parse_args(argv)
    rows = read_csv(INPUTS["source list"])
    lane_rows = read_csv(INPUTS["lane shares"])
    shares = group_shares(lane_rows, read_csv(INPUTS["Indic split"]))
    sup = supply(rows, read_csv(INPUTS["Team 1 dataset list"]), read_csv(INPUTS["Team 1 new sources"]))
    caps = build(rows, shares, sup)
    write_csv(args.out, caps)
    print(summary(caps, shares, lane_rows))
    return caps


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
