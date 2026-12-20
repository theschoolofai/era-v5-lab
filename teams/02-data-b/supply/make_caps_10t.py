"""Make the caps file of the 10T plan (TSAI lead, 15 Dec 2026): source_list_v1_caps_10t.csv.
Unit: approximate p1536 tokens (Rohan, 15 Dec: "use approx count measured using p1536"); the same unit as source_list_v1_caps_1t.csv.
Rule: a pack is queued when the registry marks its dataset READY (CORE or PILOT, never EVAL or UTILITY). Its cap is its supply; where a lane's total supply is above
the lane's share of 10T, every pack of the lane is scaled down in proportion to its supply (unique ingestion = the lane's demand). Where it is below, the lane is read
whole and training repeats it (epoch cap enforced at load time). A pack whose supply is blank in the 1T file gets an ESTIMATE: stored bytes of its file list times the
median tokens per byte of the known packs of its lane; the note says so. No PILOT ceiling (Rohan lifted them). Lane shares are those of DATA_PLAN_BY_STAGE (7 Dec).
usage: python3 -I make_caps_10t.py [OUT.csv] [--estimate-fixed-slots]"""
import csv, pathlib, statistics, sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
REG = HERE.parent / "registry" / "source_registry_v1.csv"
SHARE = {"code": 0.498, "code-adjacent": 0.0, "english": 0.245, "math": 0.117, "indic": 0.080, "science": 0.047}   # code-adjacent is inside the code family share
TOTAL_T = 10.0
# Fixed caps, in billions of p1536 tokens, of the slots the TSAI lead sized on 16 Dec 2026 (IFM Code-Reasoning: the D2 code-reasoning slot; the two Dolma 3
# Longmino sets: D3). A pack listed here gets exactly this cap, whatever its supply estimate, and stays outside its lane's scaling: it does not count in the
# lane's supply, so no other pack's cap moves. Every other pack is capped as before.
# (18 Dec, review a91c74fc ROOT-001) With --estimate-fixed-slots (written to a SECOND file, so the sealed queues of every other pack keep the caps file they were built from) a fixed slot is a TARGET, not a supply: its supply is estimated from the stored bytes of its file list times the median tokens per byte of its lane,
# exactly as for any pack with no measured supply, so the materialization fraction min(1, target / estimated supply) is not circular. The caps file keeps the target (cap_tokens_b), the
# independent estimate (supply_tokens_b) and says in `supply_basis` how the supply is known. Where the estimate is below the target the whole pack is read and says so (full_read).
PACK_CAP_B = {"code-ifm-code-reasoning": 180.0, "en-dolma3-longmino-mix": 100.0, "en-dolma3-longmino-pool": 10.0}
GROUP = {"code-adjacent": "code"}


def main(out, estimate_fixed=False):
    caps = list(csv.DictReader(open(HERE / "source_list_v1_caps_1t.csv", encoding="utf-8")))
    cols = list(caps[0]) + (["supply_basis", "full_read"] if estimate_fixed else [])
    ready = set()
    for r in csv.DictReader(open(REG, encoding="utf-8")):
        if r["status"] == "READY" and r["decision"] in ("CORE", "PILOT"):
            ready.update(p for p in r["packs"].split(";") if p)
    nbytes = defaultdict(int)
    for f in HERE.glob("source_list_v1_files*.csv"):
        for x in csv.DictReader(open(f, encoding="utf-8")):
            nbytes[x["pack_id"]] += int(x["bytes"] or 0)
    known = defaultdict(list)
    for c in caps:
        if c["supply_tokens_b"] and nbytes[c["pack_id"]]:
            known[GROUP.get(c["source_lane"], c["source_lane"])].append(float(c["supply_tokens_b"]) * 1e9 / nbytes[c["pack_id"]])
    factor = {k: statistics.median(v) for k, v in known.items()}
    supply, est = {}, {}
    for c in caps:
        lane = GROUP.get(c["source_lane"], c["source_lane"])
        if c["supply_tokens_b"]:
            supply[c["pack_id"]] = float(c["supply_tokens_b"])
        elif nbytes[c["pack_id"]]:
            supply[c["pack_id"]] = nbytes[c["pack_id"]] * factor.get(lane, 0.0) / 1e9; est[c["pack_id"]] = True
        else:
            supply[c["pack_id"]] = 0.0
    lane_supply = defaultdict(float)
    for c in caps:
        if c["pack_id"] in ready and c["pack_id"] not in PACK_CAP_B:
            lane_supply[GROUP.get(c["source_lane"], c["source_lane"])] += supply[c["pack_id"]]
    for c in caps:
        p, lane = c["pack_id"], GROUP.get(c["source_lane"], c["source_lane"])
        fixed = p in PACK_CAP_B
        if fixed and estimate_fixed:
            supply[p] = nbytes[p] * factor.get(lane, 0.0) / 1e9      # independent of the target: stored bytes x the lane's median tokens per byte
            est[p] = True
        elif fixed:
            supply[p] = PACK_CAP_B[p]                                  # the first file: the target stands in for the supply (circular; kept so the existing queues stay valid)
        on = p in ready and supply[p] > 0
        demand_b = SHARE.get(lane, 0.0) * TOTAL_T * 1000
        scale = 1.0 if fixed else (min(1.0, demand_b / lane_supply[lane]) if lane_supply[lane] else 0.0)
        cap = (PACK_CAP_B[p] if fixed else supply[p] * scale) if on else 0.0
        full = on and (supply[p] <= cap if fixed else scale >= 1)
        if estimate_fixed:
            c.update(supply_basis=("estimated: stored bytes x lane median tokens per byte" if est.get(p) else "measured in the 1T source list") if on else "", full_read=("yes" if full else "no") if on else "")
        c.update(queued="yes" if on else "no", supply_tokens_b=f"{supply[p]:.6f}", cap_tokens_b=f"{cap:.6f}", demand_tokens_b=f"{demand_b:.1f}" if on else "",
                 unique_tokens_to_shard_b=f"{min(cap, supply[p]):.6f}", pilot_cap_tokens="", status="corpus v1 (10T)")
        c["note"] = ("10T plan; " + ((f"fixed TARGET of the slot, set by the TSAI lead (outside the lane scaling); supply estimated at {supply[p]:.1f}B, so {'the whole pack is read' if supply[p] <= cap else f'{cap / supply[p]:.1%} of it is selected'}" if estimate_fixed else "fixed cap of the slot, set by the TSAI lead (outside the lane scaling)") if fixed else ("supply ESTIMATED from stored bytes; " if est.get(p) else "") + (f"lane scaled to {scale:.2f} of supply" if on and scale < 1 else "read whole"))) if on \
            else ("not queued: " + ("registry does not mark its dataset READY" if p not in ready else "no supply"))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(caps)
    tot = defaultdict(float)
    for c in caps:
        if c["queued"] == "yes": tot[GROUP.get(c["source_lane"], c["source_lane"])] += float(c["cap_tokens_b"])
    print({k: round(v, 1) for k, v in tot.items()}, "total", round(sum(tot.values()), 1), "B tokens;", sum(c["queued"] == "yes" for c in caps), "packs queued")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    est = "--estimate-fixed-slots" in sys.argv
    main(args[0] if args else str(HERE / ("source_list_v1_caps_10t_fixed_slots_estimated.csv" if est else "source_list_v1_caps_10t.csv")), est)
