"""finish_plan.py - how much DISK finishing needs (review 92ed8006 7A).

finish_data_a.py hashes and cross-checks a LOCAL copy of one pack's winning objects, so the pack must fit on a disk at once; the per-worker scratch of the fleet says nothing about it. This
tool sizes the finish disk from the run manifest BEFORE acquisition starts; packs finish one after another on the same disk (a pack's scratch is deleted only after `finish_fetch.py accept` wrote
its ACCEPTED.json and catalog).

  finish_plan.py --manifest M [--region east] [--bytes-per-token 4] [--overhead 1.25] [--margin 1.1] [--measured winning_plan.json ...]

winning bytes of a pack = the ESTIMATE (target tokens x bytes per token x overhead: uint32 ids + document index + manifests) until the pack is finished; the bytes MEASURED in its winning_plan.json then REPLACE the estimate. Everything printed from an estimate says "estimate". Nothing here launches anything.
"""
import argparse
import json
import math
import sys
from pathlib import Path


def sizes(manifest, bytes_per_token=4.0, overhead=1.25, measured=None):
    """Three numbers per pack, never mixed: `selected` (the planning cap: target tokens x bytes per token x overhead = the forecast of what this run keeps), `upper` (the whole estimated supply, a
    conservative ceiling) and `measured` (exact bytes from a winner inventory). `bytes` is measured when there is one, else the selected forecast. Decimal GB (1e9 bytes) throughout."""
    out = {}
    for pack, p in manifest["packs"].items():
        tgt, sup = p.get("target_p1536_tokens_b"), p.get("estimated_supply_p1536_tokens_b")
        sel = None if tgt is None else int(tgt * 1e9 * bytes_per_token * overhead)
        upper = None if (sup is None and tgt is None) else int(max(x for x in (sup, tgt) if x is not None) * 1e9 * bytes_per_token * overhead)
        got = (measured or {}).get(pack)
        if got is not None and (not isinstance(got, int) or isinstance(got, bool) or got <= 0):
            raise ValueError(f"{pack}: a measured size must be a positive integer, got {got!r}")
        out[pack] = {"region": p["region"], "class": p["class"], "selected_bytes": sel, "upper_bytes": upper, "measured_bytes": got, "bytes": got if got is not None else sel,
                     "basis": "measured" if got is not None else "selected-forecast"}
    return out


def plan(manifest, region=None, bytes_per_token=4.0, overhead=1.25, margin=1.1, measured=None):
    s = {k: v for k, v in sizes(manifest, bytes_per_token, overhead, measured).items() if region in (None, v["region"])}
    unknown = sorted(k for k, v in s.items() if v["bytes"] is None)
    sized = {k: v for k, v in s.items() if v["bytes"] is not None}
    biggest = max(sized.items(), key=lambda kv: kv[1]["bytes"]) if sized else (None, {"bytes": 0})
    upper_big = max((v["upper_bytes"] if v["measured_bytes"] is None else v["measured_bytes"] for v in sized.values()), default=0)
    disk_gb = math.ceil(round(biggest[1]["bytes"] * margin / 1e9, 3)) if sized else None
    upper_gb = math.ceil(round(upper_big * margin / 1e9, 3)) if sized else None
    total = sum(v["bytes"] for v in sized.values())
    total_upper = sum((v["upper_bytes"] if v["measured_bytes"] is None else v["measured_bytes"]) for v in sized.values())
    res = {"region": region or "all", "packs": len(s), "packs_without_a_size": unknown, "largest_pack": biggest[0], "largest_pack_bytes": biggest[1]["bytes"], "finish_disk_gb": disk_gb,
           "finish_disk_gb_upper": upper_gb, "total_bytes_to_finish": total, "total_bytes_upper": total_upper, "packs_measured": sum(1 for v in sized.values() if v["basis"] == "measured"),
           "basis": "selected-forecast" if any(v["basis"] != "measured" for v in sized.values()) else "measured", "unit": "GB = 1e9 bytes", "sequential": True, "per_pack": s}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--region", choices=["east", "west"])
    ap.add_argument("--bytes-per-token", type=float, default=4.0)
    ap.add_argument("--overhead", type=float, default=1.25)
    ap.add_argument("--margin", type=float, default=1.1)
    ap.add_argument("--measured", nargs="*", default=[], help="winning_plan.json files of finished packs (pack = the file's parent folder name)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    m = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    measured = {}
    for f in a.measured:
        wp = json.loads(Path(f).read_text(encoding="utf-8"))
        measured[Path(f).resolve().parent.name] = sum(o["bytes"] for o in wp["objects"])
    res = plan(m, a.region, a.bytes_per_token, a.overhead, a.margin, measured)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"FINISH {res['region']}: {res['packs']} packs, largest {res['largest_pack']} {res['largest_pack_bytes'] / 1e12:.2f} TB ({res['basis']}), finish disk {res['finish_disk_gb']} GB "
          f"(upper bound {res['finish_disk_gb_upper']} GB), {res['total_bytes_to_finish'] / 1e12:.1f} TB selected ({res['total_bytes_upper'] / 1e12:.1f} TB upper) to finish in sequence"
          + (f"; {len(res['packs_without_a_size'])} pack(s) WITHOUT a size, not in these figures: {', '.join(res['packs_without_a_size'][:5])}" if res["packs_without_a_size"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
