"""Pilot ceilings at queue time (PK-009).

registry_limits(registry_csv, pack_ids) gives, for each pack, the byte ceiling of the PILOT dataset that owns it
(the registry `packs` column maps pack to dataset) and None for a CORE pack. A pack whose dataset is not READY
(HELD_NO_ROUTE, INACTIVE, NOT_FOR_TRAINING), a pack that is not in the registry, and a dataset that is neither
PILOT nor CORE are refused with PackRefused. A ceiling belongs to the dataset: the packs of one dataset share it.
"""
import csv


class PackRefused(ValueError):
    pass


def _rows(registry_csv):
    with open(registry_csv, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _owners(registry_csv):
    """{pack: registry row} for every pack named in a `packs` cell (separated by ;)."""
    out = {}
    for r in _rows(registry_csv):
        for p in (x.strip() for x in (r.get("packs") or "").split(";")):
            if p:
                out[p] = r
    return out


def registry_limits(registry_csv, pack_ids):
    """{pack: byte ceiling (int) for a PILOT dataset, None for CORE}; raises PackRefused for a pack that may not be queued."""
    owners = _owners(registry_csv)
    out = {}
    for p in pack_ids:
        r = owners.get(p)
        if r is None:
            raise PackRefused(f"pack {p} is not in the registry {registry_csv}")
        if (r.get("active") or "").strip().lower() != "yes":
            raise PackRefused(f"pack {p} is refused: dataset {r['dataset_id']} has active={r.get('active')!r}")
        if r["status"] != "READY":
            raise PackRefused(f"pack {p} is refused: dataset {r['dataset_id']} has registry status {r['status']}, not READY"
                              + (f" ({r['blockers']})" if r.get("blockers") else ""))
        if r["decision"] == "CORE":
            out[p] = None
        elif r["decision"] == "PILOT":
            c = (r.get("pilot_ceiling_bytes") or "").strip()
            if not c.isdigit():
                raise PackRefused(f"pack {p} is refused: PILOT dataset {r['dataset_id']} has no byte ceiling")
            out[p] = int(c)
        else:
            raise PackRefused(f"pack {p} is refused: dataset {r['dataset_id']} has decision {r['decision']}, not PILOT or CORE")
    return out


def dataset_of(registry_csv, pack_ids):
    """{pack: dataset_id}."""
    owners = _owners(registry_csv)
    return {p: owners[p]["dataset_id"] for p in pack_ids}


def cut_rows(rows, registry_csv, pilot_ledger=None):
    """Cut file-list rows (dicts with pack_id and bytes, in list order). A PILOT dataset's files are reserved in the durable
    pilot ledger (pilot_ledger.py, V2-PK-006) in list order until its byte ceiling: the ledger is shared by every queue
    build, a file already reserved costs nothing again, and a PILOT pack with no `pilot_ledger` is refused. A PILOT dataset
    whose first file does not fit gives no data, which is refused (PackRefused) instead of an empty queue. CORE is not cut.
    Returns (kept rows, report {pack: {"files", "bytes", "ceiling"}})."""
    import pilot_ledger as pl
    packs = list(dict.fromkeys(r["pack_id"] for r in rows))
    ceil = registry_limits(registry_csv, packs)
    ds = dataset_of(registry_csv, packs)
    keep = set()
    for d in dict.fromkeys(ds[p] for p in packs if ceil[p] is not None):
        mine = [r for r in rows if ds[r["pack_id"]] == d]
        if pilot_ledger is None:
            raise PackRefused(f"dataset {d} is a PILOT: give a durable pilot ledger (--pilot-ledger) so its ceiling is shared by every queue build")
        got = pl.reserve(pilot_ledger, d, ceil[mine[0]["pack_id"]], mine)
        if mine and not got:
            raise PackRefused(f"pilot {d}: its first file ({mine[0]['path']}, {int(mine[0]['bytes']):,} bytes) does not fit the byte "
                              f"ceiling {ceil[mine[0]['pack_id']]:,} or the ceiling is used up: no pilot data (split the file into "
                              "pieces with a source list of pieces, or raise the ceiling in the registry as an explicit decision)")
        keep.update(id(r) for r in got)
    kept = [r for r in rows if ceil[r["pack_id"]] is None or id(r) in keep]
    report = {p: {"files": 0, "bytes": 0, "ceiling": ceil[p]} for p in packs}
    for r in kept:
        report[r["pack_id"]]["files"] += 1
        report[r["pack_id"]]["bytes"] += int(r["bytes"])
    return kept, report


# review c3c7b77c A4: packs whose files are grouped by directory (by capability, difficulty, record type or source shard) are cut by STRATA, not by list order: a byte-weighted quota per
# directory, files inside a directory in a stable hash order. The seed is recorded in the sealed admission. Other packs keep list order (their lists carry no grouping by directory).
STRATIFIED_PACKS = ("en-dclm", "en-finephrase", "code-ifm-code-reasoning", "en-dolma3-longmino-pool", "en-fineweb-edu", "en-nemotron-spec-v1-2")   # the last two: one folder per crawl / per subject, sorted by date or name, so list order keeps only the first folders (Data B review)
STRATA_SEED = "era-v5-strata-1"


def stratified_take(mine, limit):
    """(files taken, strata report): quota_s = limit x bytes_s / total bytes; in each stratum files in sha256(seed:path) order until its quota is reached (the crossing file kept whole)."""
    import hashlib
    strata = {}
    for r in mine:
        strata.setdefault(r["path"].rsplit("/", 1)[0] if "/" in r["path"] else "", []).append(r)
    total = sum(int(r["bytes"]) for r in mine)
    if total <= 0:
        raise PackRefused("a stratified pack whose files hold no bytes cannot be cut by strata")
    take, rep = [], {}
    for d in sorted(strata):
        rs = sorted(strata[d], key=lambda r: hashlib.sha256(f"{STRATA_SEED}:{r['path']}".encode()).hexdigest())
        sb = sum(int(r["bytes"]) for r in rs)
        quota, got, n = limit * sb / total, 0, 0
        for r in rs:
            if got >= quota:
                break
            take.append(r)
            got += int(r["bytes"])
            n += 1
        rep[d] = {"files": len(rs), "bytes": sb, "selected_files": n, "selected_bytes": got}
    return take, rep


def materialize_rows(rows, caps_csv, max_overshoot_fraction=0.25):
    """ROOT-001: a finite, deterministic file selection per pack, from the caps file. The caps file states, per pack, its supply and its cap in the same planning unit
    (billions of p1536 tokens). The fraction of the pack that may be materialized is min(1, cap_tokens_b / supply_tokens_b). Files are taken in list order until their
    stored bytes reach that fraction of the pack's stored bytes; the file that crosses the limit is kept whole (the unit of selection is a file; overshoot is at most
    its size, and it is recorded). A pack whose cap is positive but whose supply is missing or zero cannot be bounded and is refused. The sum of overshoots over all
    packs may not pass `max_overshoot_fraction` of the sum of limits (an impossible minimum unit is refused, not admitted).
    Returns (kept rows, report {pack: {...}}). The report goes into the sealed admission manifest."""
    lanes = {r["pack_id"]: r for r in csv.DictReader(open(caps_csv, encoding="utf-8", newline=""))}
    packs = list(dict.fromkeys(r["pack_id"] for r in rows))
    kept, report = [], {}
    tot_limit = tot_over = 0
    for p in packs:
        mine = [r for r in rows if r["pack_id"] == p]
        lane = lanes.get(p)
        if lane is None:
            raise PackRefused(f"pack {p}: no row in the caps file {caps_csv}: its materialization cannot be bounded")
        try:
            cap, supply = float(lane["cap_tokens_b"]), float(lane.get("supply_tokens_b") or 0)
        except (KeyError, ValueError):
            raise PackRefused(f"pack {p}: cap_tokens_b or supply_tokens_b is not a number in the caps file") from None
        import math
        if not (math.isfinite(cap) and math.isfinite(supply)):
            raise PackRefused(f"pack {p}: cap_tokens_b {cap} and supply_tokens_b {supply} must both be finite numbers (inf or nan would read the whole pack or nothing)")
        if cap <= 0:
            raise PackRefused(f"pack {p}: cap_tokens_b is {cap}: nothing may be materialized")
        if supply <= 0:
            raise PackRefused(f"pack {p}: cap_tokens_b {cap} but supply_tokens_b is missing or zero: the cap cannot be turned into a selection")
        fraction = min(1.0, cap / supply)
        total = sum(int(r["bytes"]) for r in mine)
        limit = int(-(-total * fraction // 1)) if fraction < 1 else total
        take, got, strata = [], 0, None
        if fraction < 1 and p in STRATIFIED_PACKS:
            take, strata = stratified_take(mine, limit)
            got = sum(int(r["bytes"]) for r in take)
        else:
            for r in mine:
                if fraction < 1 and got >= limit:
                    break
                take.append(r)
                got += int(r["bytes"])
        over = max(0, got - limit)
        kept.extend(take)
        report[p] = {"unit": "stored source bytes; the cap and supply are billions of p1536 tokens", "cap_tokens_b": cap, "supply_tokens_b": supply, "fraction": round(fraction, 9),
                     "supply_files": len(mine), "supply_bytes": total, "limit_bytes": limit, "selected_files": len(take), "selected_bytes": got, "overshoot_bytes": over,
                     "selection": "list order until the limit; the crossing file is kept whole" if strata is None else
                     f"stratified by directory: byte-weighted quotas, stable hash order (seed {STRATA_SEED}); the crossing file of each stratum is kept whole"}
        if strata is not None:
            report[p]["strata"] = strata
        tot_limit += limit if fraction < 1 else 0
        tot_over += over
    if tot_limit and tot_over > max_overshoot_fraction * tot_limit:
        raise PackRefused(f"materialization overshoot {tot_over:,} bytes is over {max_overshoot_fraction:.0%} of the {tot_limit:,} bytes of limits: the files are too large for the caps (split them into pieces first)")
    rows_kept = set(map(id, kept))
    return [r for r in rows if id(r) in rows_kept], report
