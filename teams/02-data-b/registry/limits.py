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


def cut_rows(rows, registry_csv):
    """Cut file-list rows (dicts with pack_id and bytes, in list order). Files are taken in order until adding the next
    one would pass the ceiling of its PILOT dataset (the sum is shared by the dataset's packs). CORE is not cut.
    Returns (kept rows, report {pack: {"files", "bytes", "ceiling"}})."""
    packs = list(dict.fromkeys(r["pack_id"] for r in rows))
    ceil = registry_limits(registry_csv, packs)
    ds = dataset_of(registry_csv, packs)
    used, full, kept = {}, set(), []
    report = {p: {"files": 0, "bytes": 0, "ceiling": ceil[p]} for p in packs}
    for r in rows:
        p, n = r["pack_id"], int(r["bytes"])
        if ceil[p] is not None:
            d = ds[p]
            if d in full or used.get(d, 0) + n > ceil[p]:
                full.add(d)   # the cut is a prefix of the list: nothing after the first file that does not fit
                continue
            used[d] = used.get(d, 0) + n
        kept.append(r)
        report[p]["files"] += 1
        report[p]["bytes"] += n
    return kept, report
