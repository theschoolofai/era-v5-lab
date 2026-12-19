"""catalog.py - ONE reader of the source catalog for supply, admission and the run manifest (review c3c7b77c A).

The catalog is every `source_list_v1_files*.csv` of the supply folder, in file-name order and original row order. A pack's files may sit in SEVERAL of those lists (en-dclm in 5, en-finephrase in 3,
the two Dolma sets in 6 and 4). The queue builder used to take the first list that mentioned the pack (`grep -l -m1 ... | head -1`) and sealed a selection over that part of the pack only; the
manifest then agreed with its own incomplete record.

  catalog.py resolve --pack P --supply DIR --workdir W     prints the source-list path the builder must use. One list holds the pack: that list itself. Several: W/pack_source_list.csv
                                                           (the pack's rows from every list, in catalog order) and W/pack_source_list.csv.catalog.json (every list path, its sha256, rows and
                                                           bytes, the row digest and the totals). `pack_source_list.csv` does not match the `source_list_v1_files*.csv` glob on purpose.
  catalog.py totals --pack P --supply DIR                  prints the totals of the pack across the whole catalog (json)
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

GLOB = "source_list_v1_files*.csv"


class CatalogRefused(ValueError):
    pass


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def list_paths(supply):
    return sorted(Path(supply).glob(GLOB))


def pack_catalog(pack, supply):
    """(rows, report): the pack's rows from every list, and the report that goes into the sealed admission. Refuses a repeated source path with different bytes or sha256."""
    rows, lists, head = [], [], None
    seen = {}
    for p in list_paths(supply):
        with open(p, encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f)
            mine = [r for r in rd if r["pack_id"] == pack]
            if not mine:
                continue
            head = head or rd.fieldnames
            if rd.fieldnames != head:
                raise CatalogRefused(f"{p.name}: its columns differ from the other lists of {pack}")
        for r in mine:
            key = (r.get("hub_id"), r.get("revision"), r["path"])
            prev = seen.get(key)
            if prev is not None:
                if (prev["bytes"], prev["sha256"]) != (r["bytes"], r["sha256"]):
                    raise CatalogRefused(f"{pack}: {r['path']} is listed twice with different bytes or sha256 ({p.name})")
                raise CatalogRefused(f"{pack}: {r['path']} is listed twice ({p.name}): a file may be in the catalog once")
            seen[key] = r
        rows += mine
        lists.append({"file": p.name, "sha256": sha256_file(p), "rows": len(mine), "bytes": sum(int(r["bytes"] or 0) for r in mine)})
    if not rows:
        raise CatalogRefused(f"{pack}: in no source list of {supply}")
    revs = {(r.get("hub_id"), r.get("revision")) for r in rows}
    if len(revs) > 1 and pack not in ("code-stack-v3",):
        raise CatalogRefused(f"{pack}: files of {len(revs)} different source revisions in one pack: {sorted(map(str, revs))[:3]}")
    digest = hashlib.sha256("".join(f"{r['path']}\t{r['bytes']}\t{r['sha256']}\n" for r in rows).encode()).hexdigest()
    return head, rows, {"pack": pack, "lists": lists, "rows": len(rows), "bytes": sum(int(r["bytes"] or 0) for r in rows), "row_digest": digest}


def resolve(pack, supply, workdir):
    head, rows, report = pack_catalog(pack, supply)
    if len(report["lists"]) == 1:
        return str(Path(supply) / report["lists"][0]["file"]), report
    w = Path(workdir)
    w.mkdir(parents=True, exist_ok=True)
    out = w / "pack_source_list.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=head)
        wr.writeheader()
        wr.writerows(rows)
    Path(str(out) + ".catalog.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return str(out), report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["resolve", "totals"])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--supply", required=True)
    ap.add_argument("--workdir")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "totals":
            print(json.dumps(pack_catalog(a.pack, a.supply)[2], indent=1))
            return 0
        path, _ = resolve(a.pack, a.supply, a.workdir or ".")
        print(path)
        return 0
    except CatalogRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
