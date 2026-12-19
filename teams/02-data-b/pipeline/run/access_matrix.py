"""The access plan (review 92ed8006): which principal must read which pinned revision, and where it must write, before paid fan-out. It is a PLAN: every row is UNVERIFIED until the access
phase has run under the real worker principal (access_check.py). It makes no request.

  access_matrix.py build --manifest M --east control-east.tgz --west control-west.tgz --supply DIR --out access_required.csv

One row per (pack, source repository and revision, account profile, role) for the region the pack is assigned to. East packs may run under the lab and the trohan profile, west packs under the
trohan profile only. A pack whose files carry no hub id or revision pin, or whose source host is not the Hub, is listed with `pin` = MISSING and fails the build.
"""
import argparse
import csv
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

ROLES = {"lab": "era-v5-data-worker", "trohan": "T-EC2S3FullAccess"}
PROFILES = {"east": ("lab", "trohan"), "west": ("trohan",)}
FIELDS = ["pack", "region", "profile", "role", "store_class", "gated", "hub", "revision", "selected_urls", "probe_url", "queue_sha256", "status"]


def build(manifest, queues, sources):
    """queues: {pack: iterable of queue rows}; sources: {pack: [source csv rows]}. Returns (rows, problems)."""
    rows, problems = [], []
    for pack, p in sorted(manifest["packs"].items()):
        by_url = {r["url"]: r for r in sources.get(pack, [])}
        groups = defaultdict(set)
        for q in queues.get(pack, []):
            for f in q.get("files") or []:
                r = by_url.get(f.get("url"))
                if r is None:
                    problems.append(f"{pack}: queued file {str(f.get('url'))[:80]} is not in the source catalog")
                    continue
                groups[(r.get("hub_id"), r.get("revision"))].add(f["url"])
        if not groups:                                         # a logical text stream: its constituents come from the source list, in order
            for r in sources.get(pack, []):
                groups[(r.get("hub_id"), r.get("revision"))].add(r["url"])
        for (hub, rev), urls in sorted(groups.items(), key=lambda kv: str(kv[0])):
            if not hub or not rev or len(str(rev)) < 7 or not all(str(u).startswith("https://huggingface.co/") for u in urls):
                problems.append(f"{pack}: unpinned or non-Hub source ({hub!r}, {rev!r})")
            for prof in PROFILES[p["region"]]:
                rows.append({"pack": pack, "region": p["region"], "profile": prof, "role": ROLES[prof], "store_class": p["class"], "gated": bool(p.get("gated")), "hub": hub, "revision": rev,
                             "selected_urls": len(urls), "probe_url": next((u for u in sorted(urls) if "#" in u), sorted(urls)[0]),   # a url that needs quoting is probed when the pack has one (#2311)
                              "queue_sha256": p["queue_sha256"], "status": "UNVERIFIED"})
    return rows, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--east", required=True)
    ap.add_argument("--west", required=True)
    ap.add_argument("--supply", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    m = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    sources = defaultdict(list)
    for f in sorted(Path(a.supply).glob("source_list_v1_files*.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8", newline="")):
            if r["pack_id"] in m["packs"]:
                sources[r["pack_id"]].append(r)
    queues = {}
    for reg, path in (("east", a.east), ("west", a.west)):
        with tarfile.open(path) as z:
            for k, p in m["packs"].items():
                if p["region"] == reg:
                    queues[k] = [json.loads(l) for l in z.extractfile(f"control/{k}/queue.jsonl") if l.strip()]
    rows, problems = build(m, queues, sources)
    if problems:
        print("ACCESS_PLAN_REFUSED " + "; ".join(problems[:8]))
        return 1
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows, {sum(1 for r in rows if r['gated'])} gated, {len({r['pack'] for r in rows if r['gated']})} gated packs; every row UNVERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
