"""Split the sealed queues between the two regions: east (us-east-1 store) and west (us-west-2 store).
usage: python3 -I split_control.py CONTROL_DIR CAPS_CSV OUT_DIR [--west-share 0.315] [--by-work] [--pin SPLIT.csv]
CONTROL_DIR holds <pack>/queue.jsonl (+ admission, verify sample) and PACKS.txt. Writes OUT_DIR/control-east.tgz and control-west.tgz (each with its own PACKS.txt and PILOT_PACKS.txt, the
queues of its packs only) and OUT_DIR/SPLIT.csv. West share = west capacity / all capacity (for example 1 of 3 capacity units = 0.33).

Default (the 15 Dec rule): packs are assigned largest first to the region furthest below its share of the capped p1536 tokens (cap_tokens_b of the caps file).
--by-work (review a91c74fc FL-003): the weight of a pack is its expected WORK proxy from its own sealed admission: the selected source bytes plus 64 MB per part (per-part fetch, publish and
  read-back), not its nominal tokens. It is a proxy: no decode, clean or tokenise time was measured, and the report says so.
--pin SPLIT.csv: a pack whose class is tsai-only keeps the region the earlier split gave it (private data is never moved across stores as a side effect of balancing).
"""
import csv
import json
import pathlib
import shutil
import sys
import tarfile

PART_OVERHEAD_BYTES = 64 << 20


def work_of(ctl, pack):
    adm = json.loads((ctl / pack / "queue.jsonl.admission.json").read_text())
    mat = ((adm.get("inputs") or {}).get("materialization") or {}).get(pack) or {}
    if not mat.get("selected_bytes"):
        raise SystemExit(f"{pack}: no materialization record in its admission: --by-work cannot weigh it")
    parts = sum(1 for _ in open(ctl / pack / "queue.jsonl"))
    return float(mat.get("selected_bytes") or 0) + parts * PART_OVERHEAD_BYTES


def worker_class(ctl, pack):
    with open(ctl / pack / "queue.jsonl") as f:
        return json.loads(f.readline()).get("worker", "shared")


def assign(packs, weight, share, pinned=None, is_private=lambda p: False):
    tot = {"east": 0.0, "west": 0.0}
    want = {"east": 1 - share, "west": share}
    where = dict(pinned or {})
    for p in where:
        tot[where[p]] += weight.get(p, 0)
    for p in sorted((q for q in packs if q not in where), key=lambda q: (-weight.get(q, 0), q)):
        s = sum(tot.values()) or 1.0
        r = max(tot, key=lambda k: (want[k] - tot[k] / s, k == "east")) if sum(tot.values()) else "east"
        where[p] = r
        tot[r] += weight.get(p, 0)
    return where, tot


def main(argv):
    pos = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] not in ("--west-share", "--pin"))]
    ctl, caps, out = map(pathlib.Path, pos[:3])
    share = float(argv[argv.index("--west-share") + 1]) if "--west-share" in argv else 0.315
    by_work = "--by-work" in argv
    cap = {r["pack_id"]: float(r["cap_tokens_b"] or 0) for r in csv.DictReader(open(caps, encoding="utf-8"))}
    packs = [p.strip() for p in open(ctl / "PACKS.txt") if p.strip()]
    weight = {p: work_of(ctl, p) for p in packs} if by_work else {p: cap.get(p, 0) for p in packs}
    pinned = {}
    if "--pin" in argv:
        old = {r["pack"]: r["region"] for r in csv.DictReader(open(argv[argv.index("--pin") + 1]))}
        pinned = {p: old[p] for p in packs if p in old and worker_class(ctl, p) == "tsai-only"}
    where, tot = assign(packs, weight, share, pinned)
    out.mkdir(parents=True, exist_ok=True)
    for r in ("east", "west"):
        d = out / f"stage_{r}" / "control"
        shutil.rmtree(d.parent, ignore_errors=True)
        d.mkdir(parents=True)
        mine = [p for p in sorted(packs) if where[p] == r]
        for p in mine:
            shutil.copytree(ctl / p, d / p)
        (d / "PACKS.txt").write_text("".join(p + "\n" for p in mine))
        (d / "PILOT_PACKS.txt").write_text("")
        with tarfile.open(out / f"control-{r}.tgz", "w:gz") as t:
            t.add(d, arcname="control")
        print(r, len(mine), "packs", round(tot[r] / (1e12 if by_work else 1), 3), "TB of work proxy" if by_work else "B tokens", f"({tot[r] / (sum(tot.values()) or 1):.1%})")
    with open(out / "SPLIT.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pack", "region", "cap_tokens_b", "work_bytes_proxy"])
        for p in sorted(packs, key=lambda q: (-weight.get(q, 0), q)):
            w.writerow([p, where[p], cap.get(p, 0), int(weight[p]) if by_work else ""])


if __name__ == "__main__":
    main(sys.argv[1:])
