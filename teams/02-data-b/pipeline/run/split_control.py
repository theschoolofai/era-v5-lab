"""Split the sealed queues between the two regions (plan 2, 15 Dec 2026): east (us-east-1 store) and west (us-west-2 store).
usage: python3 -I split_control.py CONTROL_DIR CAPS_CSV OUT_DIR [--west-share 0.315]
CONTROL_DIR holds <pack>/queue.jsonl (+ admission, verify sample) and PACKS.txt. Packs are assigned largest first to the region furthest below its share of the
capped tokens (cap_tokens_b of the caps file, p1536 units). Writes OUT_DIR/control-east.tgz and control-west.tgz (each with its own PACKS.txt and PILOT_PACKS.txt, the
queues of its packs only) and OUT_DIR/SPLIT.csv. West share = west capacity / all capacity."""
import csv, pathlib, shutil, sys, tarfile


def main(argv):
    ctl, caps, out = map(pathlib.Path, argv[:3])
    share = float(argv[argv.index("--west-share") + 1]) if "--west-share" in argv else 0.315
    cap = {r["pack_id"]: float(r["cap_tokens_b"] or 0) for r in csv.DictReader(open(caps, encoding="utf-8"))}
    packs = [p.strip() for p in open(ctl / "PACKS.txt") if p.strip()]
    packs.sort(key=lambda p: -cap.get(p, 0))
    tot = {"east": 0.0, "west": 0.0}; want = {"east": 1 - share, "west": share}; where = {}
    for p in packs:
        s = sum(tot.values()) or 1.0
        r = max(tot, key=lambda k: want[k] - tot[k] / s) if sum(tot.values()) else "east"
        where[p] = r; tot[r] += cap.get(p, 0)
    out.mkdir(parents=True, exist_ok=True)
    for r in ("east", "west"):
        d = out / f"stage_{r}" / "control"
        shutil.rmtree(d.parent, ignore_errors=True); d.mkdir(parents=True)
        mine = [p for p in packs if where[p] == r]
        for p in mine: shutil.copytree(ctl / p, d / p)
        (d / "PACKS.txt").write_text("".join(p + "\n" for p in mine)); (d / "PILOT_PACKS.txt").write_text("")
        with tarfile.open(out / f"control-{r}.tgz", "w:gz") as t: t.add(d, arcname="control")
        print(r, len(mine), "packs", round(tot[r]), "B tokens", f"({tot[r] / (sum(tot.values()) or 1):.1%})")
    with open(out / "SPLIT.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pack", "region", "cap_tokens_b"]); [w.writerow([p, where[p], cap.get(p, 0)]) for p in packs]


if __name__ == "__main__":
    main(sys.argv[1:])
