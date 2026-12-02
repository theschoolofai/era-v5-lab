r"""Checks on held-out docs (R2's or R3's docs.parquet) against sample v0's train parts: exact copies in any of the 38
packs, and near copies from TSAI's dedup run.

    python -I teams/01-data-a/ke2/heldout_checks.py --packs <folder with the raw sample-v0 packs> --docs out/ke2_r2 \
        --out out/ke2_r2_checks

1. Exact copies: every train part under --packs (<pack>/Part_*/*.parquet, or train/<pack>/*.parquet) is read; a held-out
   doc whose text (byte for byte) or doc_id is in any of them is reported.
2. Near copies: TSAI's 15 Nov dedup run on sample v0 (jobs/results/2026-11-14-dedup/dedup_groups.csv: overlap #469, H1
   exact after normalisation and H2 word 5-gram Jaccard, computed exactly, of at least 0.80 for prose, 0.90 for math
   and 0.85 for code; dedup #547) puts each held-out doc that a train doc copies in one group with it. Dedup's rule 0
   removes the train copies (remove_list.csv), never the held-out doc. Every held-out doc of --docs in such a group is
   reported with the train copies and whether all of them are on the remove list. (That run used the #244 cleaning;
   doc_ids are the packs' own, so they carry over.)

Writes heldout_checks.json in --out (inside the repository's out/): the inputs with sha256, counts and doc_ids. No text.
"""
import sys
sys.dont_write_bytecode = True

import argparse, csv, glob, hashlib, json, time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEDUP = REPO / "teams/01-data-a/jobs/results/2026-11-14-dedup"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_key(text):
    return hashlib.blake2b((text or "").encode("utf-8"), digest_size=16).digest()


def train_part_files(packs_root):
    root = Path(packs_root)
    return sorted({Path(p) for p in glob.glob(str(root / "*" / "Part_*" / "*.parquet"))
                   + glob.glob(str(root / "train" / "*" / "*.parquet"))})


def near_copies(groups_rows, remove_rows, held_ids):
    """[{doc_id, pack_id, group_id, train_copies, all_on_remove_list}] for each doc_id of held_ids that a dedup group
    joins with train docs, sorted by pack_id, doc_id."""
    groups = defaultdict(list)
    for r in groups_rows:
        groups[r["group_id"]].append(r)
    removed = {(r["pack_id"], r["split"], r["doc_id"]) for r in remove_rows}
    out = []
    for gid, members in groups.items():
        train = [m for m in members if m["split"] == "train"]
        if not train:
            continue
        for m in members:
            if m["split"] == "heldout" and m["doc_id"] in held_ids:
                out.append({"doc_id": m["doc_id"], "pack_id": m["pack_id"], "group_id": gid,
                            "train_copies": sorted(f"{t['pack_id']}:{t['doc_id']}" for t in train),
                            "all_on_remove_list": all((t["pack_id"], "train", t["doc_id"]) in removed for t in train)})
    return sorted(out, key=lambda d: (d["pack_id"], d["doc_id"]))


def main(argv=None):
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--packs", required=True, help="folder with the raw sample-v0 packs")
    ap.add_argument("--docs", required=True, help="folder with <lane>/docs.parquet (R2's or R3's output)")
    ap.add_argument("--out", default="out/ke2_heldout_checks", help="output folder inside the repository's out/")
    ap.add_argument("--dedup", default=str(DEDUP), help="folder with dedup_groups.csv and remove_list.csv")
    a = ap.parse_args(argv)
    out = (REPO / a.out).resolve() if not Path(a.out).is_absolute() else Path(a.out).resolve()
    if (REPO / "out").resolve() not in out.parents:
        raise SystemExit("ERROR: --out must be inside the repository's out/ folder")
    t0 = time.time()
    docs_files = sorted(Path(a.docs).glob("*/docs.parquet"))
    if not docs_files:
        raise SystemExit(f"ERROR: no <lane>/docs.parquet under {a.docs}")
    held = {}
    for f in docs_files:
        for d in pq.read_table(f, columns=["doc_id", "text", "pack_id"]).to_pylist():
            held[d["doc_id"]] = (d["pack_id"], text_key(d["text"]))
    keys = {k: i for i, (_, k) in held.items()}
    parts = train_part_files(a.packs)
    if not parts:
        raise SystemExit(f"ERROR: no train parts under {a.packs}")
    text_hits, id_hits, train_docs = set(), set(), 0
    for p in parts:
        for b in pq.ParquetFile(p).iter_batches(batch_size=5000, columns=["doc_id", "text"]):
            ids, texts = b.column(0).to_pylist(), b.column(1).to_pylist()
            train_docs += len(ids)
            text_hits.update(keys[k] for k in map(text_key, texts) if k in keys)
            id_hits.update(i for i in ids if i in held)
    dedup = Path(a.dedup)
    with open(dedup / "dedup_groups.csv", newline="", encoding="utf-8") as f:
        groups_rows = list(csv.DictReader(f))
    with open(dedup / "remove_list.csv", newline="", encoding="utf-8") as f:
        remove_rows = list(csv.DictReader(f))
    near = near_copies(groups_rows, remove_rows, set(held))
    per_pack = defaultdict(int)
    for d in near:
        per_pack[d["pack_id"]] += 1
    summary = {
        "docs": [{"file": str(f.relative_to(Path(a.docs))), "sha256": sha256(f)} for f in docs_files],
        "held_out_docs": len(held),
        "train_parts": len(parts), "train_docs": train_docs,
        "exact": {"text_hits": sorted(text_hits), "doc_id_hits": sorted(id_hits)},
        "dedup_files": {n: sha256(dedup / n) for n in ("dedup_groups.csv", "remove_list.csv")},
        "near_copies": {"docs": len(near), "per_pack": dict(sorted(per_pack.items())),
                        "train_copies": sum(len(d["train_copies"]) for d in near),
                        "all_on_remove_list": all(d["all_on_remove_list"] for d in near), "list": near},
        "seconds": round(time.time() - t0, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "heldout_checks.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(held):,} held-out docs; {train_docs:,} train docs in {len(parts)} parts: {len(text_hits)} exact text "
          f"copies, {len(id_hits)} doc_ids in train; {len(near)} with near copies in TSAI's dedup run "
          f"({summary['near_copies']['train_copies']} train copies, all on the remove list: "
          f"{summary['near_copies']['all_on_remove_list']}); {summary['seconds']} s -> {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
