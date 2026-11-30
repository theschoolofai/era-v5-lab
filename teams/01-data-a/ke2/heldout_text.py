r"""KE2's request R2 (Team 4, Lab 5): held-out text per lane, cleaned and through F2, with the language label.

    python -I teams/01-data-a/ke2/heldout_text.py --packs <folder with the raw sample-v0 packs> --out out/ke2_r2

The same three steps as R3 (heldout_code.py, whose helpers this reuses unchanged), on Team 1's text packs instead of
the code packs: English web (en-dclm, en-fineweb-edu, en-nemotroncc, en-nemotroncc-synth), code-adjacent (cadj-commits,
cadj-notebooks, cadj-stackexchange), math (math-finemath, math-megamath) and science (sci-finepdfs). Code is R3's;
Indic is Team 2's.

What it takes. The held-out part of each pack that the sample-v0 manifest lists (one part per pack), found by size and
sha256 under --packs/heldout/<pack>/ if that folder exists, else word_freq.train_parts' search (--packs/train/<pack>/
and --packs/<pack>/, the course download with Heldout/ inside it), and checked against the manifest's row count.
Train parts (--packs/train/<pack>/ or --packs/<pack>/) are read only for step 1. It reads the sample-v0 manifest:
corpus-v1 needs its own manifest and may have more than one held-out part per pack, which this script stops on.

What it does to each held-out doc, in order (each step's counts go to r2_summary.json):
  1. Exact and near copies of train: a doc whose text is byte-for-byte the text of a doc in the same pack's sample-v0
     train parts is left out, and so is a doc that TSAI's dedup run on sample v0 puts in one group with a train doc
     (--dedup-groups: jobs/results/2026-11-14-dedup/dedup_groups.csv; overlap #469 with dedup #547, rules in
     dedup/overlap_rules.py: H1, equal after normalisation; H2, word 5-gram Jaccard computed exactly for every pair, at
     least 0.80 for prose packs (en-*, sci-*, cadj-*) with 50 words or more, at least 0.90 for math packs with the same
     numbers). R3 also leaves out near copies (its own MinHash run; none found). (Corpus-v1's train shards are not
     checked: they do not exist yet.)
  2. Clean: the pipeline's pinned cleaner (pipeline/clean.json), clean.clean(doc), unchanged; a dropped doc is left
     out, a fixed doc keeps the fixed text.
  3. F2: spec_v1/run_f2.py's run_file() with G9's pinned fingerprint set (v2), unchanged.

What it writes, in --out (inside the repository's out/, which is not committed; it holds document text):
  <lane>/docs.parquet  doc_id, text, url, lang, lang_label, lane, pack_id, source, license, license_source, sorted by
                       pack_id then doc_id. lang is the pack's language (approved_inputs.json); lang_label is the
                       label the pack carries on each doc. R2 asks for a verified language label: this is not one in
                       that sense, as no language-ID model is run here.
  r2_summary.json      inputs (path, rows, sha256), the cleaner, run_f2.py, set and dedup groups sha256, per pack and
                       per lane the counts of every step, the doc_ids F2 dropped with their benchmark item ids
                       (item_ids), the near copies left out (near_train_docs: doc_id, dedup group, train copies), text
                       bytes and each docs.parquet's sha256. No document or benchmark text.
  work/                the cleaned parts and F2's outputs and .f2.json reports (intermediate).
"""
import sys
sys.dont_write_bytecode = True

import argparse, csv, json, platform, time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from word_freq import sha256, text_sha256, train_parts  # noqa: E402
from heldout_code import (APPROVED, CLEAN_SETTINGS, MANIFEST, REPO, RUN_F2, load_cleaner, load_run_f2,  # noqa: E402
                          text_key)
from heldout_checks import DEDUP, near_copies  # noqa: E402

LANE_PACKS = {
    "english": ("en-dclm", "en-fineweb-edu", "en-nemotroncc", "en-nemotroncc-synth"),
    "code-adjacent": ("cadj-commits", "cadj-notebooks", "cadj-stackexchange"),
    "math": ("math-finemath", "math-megamath"),
    "science": ("sci-finepdfs",),
}
COLUMNS = ("doc_id", "text", "url", "lang", "lang_label", "lane", "pack_id", "source", "license", "license_source")


def repo_path(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if REPO in p.parents else p.name


def first_two_steps(rows, in_train, cleaner, near=frozenset()):
    """Steps 1 and 2 on one pack's held-out rows: (kept docs, counts, doc_ids left out as near copies). Kept docs
    carry the cleaner's text. near: the doc_ids with a near copy in train."""
    counts = {"rows": len(rows), "in_train_exact": 0, "near_train": 0, "clean_dropped": 0, "clean_fixed": 0}
    kept, near_left_out = [], []
    for doc in rows:
        if text_key(doc["text"]) in in_train:
            counts["in_train_exact"] += 1
            continue
        if doc["doc_id"] in near:
            counts["near_train"] += 1
            near_left_out.append(doc["doc_id"])
            continue
        action, text = cleaner.clean(doc)
        if action == "drop":
            counts["clean_dropped"] += 1
            continue
        if action == "fix":
            counts["clean_fixed"] += 1
        kept.append(dict(doc, text=text))
    return kept, counts, near_left_out


def find_heldout(packs_root, pack_id, held):
    """[(path, manifest part)] of the held-out part: under <root>/heldout/<pack>/ if that folder exists, else
    <root>/<pack>/ (word_freq.train_parts' search: <root>/train/<pack>/ and <root>/<pack>/, by size and sha256)."""
    root = Path(packs_root)
    return train_parts(root / "heldout" if (root / "heldout" / pack_id).is_dir() else root, pack_id, held)


def final_rows(docs, meta, pack_id):
    return [{"doc_id": d["doc_id"], "text": d["text"], "url": d.get("url"), "lang": meta["language"],
             "lang_label": d.get("lang_label"), "lane": meta["lane"], "pack_id": pack_id,
             "source": d.get("source") or meta["source"], "license": meta["license"],
             "license_source": meta["license_source"]} for d in sorted(docs, key=lambda d: d["doc_id"])]


def main(argv=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--packs", required=True,
                    help="folder with the raw sample-v0 packs (<pack>/Part_*|Heldout/ or train/<pack>/ and heldout/<pack>/)")
    ap.add_argument("--out", default="out/ke2_r2", help="output folder inside the repository's out/")
    ap.add_argument("--approved", default=str(APPROVED))
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--clean-settings", default=str(CLEAN_SETTINGS))
    ap.add_argument("--dedup-groups", default=str(DEDUP / "dedup_groups.csv"),
                    help="TSAI's dedup groups on sample v0 (a held-out doc grouped with a train doc is left out)")
    a = ap.parse_args(argv)
    out = (REPO / a.out).resolve() if not Path(a.out).is_absolute() else Path(a.out).resolve()
    if (REPO / "out").resolve() not in out.parents:
        raise SystemExit("ERROR: --out must be inside the repository's out/ folder (not committed)")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"ERROR: {out} is not empty")

    t0 = time.time()
    approved = {p["pack_id"]: p for p in json.loads(Path(a.approved).read_text(encoding="utf-8"))["packs"]}
    for lane, packs in LANE_PACKS.items():
        for pid in packs:
            if approved[pid]["lane"] != lane:
                raise SystemExit(f"ERROR: {pid} is lane {approved[pid]['lane']!r} in approved_inputs.json, not {lane!r}")
    listed = defaultdict(list)
    for part in json.loads(Path(a.manifest).read_text(encoding="utf-8"))["shards"]:
        listed[(part["pack_id"], part["split"])].append(part)
    settings = json.loads(Path(a.clean_settings).read_text(encoding="utf-8"))
    cleaner, crlf_to_lf = load_cleaner(REPO / settings["clean"], settings["clean_sha256"])
    f2 = load_run_f2()
    fp = f2.fingerprints()
    f2_sha = text_sha256(RUN_F2)
    with open(a.dedup_groups, newline="", encoding="utf-8") as f:
        groups = list(csv.DictReader(f))
    held_ids = {g["doc_id"] for g in groups if g["split"] == "heldout"}
    near = {d["doc_id"]: d for d in near_copies(groups, [], held_ids)}  # remove list not needed here
    out.mkdir(parents=True, exist_ok=True)

    inputs, packs_summary, lanes = [], {}, {}
    schema = pa.schema([(c, pa.string()) for c in COLUMNS])
    for lane, packs in LANE_PACKS.items():
        lane_rows = []
        for pid in packs:
            meta = approved[pid]
            held = listed[(pid, "heldout")]
            if len(held) != 1:
                raise SystemExit(f"ERROR: the manifest lists {len(held)} held-out parts for {pid}, not 1")
            (src, part), = find_heldout(a.packs, pid, held)
            train = train_parts(a.packs, pid, listed[(pid, "train")])
            in_train = set()
            for p, _ in train:
                for batch in pq.ParquetFile(p).iter_batches(batch_size=2000, columns=["text"]):
                    in_train.update(text_key(t) for t in batch.column(0).to_pylist())
            inputs.append(dict(part, pack_id=pid))
            inputs.extend(dict(tpart, pack_id=pid) for _, tpart in train)
            table = pq.read_table(src)
            if table.num_rows != part["rows"]:
                raise SystemExit(f"ERROR: {src} has {table.num_rows} rows, the manifest lists {part['rows']}")
            kept, counts, near_left_out = first_two_steps(table.to_pylist(), in_train, cleaner, near)
            clean_part = out / "work" / "clean" / pid / "part-00000.parquet"
            clean_part.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(kept, schema=table.schema), clean_part)
            f2_part = out / "work" / "f2" / pid / "part-00000.parquet"
            report = f2.run_file(clean_part, f2_part, fp, f2_sha)
            if report["errors"]:
                raise SystemExit(f"ERROR: F2 could not check {len(report['errors'])} docs of {pid}")
            rows = final_rows(pq.read_table(f2_part).to_pylist(), meta, pid)
            if (counts["rows"] - counts["in_train_exact"] - counts["near_train"] - counts["clean_dropped"]
                    - report["dropped_by_f2"] != len(rows)):
                raise SystemExit(f"ERROR: {pid}: the step counts do not add up")
            packs_summary[pid] = {"lane": lane, "lang": meta["language"], **counts,
                                  "f2_dropped": report["dropped_by_f2"],
                                  "f2_dropped_docs": [{"doc_id": d["doc_id"], "item_ids": d["items"]} for d in report["dropped"]],
                                  "near_train_docs": [{k: near[i][k] for k in ("doc_id", "group_id", "train_copies")}
                                                      for i in near_left_out],
                                  "docs": len(rows), "text_bytes": sum(len(r["text"].encode("utf-8")) for r in rows),
                                  "license": meta["license"], "license_source": meta["license_source"]}
            print(f"{pid}: {counts['rows']} held-out docs -> {len(rows)} ({packs_summary[pid]['text_bytes'] / 1e6:.2f} MB): "
                  f"{counts['in_train_exact']} in train, {counts['near_train']} near copies of train, "
                  f"{counts['clean_dropped']} dropped and {counts['clean_fixed']} fixed "
                  f"by the cleaner, {report['dropped_by_f2']} dropped by F2", flush=True)
            lane_rows += rows
        lane_rows.sort(key=lambda r: (r["pack_id"], r["doc_id"]))
        dst = out / lane / "docs.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(lane_rows, schema=schema), dst, compression="zstd")
        labels = defaultdict(int)
        for r in lane_rows:
            labels[str(r["lang_label"])] += 1
        lanes[lane] = {"packs": list(packs), "docs": len(lane_rows),
                       "text_bytes": sum(len(r["text"].encode("utf-8")) for r in lane_rows),
                       "lang_labels": dict(sorted(labels.items())),
                       "file": f"{lane}/docs.parquet", "file_bytes": dst.stat().st_size, "sha256": sha256(dst)}

    import pyarrow, regex
    summary = {
        "request": "KE2 (Team 4) R2: held-out text per lane (Team 1's English, code-adjacent, math and science packs), "
                   "through the F2 check, with the language label",
        "split": "heldout", "steps": ["exact match with the pack's train text", "near copy of train in TSAI's dedup run",
                                      "pinned cleaner", "F2 (fingerprints v2)"],
        "dedup_groups": {"path": repo_path(a.dedup_groups), "sha256": sha256(a.dedup_groups)},  # the file's bytes (CRLF)
        "cleaner": {"path": settings["clean"], "sha256": settings["clean_sha256"], "crlf_to_lf": crlf_to_lf},
        "run_f2_py_sha256": f2_sha, "set_sha256": fp.set_sha256,
        "approved_inputs_sha256": text_sha256(a.approved), "manifest_sha256": text_sha256(a.manifest),
        "lanes": lanes, "packs": packs_summary, "docs": sum(v["docs"] for v in lanes.values()),
        "text_bytes": sum(v["text_bytes"] for v in lanes.values()), "inputs": inputs,
        "seconds": round(time.time() - t0, 1),
        "versions": {"python": platform.python_version(), "pyarrow": pyarrow.__version__, "regex": regex.__version__},
    }
    (out / "r2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                                         newline="\n")
    print(f"{summary['docs']:,} docs, {summary['text_bytes'] / 1e6:.2f} MB, {summary['seconds']} s -> {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
