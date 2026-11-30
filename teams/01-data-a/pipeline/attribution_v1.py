r"""attribution_v1: url and source for every document written into a run's shards (TSAI, 29 Nov 2026; #1047).

    python -I teams/01-data-a/pipeline/attribution_v1.py --shards <run>/shards --raw <raw packs> \
        [--reconcile <run>/reconcile/reconcile_summary.json] [--approved-inputs <approved_inputs.json>] \
        --out out/attribution_v1

Corpus-v1's staged parts kept doc_id, text, pack_id and lang_label only; url and source stay in the raw packs, and
doc_id joins each document back to its raw row. This builds the side table from the two, without changing the shards.

WHICH DOCUMENTS. The written set is read from the shard folder itself, not from the ledger's kept documents (the
shard writer can leave a kept document out): every shard that shards_summary.json lists as written, its manifest
(schema shard-v1) and its <shard_id>.docs.parquet, the shard's document map. Each map must have the manifest's
doc_count rows and the manifest's sample_metadata_sha256. A doc_id written twice (in one pack) stops the build.
With --reconcile (reconcile_shards.py's summary for this run), its check must have passed, the written documents
must equal its documents in shards in total and per pack and split, and its left-out counts are recorded, so
ledger-kept documents the writer left out (secret, special, empty) are accounted for separately.

THE JOIN. --raw is a folder of the raw packs' Parquet files (any layout; every *.parquet under it with the columns
doc_id, url and source, and pack_id or a pack folder name). Only those columns are read, never text. Each written
document is joined by (pack_id, doc_id). Reported, never guessed: a document with no raw row (missing), two raw rows
with different url or source (conflict), two identical raw rows (duplicate, kept once), and null or empty url or
source per pack. Missing or conflicting rows, or a document with no source, make the build exit 1, and the table is
then not complete. Only the raw rows of written documents are kept in memory.

THE CREDIT (TSAI, 30 Nov 2026). Where the raw url is null or empty, url is written as "not in source data": never built
or guessed. Every row also carries its pack's dataset name, dataset revision, licence and licence source, from the run's
approved_inputs.json (its packs' source, source_revision, license and license_source; the licence table pin is its
source_policy). A written pack missing from that file stops the build. A null source_revision stays null.

WHAT IT WRITES, in --out (inside the repository's out/; the table is delivered through the run's artifact channel):
  attribution_v1.parquet     doc_id, pack_id, url, source, dataset, dataset_revision, licence, licence_source: one row
                             per written document, sorted by pack_id, doc_id
  attribution_summary.json   the run (shards_summary.json's run_id, settings, cleaning_pipeline sha256), this
                             builder's sha256, the inputs (raw files with sha256 and rows), counts in total, per
                             pack and per split, the join findings, null and empty counts, the approved inputs'
                             sha256 and licence pin, the table's sha256 and rows, time and peak memory. No text.
Needs pyarrow.
"""
import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json, time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIELDS = ("url", "source")
URL_NOT_IN_SOURCE = "not in source data"
APPROVED = "teams/01-data-a/jobs/2026-11-19-first-training/approved_inputs.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class BuildError(Exception):
    pass


def written_set(shards):
    """{(pack_id, doc_id): split} for every document the run wrote, with the run's identity and per-shard checks."""
    import pyarrow.parquet as pq
    shards = Path(shards)
    summary = json.loads((shards / "shards_summary.json").read_text(encoding="utf-8"))
    listed = [(part, sh["shard_id"]) for part, v in sorted(summary["parts"].items()) if v.get("status") == "written"
              for sh in v.get("shards", [])]
    docs, per_shard = {}, {}
    for part, shard_id in listed:
        manifest = json.loads((shards / f"{shard_id}.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != "shard-v1" or manifest.get("shard_id") != shard_id:
            raise BuildError(f"{shard_id}.json is not this shard's shard-v1 manifest")
        dmap = shards / f"{shard_id}.docs.parquet"
        if sha256(dmap) != manifest.get("sample_metadata_sha256"):
            raise BuildError(f"{dmap.name}: sha256 is not the manifest's sample_metadata_sha256")
        ids = pq.read_table(dmap, columns=["doc_id"]).column("doc_id").to_pylist()
        if len(ids) != manifest.get("doc_count"):
            raise BuildError(f"{dmap.name}: {len(ids)} documents, the manifest says {manifest.get('doc_count')}")
        pack, split = manifest["pack_id"], manifest["split"]
        for d in ids:
            key = (pack, d)
            if key in docs:
                raise BuildError(f"{pack} {d}: written twice ({shard_id})")
            docs[key] = split
        per_shard[shard_id] = {"pack_id": pack, "split": split, "documents": len(ids)}
    run = {"run_id": summary.get("run_id"), "settings": summary.get("settings"),
           "cleaning_pipeline_sha256": summary.get("cleaning_pipeline_sha256"),
           "shards_summary_sha256": sha256(shards / "shards_summary.json"), "shards": len(per_shard)}
    return docs, run, per_shard


def raw_rows(raw, packs, wanted):
    """{(pack_id, doc_id): [(url, source), ...]} for the wanted (written) documents, from every raw Parquet file of the
    given packs; and the files read (rows read per file counts every row of those packs)."""
    import pyarrow.parquet as pq
    rows, files = defaultdict(list), []
    for path in sorted(Path(raw).rglob("*.parquet")):
        schema = pq.read_schema(path).names
        if not {"doc_id", *FIELDS} <= set(schema):
            continue
        cols = ["doc_id", *FIELDS] + (["pack_id"] if "pack_id" in schema else [])
        if "pack_id" not in schema:
            pack_of_folder = next((p for p in path.relative_to(raw).parts if p in packs), None)
            if pack_of_folder is None:
                continue
        t = pq.read_table(path, columns=cols)
        pids = t.column("pack_id").to_pylist() if "pack_id" in schema else [pack_of_folder] * t.num_rows
        if not set(pids) & packs:
            continue
        n = 0
        for pid, d, url, src in zip(pids, t.column("doc_id").to_pylist(), t.column("url").to_pylist(),
                                    t.column("source").to_pylist()):
            if pid in packs:
                n += 1
                if (pid, d) in wanted:
                    rows[(pid, d)].append((url, src))
        files.append({"path": path.relative_to(raw).as_posix(), "rows_read": n, "sha256": sha256(path)})
    return rows, files


def approved_packs(path):
    """{pack_id: dataset, dataset_revision, licence, licence_source} from approved_inputs.json, with the file's identity."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    packs = {p["pack_id"]: {"dataset": p.get("source"), "dataset_revision": p.get("source_revision"),
                            "licence": p.get("license"), "licence_source": p.get("license_source")} for p in d["packs"]}
    lf = Path(path).read_bytes().replace(b"\r\n", b"\n")  # LF form, as committed (a Windows checkout may have CRLF)
    return packs, {"file_sha256_lf": hashlib.sha256(lf).hexdigest(), "name": d.get("name"), "licence_table": d.get("source_policy"),
                   "packs": len(packs), "dataset_revision_null": sorted(k for k, v in packs.items() if v["dataset_revision"] is None)}


def peak_rss_mb():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)  # Linux: KiB
    except Exception:  # Windows has no resource module
        return None


def build(shards, raw, out, reconcile=None, approved=APPROVED):
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0 = time.time()
    docs, run, per_shard = written_set(shards)
    packs = {p for p, _ in docs}
    meta, approved_id = approved_packs(approved)
    unknown = sorted(packs - set(meta))
    if unknown:
        raise BuildError(f"packs written but not in {Path(approved).name}: {unknown}")
    rows, files = raw_rows(raw, packs, docs)

    missing, conflict, duplicate = [], [], []
    table = {"doc_id": [], "pack_id": [], "url": [], "source": [], "dataset": [], "dataset_revision": [], "licence": [],
             "licence_source": []}
    empty = defaultdict(Counter)
    for (pack, d) in sorted(docs):
        found = rows.get((pack, d), [])
        if not found:
            missing.append({"pack_id": pack, "doc_id": d})
            continue
        if len(set(found)) > 1:
            conflict.append({"pack_id": pack, "doc_id": d, "values": len(set(found))})
            continue
        if len(found) > 1:
            duplicate.append({"pack_id": pack, "doc_id": d, "rows": len(found)})
        url, src = found[0]
        if url is None or not str(url).strip():
            empty[pack]["url_not_in_source"] += 1
            url = URL_NOT_IN_SOURCE
        if src is None:
            empty[pack]["source_null"] += 1
        elif not str(src).strip():
            empty[pack]["source_empty"] += 1
        table["doc_id"].append(d)
        table["pack_id"].append(pack)
        table["url"].append(url)
        table["source"].append(src)
        for k, v in meta[pack].items():
            table[k].append(v)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "attribution_v1.parquet"
    schema = pa.schema([(c, pa.string()) for c in table])
    pq.write_table(pa.table(table, schema=schema), dst, compression="zstd")

    by_pack, by_split = Counter(p for p, _ in docs), Counter(docs.values())
    rec = None
    if reconcile:
        r = json.loads(Path(reconcile).read_text(encoding="utf-8"))
        split_name = {"heldout": "validation", "train": "train"}
        want = Counter()
        for pack, splits in (r.get("by_pack") or {}).items():
            for sp, counts in splits.items():
                want[(pack, split_name.get(sp, sp))] += counts.get("in_shard", 0)
        got = Counter((p, sp) for (p, _), sp in docs.items())
        differ = sorted({k for k in set(want) | set(got) if want[k] != got[k]})
        rec = {"file_sha256": sha256(reconcile), "ok": r.get("ok"), "ledger_rows": r.get("ledger_rows"),
               "kept": r.get("kept"), "in_shards": r.get("in_shards"),
               "left_out_by_writer": {k: v for k, v in (r.get("totals") or {}).items() if k.startswith("left_out")},
               "written_equals_in_shards": r.get("in_shards") == len(docs),
               "per_pack_split_equal": not differ,
               "per_pack_split_differ": [{"pack_id": p, "split": sp, "reconcile": want[(p, sp)], "written": got[(p, sp)]}
                                         for p, sp in differ[:20]]}
    no_source = sum(c.get("source_null", 0) + c.get("source_empty", 0) for c in empty.values())
    complete = (not missing and not conflict and not no_source and (rec is None or (rec["written_equals_in_shards"]
                                                                  and rec["per_pack_split_equal"] and rec["ok"] is True)))
    summary = {
        "table": "attribution_v1", "complete": complete, "builder_sha256": sha256(Path(__file__)), "run": run,
        "documents_written": len(docs), "rows": len(table["doc_id"]),
        "by_pack": {p: {"documents": n, **dict(empty.get(p, {}))} for p, n in sorted(by_pack.items())},
        "by_split": dict(sorted(by_split.items())),
        "url_not_in_source": sum(c.get("url_not_in_source", 0) for c in empty.values()), "no_source": no_source,
        "join": {"missing": len(missing), "conflict": len(conflict), "duplicate_identical": len(duplicate),
                 "missing_first": missing[:20], "conflict_first": conflict[:20], "duplicate_first": duplicate[:20]},
        "reconcile": rec,
        "approved_inputs": approved_id,
        "inputs": {"raw_files": files, "raw_files_read": len(files)},
        "file": {"name": dst.name, "sha256": sha256(dst), "rows": len(table["doc_id"]), "bytes": dst.stat().st_size},
        "shards": per_shard,
        "seconds": round(time.time() - t0, 1), "peak_rss_mb": peak_rss_mb(),
    }
    (out / "attribution_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shards", required=True, type=Path, help="the run's shard folder (shards_summary.json, manifests, docs.parquet)")
    ap.add_argument("--raw", required=True, type=Path, help="folder with the raw packs' Parquet files (doc_id, url, source)")
    ap.add_argument("--reconcile", type=Path, help="reconcile_shards.py's reconcile_summary.json for this run")
    ap.add_argument("--approved-inputs", default=str(REPO / APPROVED),
                    help="the run's approved_inputs.json (dataset, revision and licence per pack); default: corpus-v1's")
    ap.add_argument("--out", default="out/attribution_v1", help="output folder inside the repository's out/")
    a = ap.parse_args(argv)
    out = (REPO / a.out).resolve() if not Path(a.out).is_absolute() else Path(a.out).resolve()
    if (REPO / "out").resolve() not in out.parents:
        raise SystemExit("ERROR: --out must be inside the repository's out/ folder (not committed)")
    try:
        s = build(a.shards, a.raw, out, a.reconcile, a.approved_inputs)
    except BuildError as e:
        raise SystemExit(f"ERROR: {e}")
    j = s["join"]
    print(f"{s['documents_written']:,} documents written in {s['run']['shards']} shards (run {s['run']['run_id']}); "
          f"{s['rows']:,} rows; missing {j['missing']}, conflict {j['conflict']}, duplicate {j['duplicate_identical']}"
          + (f"; reconcile in_shards {s['reconcile']['in_shards']:,}" if s["reconcile"] else "")
          + f"; url not in source data {s['url_not_in_source']:,}; no source {s['no_source']}"
          + f"; {'COMPLETE' if s['complete'] else 'NOT COMPLETE'}; sha256 {s['file']['sha256'][:12]}...; {s['seconds']} s"
          + (f", peak {s['peak_rss_mb']:,} MB" if s["peak_rss_mb"] else "") + f" -> {out}")
    return 0 if s["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
