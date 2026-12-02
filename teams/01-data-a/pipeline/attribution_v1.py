r"""Build corpus-v1 attribution from written shard documents and frozen raw inputs.

    python -I teams/01-data-a/pipeline/attribution_v1.py --shards <run>/shards \
        --raw <original-untrimmed-raw-root> --raw-inventory <raw-input_manifest.json> \
        --reconcile <run>/reconcile/reconcile_summary.json --approved-inputs <approved_inputs.json> \
        --expected-run-id first-training-v1 --out out/attribution_v1/<new-run>

Reconciliation is mandatory: its input hashes must match the shard summary, manifests and
maps. Total and per-pack/split written counts must agree with a passing ledger reconciliation.
The expected run defaults to first-training-v1; samples must explicitly override
--expected-run-id. A missing or different shard run ID fails before raw inputs are read.
Raw inventory uses build_inventory.py's input_manifest.json shape: shards entries with
path (relative to --raw), pack_id, rows and sha256. It must describe the original untrimmed
raw files, with doc_id, url and source. Files outside the inventory are reported, never read.
Required columns, hashes, row counts and pack identity are checked. Reads use 65,536-row
Arrow batches; only written matches are retained. Exactly one raw row must match each
(pack_id, doc_id): missing, conflicting and identical duplicate matches all fail acceptance.

Every row credits dataset, dataset_revision, licence and licence_source from approved inputs.
Dataset, licence and licence_source must be nonblank; duplicate approved packs are rejected.
Missing dataset revisions are written as "not in source data" per row (TSAI, 1 Dec 2026).
Missing/blank source fails; missing/blank url becomes TSAI's "not in source data" placeholder.

Use a NEW output folder inside the repository's out/. Only a passing build publishes
attribution_v1.parquet (sorted by pack_id, doc_id). Failure leaves diagnostics in
attribution_summary.json and no deliverable Parquet. Summary records input identities,
counts, join findings, artifact hash, elapsed time and peak RSS. Needs pyarrow.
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
REVISION_NOT_IN_SOURCE = "not in source data"
APPROVED = "teams/01-data-a/jobs/2026-11-19-first-training/approved_inputs.json"
EXPECTED_RUN_ID = "first-training-v1"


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


def raw_rows(raw, packs, wanted, inventory):
    """Read only frozen input_manifest.json's shards, in bounded Arrow batches."""
    import pyarrow.parquet as pq
    raw = Path(raw).resolve()
    manifest = json.loads(Path(inventory).read_text(encoding="utf-8"))
    entries = manifest.get("shards")
    if not isinstance(entries, list) or not entries:
        raise BuildError("raw inventory must contain a nonempty shards list")
    rows, files, seen, covered = defaultdict(list), [], set(), set()
    for entry in entries:
        rel = entry["path"]
        path = (raw / rel).resolve()
        if Path(rel).is_absolute() or raw not in path.parents or rel in seen:
            raise BuildError(f"raw inventory: unsafe or duplicate path {rel}")
        seen.add(rel)
        pack = entry["pack_id"]
        if pack not in packs:
            files.append({"path": rel, "status": "not_written_pack"})
            continue
        covered.add(pack)
        before = sha256(path)
        if before != entry.get("sha256"):
            raise BuildError(f"{rel}: raw inventory sha256 mismatch")
        pf = pq.ParquetFile(path)
        schema = pf.schema_arrow.names
        missing = {"doc_id", *FIELDS} - set(schema)
        if missing:
            raise BuildError(f"{rel}: missing required raw metadata columns {sorted(missing)}")
        if pf.metadata.num_rows != entry.get("rows"):
            raise BuildError(f"{rel}: raw inventory row count mismatch")
        cols = ["doc_id", *FIELDS] + (["pack_id"] if "pack_id" in schema else [])
        n = 0
        for batch in pf.iter_batches(batch_size=65536, columns=cols):
            values = batch.to_pydict()
            pids = values.get("pack_id", [pack] * batch.num_rows)
            for pid, d, url, src in zip(pids, values["doc_id"], values["url"], values["source"]):
                if pid != pack:
                    raise BuildError(f"{rel}: pack_id differs from raw inventory")
                if (pid, d) in wanted:
                    rows[(pid, d)].append((url, src))
            n += batch.num_rows
        if sha256(path) != before:
            raise BuildError(f"{rel}: raw input changed during reading")
        files.append({"path": rel, "rows_read": n, "sha256": before, "status": "read"})
    if packs - covered:
        raise BuildError(f"raw inventory missing written packs: {sorted(packs - covered)}")
    unlisted = sorted(p.relative_to(raw).as_posix() for p in raw.rglob("*.parquet")
                      if p.relative_to(raw).as_posix() not in seen)
    return rows, files, unlisted


def reconcile_identity(path, shards, run, per_shard):
    """Bind reconciliation to the summary, manifests and document maps it checked."""
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    hashes = r.get("inputs", {}).get("shard_files", {})
    required = {"shards_summary.json"} | {sid + suffix for sid in per_shard
                                                      for suffix in (".json", ".docs.parquet")}
    if not required <= set(hashes):
        raise BuildError("reconcile input hashes missing shard summary, manifests or document maps")
    for name, digest in hashes.items():
        if Path(name).name != name or sha256(Path(shards) / name) != digest:
            raise BuildError(f"reconcile shard input hash mismatch: {name}")
    if "run_id" in r and r["run_id"] != run["run_id"]:
        raise BuildError("reconcile run_id mismatch")
    return r


def approved_packs(path):
    """{pack_id: dataset, dataset_revision, licence, licence_source} from approved_inputs.json, with the file's identity."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    packs = {}
    for p in d["packs"]:
        pid = p["pack_id"]
        if pid in packs:
            raise BuildError(f"duplicate pack definition in approved_inputs.json: {pid}")
        for field in ("source", "license", "license_source"):
            if not isinstance(p.get(field), str) or not p[field].strip():
                raise BuildError(f"{pid}: missing required credit field {field}")
        revision = p.get("source_revision")
        if revision is None or not str(revision).strip():
            revision = REVISION_NOT_IN_SOURCE
        packs[pid] = {"dataset": p["source"], "dataset_revision": revision,
                      "licence": p["license"], "licence_source": p["license_source"]}
    lf = Path(path).read_bytes().replace(b"\r\n", b"\n")  # LF form, as committed (a Windows checkout may have CRLF)
    return packs, {"file_sha256_lf": hashlib.sha256(lf).hexdigest(), "name": d.get("name"), "licence_table": d.get("source_policy"),
                   "packs": len(packs), "dataset_revision_null": sorted(p["pack_id"] for p in d["packs"] if p.get("source_revision") is None),
                   "dataset_revision_not_in_source": sorted(k for k, v in packs.items()
                                                          if v["dataset_revision"] == REVISION_NOT_IN_SOURCE),
                   "dataset_revision_missing_value": REVISION_NOT_IN_SOURCE}


def peak_rss_mb():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)  # Linux: KiB
    except Exception:  # Windows has no resource module
        return None


def build(shards, raw, out, reconcile=None, approved=APPROVED, raw_inventory=None,
          expected_run_id=EXPECTED_RUN_ID):
    """Use a new output folder so a failed retry cannot leave a previous deliverable."""
    out = Path(out)
    if out.exists():
        raise BuildError("output already exists; use a new output folder")
    for source in (shards, raw):
        a, b = Path(source).resolve(), out.resolve()
        if a == b or a in b.parents or b in a.parents:
            raise BuildError("output must not overlap input folders")
    out.mkdir(parents=True, exist_ok=False)
    try:
        if reconcile is None or raw_inventory is None:
            raise BuildError("reconcile and raw_inventory are mandatory")
        if not isinstance(expected_run_id, str) or not expected_run_id.strip():
            raise BuildError("expected_run_id must be a nonblank run ID")
        return _build(shards, raw, out, reconcile, approved, raw_inventory, expected_run_id)
    except (BuildError, OSError, ValueError, KeyError) as exc:
        (out / "attribution_v1.parquet").unlink(missing_ok=True)
        (out / "attribution_summary.json").write_text(
            json.dumps({"complete": False, "error": str(exc)}, indent=1) + "\n", encoding="utf-8")
        raise BuildError(str(exc)) from exc


def _build(shards, raw, out, reconcile, approved, raw_inventory, expected_run_id):
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0 = time.time()
    docs, run, per_shard = written_set(shards)
    if run["run_id"] != expected_run_id:
        raise BuildError(f"expected run_id {expected_run_id!r}, got {run['run_id']!r}")
    run["expected_run_id"] = expected_run_id
    packs = {p for p, _ in docs}
    meta, approved_id = approved_packs(approved)
    unknown = sorted(packs - set(meta))
    if unknown:
        raise BuildError(f"packs written but not in {Path(approved).name}: {unknown}")
    r = reconcile_identity(reconcile, shards, run, per_shard)
    rows, files, unlisted = raw_rows(raw, packs, docs, raw_inventory)

    missing, conflict, duplicate = [], [], []
    table = {"doc_id": [], "pack_id": [], "url": [], "source": [], "dataset": [], "dataset_revision": [], "licence": [],
             "licence_source": []}
    empty = defaultdict(Counter)
    for (pack, d) in sorted(docs):
        found = rows.pop((pack, d), [])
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

    by_pack, by_split = Counter(p for p, _ in docs), Counter(docs.values())
    split_name = {"heldout": "validation", "train": "train"}
    want = Counter()
    for pack, splits in (r.get("by_pack") or {}).items():
        for sp, counts in splits.items():
            want[(pack, split_name.get(sp, sp))] += counts.get("in_shard", 0)
    got = Counter((p, sp) for (p, _), sp in docs.items())
    differ = sorted({k for k in set(want) | set(got) if want[k] != got[k]})
    rec = {"file_sha256": sha256(reconcile), "identity_verified": True, "ok": r.get("ok"), "ledger_rows": r.get("ledger_rows"),
           "kept": r.get("kept"), "in_shards": r.get("in_shards"),
           "left_out_by_writer": {k: v for k, v in (r.get("totals") or {}).items() if k.startswith("left_out")},
           "written_equals_in_shards": r.get("in_shards") == len(docs),
           "per_pack_split_equal": not differ,
           "per_pack_split_differ": [{"pack_id": p, "split": sp, "reconcile": want[(p, sp)], "written": got[(p, sp)]}
                                     for p, sp in differ[:20]]}
    no_source = sum(c.get("source_null", 0) + c.get("source_empty", 0) for c in empty.values())
    complete = (not missing and not conflict and not duplicate and not no_source and (rec["written_equals_in_shards"]
                    and rec["per_pack_split_equal"] and rec["ok"] is True))
    artifact = None
    if complete:
        tmp = out / "attribution_v1.parquet.tmp"
        try:
            pq.write_table(pa.table(table, schema=schema), tmp, compression="zstd")
            artifact = {"name": dst.name, "sha256": sha256(tmp), "rows": len(table["doc_id"]),
                        "bytes": tmp.stat().st_size}
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)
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
        "inputs": {"raw_inventory_sha256": sha256(raw_inventory), "raw_files": files,
                   "raw_files_read": sum(f["status"] == "read" for f in files), "unlisted_files": unlisted},
        "file": artifact,
        "shards": per_shard,
        "seconds": round(time.time() - t0, 1), "peak_rss_mb": peak_rss_mb(),
    }
    (out / "attribution_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shards", required=True, type=Path, help="the run's shard folder (shards_summary.json, manifests, docs.parquet)")
    ap.add_argument("--raw", required=True, type=Path, help="folder with the raw packs' Parquet files (doc_id, url, source)")
    ap.add_argument("--raw-inventory", required=True, type=Path, help="frozen raw input_manifest.json (shards: path, pack_id, rows, sha256)")
    ap.add_argument("--reconcile", required=True, type=Path, help="reconcile_shards.py's reconcile_summary.json for this run")
    ap.add_argument("--expected-run-id", default=EXPECTED_RUN_ID,
                    help="required shard run ID; default: first-training-v1 (override explicitly for samples)")
    ap.add_argument("--approved-inputs", default=str(REPO / APPROVED),
                    help="the run's approved_inputs.json (dataset, revision and licence per pack); default: corpus-v1's")
    ap.add_argument("--out", default="out/attribution_v1", help="output folder inside the repository's out/")
    a = ap.parse_args(argv)
    out = (REPO / a.out).resolve() if not Path(a.out).is_absolute() else Path(a.out).resolve()
    if (REPO / "out").resolve() not in out.parents:
        raise SystemExit("ERROR: --out must be inside the repository's out/ folder (not committed)")
    try:
        s = build(a.shards, a.raw, out, a.reconcile, a.approved_inputs, a.raw_inventory, a.expected_run_id)
    except BuildError as e:
        raise SystemExit(f"ERROR: {e}")
    j = s["join"]
    print(f"{s['documents_written']:,} documents written in {s['run']['shards']} shards (run {s['run']['run_id']}); "
          f"{s['rows']:,} rows; missing {j['missing']}, conflict {j['conflict']}, duplicate {j['duplicate_identical']}"
          + (f"; reconcile in_shards {s['reconcile']['in_shards']:,}" if s["reconcile"] else "")
          + f"; url not in source data {s['url_not_in_source']:,}; no source {s['no_source']}"
          + f"; {'COMPLETE' if s['complete'] else 'NOT COMPLETE'}; artifact {s['file']}; {s['seconds']} s"
          + (f", peak {s['peak_rss_mb']:,} MB" if s["peak_rss_mb"] else "") + f" -> {out}")
    return 0 if s["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
