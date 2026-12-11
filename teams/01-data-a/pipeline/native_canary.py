#!/usr/bin/env python3
"""V9-PA-001: a capped canary of the SELECTED source on the deployed image, with a hash-bound raw receipt.

    python3 native_canary.py --stages STAGES.json --part PART --piece-bytes N --first-shard K --limit-mb M \
        --dict-dir D --encoder E --byte-table-dir B [--declared-drops DROPS.json] [--image-id ID] [--out RECEIPT.json]

One piece of the selected source (the part id names the file and the piece; the extraction stage is given `--piece-bytes N`, so the piece is capped) goes
through the selected stage list exactly as stream_v1.run_stages runs it in production: extraction first, then the cleaner and the writer with the native
encoder. The whole process tree's peak resident memory is sampled (memory_canary.run_measured), the rows after every stage are counted, and the receipt binds
the outcome to what ran: the source piece (its sha256 and the file's, as the extraction recorded them), the stage list as given and as run, the code of the
canary and of every script the stages run, the dictionary manifest, the encoder and the byte table listing, the interpreter and the image id, and the sha256
of the output tree. The receipt carries its own digest.

A stage that writes no rows fails; so does one that writes more rows than its input held, or fewer than its input held less the drops declared for it (the
declared-drops file, plus the drops the stage's own job_summary.json accounts for). A peak above the limit fails (exit 1). A measurement that was not really
observed, a limit that is not a finite number above zero, a missing asset or a stage list with no extraction stage (unless --allow-no-extraction) is refused before anything runs (exit 2).
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import memory_canary as mc  # noqa: E402

RUNNER = r'''
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import stream_v1 as sv
stages = json.load(open(sys.argv[2]))
part = json.loads(sys.argv[5])
out = sv.run_stages(part, Path(sys.argv[4]), Path(sys.argv[3]), stages)
print(json.dumps({"out": str(out)}))
'''


def cap_stages(stages, piece_bytes):
    """A copy of the stage list in which every stage that runs txt_to_part.py is given --piece-bytes: the cap is on the extraction, where the bytes enter."""
    out = []
    for st in stages:
        st = {**st, "cmd": list(st["cmd"])}
        if any(Path(a).name == "txt_to_part.py" for a in st["cmd"]) and "--piece-bytes" not in st["cmd"]:
            st["cmd"] += ["--piece-bytes", str(int(piece_bytes))]
        out.append(st)
    return out


def has_extraction(stages):
    return any(Path(a).name == "txt_to_part.py" for st in stages for a in st["cmd"])


def stage_rows(folder):
    """(rows, drops the stage's own accounting declares) of a stage output folder: shard manifests give doc_count, a job summary gives output_rows and the
    cleaner's drop count, otherwise Parquet rows and JSONL lines."""
    rows = drops = 0
    counted = False
    for f in sorted(Path(folder).rglob("*.json")):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(doc, dict) and isinstance(doc.get("doc_count"), int):
            rows, counted = rows + doc["doc_count"], True
        if f.name == "job_summary.json" and isinstance(doc, dict):
            for p in doc.get("parts", []):
                rows, counted = rows + int(p.get("output_rows", 0)), True
                drops += int((p.get("actions") or {}).get("drop", 0))
    if not counted:
        rows = mc._out_rows_digest(folder)[0]
    return rows, drops


def stage_problems(stages, rows, declared, own_drops):
    out = []
    for i, st in enumerate(stages):
        n, name = rows[i], st["name"]
        if not n:
            out.append(f"stage {name} wrote no rows")
        elif i:
            before = rows[i - 1]
            allowed = int(declared.get(name, 0)) + own_drops[i]
            if n > before:
                out.append(f"stage {name} wrote {n} rows from {before} input rows")
            elif n < before - allowed:
                out.append(f"stage {name} kept {n} of {before} rows with {allowed} drop(s) declared or accounted")
    return out


def _sha(path):
    return mc._sha_file(path)


def _maybe(path):
    try:
        return _sha(path) if path and Path(path).is_file() else None
    except OSError:
        return None


def identities(image_id):
    """The interpreter and libraries by version, all installed distributions by one hash, and the image id."""
    import importlib.metadata as md
    dists = sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata["Name"])
    try:
        import pyarrow
        pa_v = pyarrow.__version__
    except ImportError:
        pa_v = None
    return {"python": sys.version.split()[0], "pyarrow": pa_v, "dependencies_sha256": hashlib.sha256("\n".join(dists).encode()).hexdigest(),
            "dependencies": len(dists), "image_id": image_id}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", type=Path, required=True)
    ap.add_argument("--part", required=True, help="the part id: <pack>--<Hub path with / as __>--p<5 digits>")
    ap.add_argument("--piece-bytes", type=int, required=True, help="the cap: bytes of the source piece")
    ap.add_argument("--first-shard", type=int, required=True)
    ap.add_argument("--limit-mb", type=float, required=True)
    ap.add_argument("--dict-dir", type=Path, required=True)
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--byte-table-dir", type=Path, required=True)
    ap.add_argument("--pipeline-dir", type=Path, default=HERE.parents[1] / "02-data-b" / "pipeline")
    ap.add_argument("--declared-drops", type=Path, help="JSON {stage: rows the stage is declared to drop}")
    ap.add_argument("--image-id", default=os.environ.get("CANARY_IMAGE_ID"))
    ap.add_argument("--require-image-id", action="store_true")
    ap.add_argument("--allow-no-extraction", action="store_true", help="opt out of the extraction requirement: a stage list with no txt_to_part.py stage is otherwise refused (the selected source is a text piece). Only the tests' stand-in stages need this; the receipt records it")
    ap.add_argument("--work-root", type=Path, help="where the run's scratch folder is made (the cleaner takes only a named subfolder of ./out/, so the deployed run gives one there); removed afterwards")
    ap.add_argument("--min-samples", type=int, default=mc.MIN_SAMPLES)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)

    def refuse(msg):
        print(f"native_canary: {msg}", file=sys.stderr)
        return 2
    problem = mc.argument_problem(a.limit_mb, 1.0, a.min_samples)
    if problem:
        return refuse(problem)
    if a.piece_bytes < 1 or a.first_shard < 0:
        return refuse("--piece-bytes must be at least 1 and --first-shard not negative")
    if a.require_image_id and not a.image_id:
        return refuse("--require-image-id needs --image-id or CANARY_IMAGE_ID")
    assets = {"dictionary_manifest_sha256": _maybe(a.dict_dir / "MANIFEST.json"), "encoder_sha256": _maybe(a.encoder),
              "byte_table_listing_sha256": _maybe(a.byte_table_dir / "byte_table.sha256")}
    missing = [k for k, v in assets.items() if v is None]
    if missing:
        return refuse("missing native asset(s): " + ", ".join(missing))
    doc = json.loads(a.stages.read_text(encoding="utf-8"))
    stages = doc["stages"] if isinstance(doc, dict) else doc
    if not a.allow_no_extraction and not has_extraction(stages):
        return refuse("the stage list has no extraction stage (txt_to_part.py)")
    declared = json.loads(a.declared_drops.read_text()) if a.declared_drops else {}
    effective = cap_stages(stages, a.piece_bytes)
    part = {"part": a.part, "files": [], "first_shard": a.first_shard, "max_shards": 64}
    problems = []
    with tempfile.TemporaryDirectory(prefix="native_canary_", dir=a.work_root) as d:
        root = Path(d)
        raw, work = root / "raw", root / "work"
        raw.mkdir()
        work.mkdir()
        eff = root / "effective_stages.json"
        eff.write_text(json.dumps(effective), encoding="utf-8")
        rc, so, se, peak, seconds = mc.run_measured([sys.executable, "-I", "-c", RUNNER, str(a.pipeline_dir), str(eff), str(work), str(raw), json.dumps(part)])
        info = dict(mc.run_measured.last)
        valid = mc.measurement_valid(peak, info, a.min_samples)
        rec = {"schema": "native-canary-raw/1", "limit_mb": a.limit_mb, "cap": {"part": a.part, "piece_bytes": a.piece_bytes},
               "extraction_required": not a.allow_no_extraction, "stages_file_sha256": _sha(a.stages), "effective_stages_sha256": _sha(eff), "assets": assets,
               "peak_tree_rss_mb": peak, "seconds": round(seconds, 2), **info, "measurement_valid": valid, "stages": []}
        if rc != 0:
            logs = {f.name: f.read_text(errors="replace")[-600:] for f in sorted(work.glob("*.log"))}
            rec["stage_logs"] = logs
            problems.append(f"the selected stages failed: {se[-400:]}")
        else:
            rows, own = [], []
            for i, st in enumerate(effective):
                r, dr = stage_rows(work / f"{i:02d}-{st['name']}")
                rows.append(r)
                own.append(dr)
                rec["stages"].append({"stage": st["name"], "rows": r, "accounted_drops": dr})
            problems += stage_problems(effective, rows, declared, own)
            claim = work / f"00-{effective[0]['name']}" / "claim.json"
            if claim.is_file():
                c = json.loads(claim.read_text(encoding="utf-8"))
                p = c.get("piece", {})
                rec["source"] = {"piece_sha256": c.get("piece_sha256"), "file_sha256": p.get("file_sha256"), "start": p.get("start"), "end": p.get("end"),
                                 "revision": p.get("revision"), "hub_id": p.get("hub_id"), "file": p.get("file")}
            else:
                problems.append("the extraction stage left no claim.json: the source piece is not recorded")
            last = work / f"{len(effective) - 1:02d}-{effective[-1]['name']}"
            _, nbytes, digest = mc._out_rows_digest(last)
            rec.update(output_bytes=nbytes, output_tree_sha256=digest)
    if not valid:
        problems.append("the process tree was not really observed (too few samples, a long gap or a zero peak)")
    elif peak > a.limit_mb:
        problems.append(f"peak {peak} MiB is over the declared limit {a.limit_mb} MiB")
    code_files = {"native_canary.py": Path(__file__), "memory_canary.py": HERE / "memory_canary.py", "arrowtools.py": HERE / "arrowtools.py",
                  "stream_v1.py": a.pipeline_dir / "stream_v1.py"}
    for st in effective:
        for w in st["cmd"]:
            if w.endswith(".py") and Path(w).is_file():
                code_files.setdefault(Path(w).name, Path(w))
    rec["code_sha256"] = {k: _maybe(v) for k, v in sorted(code_files.items())}
    rec["identities"] = identities(a.image_id)
    rec["problems"] = problems
    rec["ok"] = not problems
    rec["receipt_sha256"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
    if a.out:
        a.out.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps(rec, indent=1, sort_keys=True))
    if not valid:
        return 2
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
