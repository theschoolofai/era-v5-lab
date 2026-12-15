"""Profile the clean stage (clean_job.process_part, run-of-record settings: MinHash off, audit_samples 5) on slices of
real sample parts. Usage: python bench_clean.py REPO SAMPLE_ROOT OUT [--rows N] [--profile] [--packs a,b]"""
import argparse, cProfile, hashlib, io, json, pstats, shutil, sys, time
from pathlib import Path

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("repo", type=Path)
ap.add_argument("sample", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--rows", type=int, default=5000)
ap.add_argument("--packs", default="en-dclm,code-python,ind-hi-fw2,math-finemath,sci-finepdfs")
ap.add_argument("--profile", action="store_true")
ap.add_argument("--clean", default="teams/01-data-a/spec_v1_5/clean.py")
a = ap.parse_args()

sys.path.insert(0, str(a.repo / "teams/01-data-a/pipeline"))
import clean_job  # noqa: E402

path = a.repo / a.clean
clean_job.load_clean(path, hashlib.sha256(path.read_bytes()).hexdigest())

slices = a.out / "slices"
slices.mkdir(parents=True, exist_ok=True)
results = {}
for pack in a.packs.split(","):
    src = a.sample / "train" / pack / "part-00000.parquet"
    sl = slices / f"{pack}-{a.rows}.parquet"
    if not sl.exists():
        pf = pq.ParquetFile(src)
        t = pf.read_row_groups(list(range(pf.num_row_groups))[:8]).slice(0, a.rows)
        pq.write_table(t, sl)
    rows = pq.ParquetFile(sl).metadata.num_rows
    nbytes = sum(len(x.encode()) for x in pq.read_table(sl, columns=["text"]).column(0).to_pylist())
    shard = {"path": f"train/{pack}/part.parquet", "pack_id": pack, "split": "train", "rows": rows,
             "sha256": hashlib.sha256(sl.read_bytes()).hexdigest()}
    out = a.out / "run" / pack
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    prof = cProfile.Profile() if a.profile else None
    t0 = time.perf_counter()
    if prof: prof.enable()
    clean_job.process_part(sl, shard, out, 128, audit_samples=5, minhash=None)
    if prof: prof.disable()
    dt = time.perf_counter() - t0
    digest = hashlib.sha256((out / shard["path"]).read_bytes()).hexdigest()
    rep = json.loads((out / "reports" / (shard["path"] + ".json")).read_text(encoding="utf-8"))
    for k in ("seconds", "peak_rss_mib", "peak_rss_mb", "started", "finished"):
        rep.pop(k, None)
    rep_digest = hashlib.sha256(json.dumps(rep, sort_keys=True).encode()).hexdigest()
    results[pack] = {"rows": rows, "MB": round(nbytes / 1e6, 2), "seconds": round(dt, 2), "MB/s": round(nbytes / 1e6 / dt, 3), "out_sha256": digest, "report_sha256": rep_digest}
    print(pack, results[pack], flush=True)
    if prof:
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("tottime").print_stats(25)
        (a.out / f"profile-{pack}.txt").write_text(s.getvalue(), encoding="utf-8")
(a.out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
