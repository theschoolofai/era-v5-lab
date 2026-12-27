"""The signing path alone (PartSigner.add + write) on a cleaned part: main's Python signer against the compiled signer of
section 3, and, when given, any kernel that hooks minhash_overlap.signature() through the environment (such as #2322's).

Run from the repository root (a main checkout), on Linux or WSL:

    python teams/01-data-a/jobs/logs/2026-12-10-signing-cost/bench_signer_path.py <cleaned part.parquet> [...] \
        --pack <pack id> --sigkernel <built sigkernel> [--native-lib <lib> --native-sha256 <sha>] [--repeats 3]

Each mode runs in its own fresh process (so no mode inherits another's state, environment or peak memory), --repeats
times, alternating. For each run it records the CPU seconds of PartSigner.add over every document, then of write(),
and the sha256 of every file written. It refuses to report a speed-up unless every mode wrote the same files as the
Python signer. Modes:

  python      main's PartSigner, NumPy signature() (MINHASH_NATIVE_* removed from the environment)
  sigkernel   kernel_signer.KernelPartSigner: the 5-gram hashing and MinHash in sigkernel; H1 key, digests, Pygments
              in Python
  native      main's PartSigner with MINHASH_NATIVE_LIB / MINHASH_NATIVE_SHA256 set (only with --native-lib): for a
              kernel that replaces minhash_overlap.signature() alone

Each run first names the backend it really uses and refuses (exit 1, no results written) when that is not the mode's
backend: native needs minhash_overlap's native hook (#2322's _native()) to return a loaded kernel whose library has the
sha256 given, so a checkout without that hook cannot time the Python signer as "native"; python and sigkernel need no
native kernel active. results.json records each mode's backend and the sha256 of the binary it ran.

This measures what #2322 measured (the per-document signing path), not the clean stage end to end: the clean job's
workers are fresh processes that import dedup/part_signature.py, so the clean stage cannot use the compiled signer
without a pipeline change. Section 3's clean-stage figures (2.3x to 1.6x on prose) remain fork-only.

Nothing is uploaded and no repository file is changed. Prints a table and writes --out/results.json (default:
out/bench_signer_path/, keep it outside the repository's tracked files).
"""
import argparse, hashlib, json, os, resource, shutil, statistics, subprocess, sys, tempfile, time  # noqa: E401
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE_ENV = ("MINHASH_NATIVE_LIB", "MINHASH_NATIVE_SHA256")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def active_backend(mode, mh, environ, sigkernel=None):
    """The backend this run really uses, or SystemExit: a mode never times another backend than its own.

    mh is the imported minhash_overlap. Its native hook (#2322's _native()) is the only way to know a native kernel is
    in use: without it, MINHASH_NATIVE_* change nothing and the "native" mode would time the Python signer."""
    hook = getattr(mh, "_native", None)
    active = hook() if hook is not None else None
    if mode == "native":
        if hook is None:
            sys.exit("native mode refused: this checkout's minhash_overlap has no native hook (#2322's _native()), so "
                     "MINHASH_NATIVE_LIB / MINHASH_NATIVE_SHA256 change nothing and the run would time the Python signer")
        if active is None:
            sys.exit("native mode refused: minhash_overlap's native hook loaded no kernel (MINHASH_NATIVE_LIB / "
                     "MINHASH_NATIVE_SHA256 not both set)")
        lib, want = environ.get("MINHASH_NATIVE_LIB", ""), environ.get("MINHASH_NATIVE_SHA256", "")
        got = file_sha256(lib)
        if got != want:
            sys.exit(f"native mode refused: {lib} has sha256 {got}, not the {want} given")
        return {"name": "native", "signature": "native kernel (minhash_overlap._native)", "library": lib,
                "library_sha256": got}
    if active is not None:
        sys.exit(f"{mode} mode refused: a native kernel is active (MINHASH_NATIVE_* leaked into this run)")
    if mode == "sigkernel":
        return {"name": "sigkernel", "signature": "sigkernel (5-gram hashing and MinHash)", "binary": sigkernel,
                "binary_sha256": file_sha256(sigkernel)}
    return {"name": "python", "signature": "NumPy (minhash_overlap.signature)",
            "native_hook": "present, no kernel loaded" if hook is not None else "absent on this checkout"}


def child(args):
    """One timed run in this (fresh) process; prints one JSON line."""
    sys.path.insert(0, str(HERE))
    import kernel_signer as ks          # puts dedup/ on sys.path
    import part_signature as ps
    import minhash_overlap as mh        # the module whose signature() a native kernel replaces
    import pyarrow.parquet as pq
    backend = active_backend(args.mode, mh, os.environ, args.sigkernel)   # before any timing: refuse a wrong backend
    texts = pq.read_table(args.child, columns=["text"]).column("text").to_pylist()
    spool = Path(tempfile.mkdtemp(prefix="bench-spool-"))
    if args.mode == "sigkernel":
        signer = ks.KernelPartSigner({}, spool_dir=spool, binary=args.sigkernel)
    else:
        signer = ps.PartSigner({}, spool_dir=spool)
    cpu = time.process_time
    t0 = cpu()
    for row, text in enumerate(texts):
        signer.add(row, args.pack, str(row), text or "")
    t_add = cpu() - t0
    root = Path(tempfile.mkdtemp(prefix="bench-sig-"))
    try:
        t0 = cpu()
        rec = signer.write(root, f"train/{args.pack}/part-00000.parquet", "train", args.pack, "0" * 64)
        t_write = cpu() - t0
    finally:                        # the files are hashed in rec; a part's hashes can be GBs, so keep nothing
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(spool, ignore_errors=True)
    # sigkernel's own CPU is in a child process: count it too, so the comparison is total CPU per part
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(json.dumps({"backend": backend, "documents": len(texts), "text_bytes": sum(len((t or "").encode("utf-8")) for t in texts),
                      "add_cpu": t_add, "write_cpu": t_write, "kernel_cpu": kids.ru_utime + kids.ru_stime,
                      "files": rec["files"]}))


def run_mode(part, mode, args):
    env = {k: v for k, v in os.environ.items() if k not in NATIVE_ENV}
    if mode == "native":
        env.update(MINHASH_NATIVE_LIB=args.native_lib, MINHASH_NATIVE_SHA256=args.native_sha256)
    argv = [sys.executable, "-B", str(Path(__file__).resolve()), "--child", str(part), "--mode", mode,
            "--pack", args.pack]
    if mode == "sigkernel":
        argv += ["--sigkernel", args.sigkernel]
    p = subprocess.run(argv, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        sys.exit(f"{mode} run on {Path(part).name} failed (exit {p.returncode}):\n{p.stderr[-4000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", help="cleaned parts (.parquet with a text column)")
    ap.add_argument("--pack", required=True, help="the pack id (decides prose or code, and the code lexer)")
    ap.add_argument("--sigkernel", help="a built sigkernel binary (cargo build --release in sigkernel/)")
    ap.add_argument("--native-lib", help="a kernel library for MINHASH_NATIVE_LIB (adds the native mode)")
    ap.add_argument("--native-sha256", help="its sha256, for MINHASH_NATIVE_SHA256")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="out/bench_signer_path")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--mode", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args)
    if not args.parts:
        ap.error("give at least one cleaned part")
    if bool(args.native_lib) != bool(args.native_sha256):
        ap.error("--native-lib and --native-sha256 go together")
    modes = ["python"] + (["sigkernel"] if args.sigkernel else []) + (["native"] if args.native_lib else [])
    if len(modes) == 1:
        ap.error("give --sigkernel and/or --native-lib: there is nothing to compare")
    if args.sigkernel:
        args.sigkernel = str(Path(args.sigkernel).resolve())
    results = []
    for part in args.parts:
        runs = {m: [] for m in modes}
        for _ in range(args.repeats):
            for m in modes:
                runs[m].append(run_mode(part, m, args))
        backends = {m: rs[0]["backend"] for m, rs in runs.items()}
        if any(r["backend"] != backends[m] for m, rs in runs.items() for r in rs):
            sys.exit(f"a mode changed backend between its repeats on {Path(part).name}: {backends}")
        ref = runs["python"][0]["files"]
        same = {m: all(r["files"] == ref for r in rs) for m, rs in runs.items()}
        total = {m: statistics.median(r["add_cpu"] + r["write_cpu"] + r["kernel_cpu"] for r in rs) for m, rs in runs.items()}
        row = {"part": Path(part).name, "sha256": hashlib.sha256(Path(part).read_bytes()).hexdigest(),
               "documents": ref and runs["python"][0]["documents"], "text_mb": runs["python"][0]["text_bytes"] / 1e6,
               "backends": backends,
               "median_cpu_seconds": {m: round(v, 2) for m, v in total.items()}, "same_files_as_python": same,
               "speedup_vs_python": {m: (round(total["python"] / v, 2) if same[m] else None) for m, v in total.items()},
               "runs": {m: [{k: round(v, 3) for k, v in r.items() if k not in ("files", "backend")} for r in rs]
                        for m, rs in runs.items()}}
        results.append(row)
        print(f"{row['part']}  {row['documents']} docs, {row['text_mb']:.1f} MB text, pack {args.pack}")
        for m in modes:
            b = backends[m]
            print(f"  {m:<10} backend {b['name']}" + (f", sha256 {b.get('library_sha256') or b.get('binary_sha256')}"
                                                       if b["name"] != "python" else f" ({b['native_hook']})"))
        for m in modes:
            sp = row["speedup_vs_python"][m]
            print(f"  {m:<10} {total[m]:8.2f} s CPU (median of {args.repeats})   "
                  f"{'same files' if same[m] else 'FILES DIFFER'}   {('%.2fx' % sp) if sp else '-'}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"pack": args.pack, "repeats": args.repeats, "parts": results},
                                                  indent=1) + "\n")
    if not all(all(r["same_files_as_python"].values()) for r in results):
        sys.exit("a mode wrote files that differ from the Python signer's: its timing is not a valid comparison")


if __name__ == "__main__":
    main()
