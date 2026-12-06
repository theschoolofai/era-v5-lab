"""Run fp8_bench.py on one Modal GPU, one shape per process, saving each shape's JSONL to a Modal Volume as it is
written, then copy the files into raw/.

The GPU class is read from the environment variable GPU_CLASS, the value of the `gpu=` argument of Modal's functions; no GPU
name is written in this file. Every command needs it, and the local side stops at once if it is not set.

  GPU_CLASS=<class> modal run --detach modal_fp8_bench.py::main --smoke --prefix gpu<GB>   # check the image and every arm, a few minutes
  GPU_CLASS=<class> modal run --detach modal_fp8_bench.py::main --tag full --prefix gpu<GB>   # full sweep (add --fast-accum-both on an sm_90 GPU)
  modal volume get g5-fp8-results <run_id> raw/                 # if the local client stopped before the copy
  GPU_CLASS=<class> modal run modal_fp8_bench.py::nan_repro --prefix gpu<GB>   # nan_repro.py: non-finite dW from poisoned memory

--prefix is the start of the run id and of the raw file name (default `gpu`): give the memory size of the card class, for example
`gpu80`, so the file name carries no GPU model. --detach keeps the run going if this machine disconnects; the Volume keeps every
row written so far.
Pins: torch 2.14.1+cu130 (the dry run 2 manifest's torch), torchao 0.18.0, Python 3.12.
"""

import json
import os
import pathlib
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
TORCH = "2.14.1"
TORCHAO = "0.18.0"
# Modal's name for the GPU class, read from the environment: no GPU name is written in this file. The container imports this
# file again (modal.is_local() is False there) and gets the value through the image environment below.
GPU_CLASS = os.environ.get("GPU_CLASS", "")
if not GPU_CLASS and modal.is_local():
    raise SystemExit("modal_fp8_bench.py: set the environment variable GPU_CLASS to the Modal GPU class to run on (the `gpu=` "
                     "argument of Modal's functions), for example `GPU_CLASS=<class> modal run modal_fp8_bench.py::main --smoke`. "
                     "Nothing was launched.")
SHAPES = ["T2-dryrun2", "Qwen3-30B-A3B", "MiniMax-M2", "Qwen3-235B-A22B", "DeepSeek-V3", "A1-design", "B3-design",
          "T2-dense-fastpath"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(f"torch=={TORCH}", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install(f"torchao=={TORCHAO}", "numpy")
    .env({"GPU_CLASS": GPU_CLASS})  # the container imports this file again
    .add_local_file(HERE / "fp8_bench.py", "/root/fp8_bench.py")
    .add_local_file(HERE / "nan_repro.py", "/root/nan_repro.py")
)
app = modal.App("g5-fp8-expert-matmuls", image=image)
vol = modal.Volume.from_name("g5-fp8-results", create_if_missing=True)


@app.function(gpu=GPU_CLASS, timeout=3 * 3600, volumes={"/vol": vol})
def bench(argv: list, run_id: str, shapes: list, ms_each: list = None) -> dict:
    """Run each shape in its own process (a crash loses one shape), committing the Volume after each.

    ms_each: run each (shape, M) pair in its own process instead (`--ms M`), so every M gets a fresh compile and
    fresh Triton autotuning; files are then named <shape>__M<M>.jsonl.
    """
    import subprocess
    import sys

    folder = pathlib.Path("/vol") / run_id
    folder.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    jobs = [(shape, None) for shape in shapes] if not ms_each else [(s, m) for s in shapes for m in ms_each]
    for shape, m in jobs:
        out = folder / (f"{shape}.jsonl" if m is None else f"{shape}__M{m}.jsonl")
        extra = [] if m is None else ["--ms", str(m)]
        ts = time.time()
        r = subprocess.run([sys.executable, "/root/fp8_bench.py", "--out", str(out), "--only", shape, *argv, *extra],
                           capture_output=True, text=True)
        entry = {"shape": shape, "M": m, "rc": r.returncode, "seconds": round(time.time() - ts, 1),
                 "stdout": r.stdout[-3000:], "stderr": r.stderr[-6000:]}
        log.append(entry)
        (folder / "log.json").write_text(json.dumps(log, indent=1))
        vol.commit()
        print(f"[{time.time() - t0:7.0f}s] {shape} M {m}: rc {r.returncode}, {entry['seconds']} s", flush=True)
    return {"seconds": time.time() - t0, "log": log,
            "files": {p.name: p.read_text() for p in folder.glob("*.jsonl")}}


@app.local_entrypoint()
def main(prefix: str = "gpu", smoke: bool = False, arms: str = "", shapes: str = "", only: str = "", tag: str = "",
         no_compile: bool = False, compile_mode: str = "dynamic", fast_accum_both: bool = False, ms: str = "",
         skip_gemm: bool = False, skip_numerics: bool = False, coverage_only: bool = False):
    argv = []
    if coverage_only:
        argv.append("--coverage-only")
    if ms:
        argv += ["--ms", ms]
    if skip_gemm:
        argv.append("--skip-gemm")
    if skip_numerics:
        argv.append("--skip-numerics")
    if smoke:
        argv.append("--smoke")
    if arms:
        argv += ["--arms", arms]
    if shapes:
        argv += ["--shapes", *shapes.split(",")]
    if no_compile:
        argv.append("--no-compile")
    else:
        argv += ["--compile", compile_mode]
    if fast_accum_both:
        argv.append("--fast-accum-both")
    run_shapes = only.split(",") if only else (["T2-dryrun2", "Qwen3-30B-A3B"] if smoke else
                                               SHAPES + [s.split(":")[0] for s in shapes.split(",") if s])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_id = f"{prefix}-{'smoke-' if smoke else ''}{tag + '-' if tag else ''}{stamp}"
    print(f"run {run_id}: shapes {run_shapes}, args {argv}")
    t0 = time.time()
    res = bench.remote(argv, run_id, run_shapes)
    wall = time.time() - t0
    raw = HERE / "raw"
    raw.mkdir(exist_ok=True)
    rows = []
    for shape in run_shapes:  # one file per run, shapes in order
        rows.append(res["files"].get(f"{shape}.jsonl", ""))
    (raw / f"{run_id}.jsonl").write_text("".join(r if r.endswith("\n") or not r else r + "\n" for r in rows))
    (raw / f"{run_id}.log").write_text(json.dumps(res["log"], indent=1))
    print(f"bench {res['seconds']:.0f} s, wall {wall:.0f} s; wrote raw/{run_id}.jsonl")
    for e in res["log"]:
        print(f"  {e['shape']}: rc {e['rc']}, {e['seconds']} s")
        if e["rc"]:
            print(e["stderr"][-2000:])


@app.function(gpu=GPU_CLASS, timeout=1800)
def nan_repro_fn() -> str:
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "/root/nan_repro.py"], capture_output=True, text=True)
    return r.stdout + (f"\nrc {r.returncode}\n{r.stderr[-3000:]}" if r.returncode else "")


@app.local_entrypoint()
def nan_repro(prefix: str = "gpu"):
    """GPU_CLASS=<class> modal run modal_fp8_bench.py::nan_repro --prefix gpu<GB>  (writes raw/nan-repro-<prefix>-<stamp>.jsonl)"""
    text = nan_repro_fn.remote()
    raw = HERE / "raw"
    raw.mkdir(exist_ok=True)
    path = raw / f"nan-repro-{prefix}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    path.write_text(text)
    print(text)
    print(f"wrote raw/{path.name}")
