#!/usr/bin/env python3
"""Build ../notebook.ipynb: Granite 3.0 3B-A800M Q6_K check-3 rebuild (guard test only, no benchmark scoring).

Setup, CUDA wheel + evaluation venv, and bf16 conversion cells are taken UNCHANGED from the eval_wide notebook built
from upstream/main (teams/12-quantization/eval_wide/build_notebook.py, notebook version b8a11b4740b1), so nothing
differs from the earlier runs. Usage: python build_notebook.py <eval_wide.ipynb built from upstream/main>
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
src_nb = json.load(open(sys.argv[1]))


def pick(marker):
    hits = [c for c in src_nb["cells"] if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, (marker, len(hits))
    return hits[0]


def code(text):
    lines = text.strip("\n").split("\n")
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def md(text):
    lines = text.strip("\n").split("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


diag_src = (HERE / "check3_diag.py").read_text()

CELLS = [
md("""
# G12: Granite 3.0 3B-A800M Q6_K, check 3 rebuilt and re-run (Kaggle)

Answer to TSAI's request on PR #998 (29 Nov): rebuild Granite Q6_K once from the same base revision, run check 3 of the
guard test again, record both values and the build hashes; if it still misses, report the check-3 gap per position.
Q6_K stays out of the ship table either way.

**Runs only:** setup, bf16 conversion, quantization (bf16, Q6_K, Q6_K a second time, Q5_K_M, Q4_K_M), the guard test
`test_llamacpp_lm.py` on each (default settings except `EVAL_GUARD_CHECK4=warn`), and a per-position diagnostic of
check 3. **No benchmark is downloaded or scored** (no MMLU, ARC, MILU, Belebele); the guard uses its own easy prompt.
"""),
code("""
# --- settings: the same pins as the eval_wide runs on this model -------------------------------------------------
FORMATS   = ["bf16", "Q6_K", "Q5_K_M", "Q4_K_M"]   # built in this order; "Q6_K" is also quantized a second time (REBUILD_Q6K_TWICE)
REBUILD_Q6K_TWICE = True       # a second llama-quantize of the same bf16 file: do the two Q6_K files have the same sha256?
CPU_CONTROL = True             # the diagnostic once more with n_gpu_layers=0 (CPU), same GGUF: is the gap a GPU-kernel effect?
RUN_BY    = "sourav-dhar"
GUARD     = {"EVAL_GUARD_CHECK4": "warn"}   # the only change to the guard's defaults, so check 4 does not stop the run
N_CTX     = 4096               # n_ctx of the scoring runs; the guard test fixes its own (512)
BASE      = "bf16"
MODEL, REVISION = "ibm-granite/granite-3.0-3b-a800m-base", "142d2c8e3f7fb8844011cfa5565f0e520f0824b9"
LLAMA_TAG = "b11669"
LLAMA_CPP_PYTHON = "0.3.36"
DRIVE_DIR = "/content/drive/MyDrive/era-v5-g12/eval_wide"   # unused on Kaggle; kept for the shared setup cell
BF16_FALLBACK_GPU_LAYERS = 12  # unused here; kept because the shared setup cell records it
LIMIT = None
NOTEBOOK_VERSION = "b8a11b4740b1-q6check3"   # eval_wide notebook b8a11b4740b1 (its shared cells) + this diagnostic
SEED = 42                      # llamacpp_lm.py's default seed, used by the guard and the diagnostic
assert all(f in {"bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"} for f in FORMATS), FORMATS
"""),
pick("LOCAL_TEST = bool(os.environ"),          # environment, folders, sh()  (unchanged from eval_wide)
pick("# the evaluation code, embedded by build_notebook.py"),   # llamacpp_lm.py, test_llamacpp_lm.py, ... (unchanged)
code('''
# the diagnostic script, embedded by build_notebook.py; no dataset, no benchmark task configs
DIAG_SRC = ''' + json.dumps(diag_src) + '''
open(f"{CODE}/check3_diag.py", "w").write(DIAG_SRC)
sys.path.insert(0, CODE)
HF_HOME = os.path.expanduser("~/.cache/huggingface")      # baseline for the "no benchmark item fetched" check at the end
DATASET_DIRS_BEFORE = set(glob.glob(f"{HF_HOME}/hub/datasets--*")) | set(glob.glob(f"{HF_HOME}/datasets/*"))
print("wrote check3_diag.py to", CODE)
'''),
pick("llama-cpp-python with CUDA"),            # CUDA wheel + evaluation venv  (unchanged)
pick("bf16 GGUF: the llama.cpp converter"),    # llama-quantize build + bf16 conversion (unchanged)
code('''
# every GGUF: quantize (output tensor Q8_0 below 8 bits, as eval_wide / quantize_eval.py), sha256 + size, guard test, check-3 diagnostic
import hashlib, shlex
import guard_status
RES = f"{OUT}/check3"; os.makedirs(RES, exist_ok=True)
ENV["guard_overrides"] = GUARD; ENV["files"] = {}
ENV["llama_cpp_commit"] = subprocess.run(f"git -C {WORK}/llama.cpp rev-parse HEAD", shell=True, capture_output=True, text=True).stdout.strip()
ENV["llama_cpp_tag"] = LLAMA_TAG
ENV["nvidia_smi"] = subprocess.run("nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv", shell=True,
                                   capture_output=True, text=True).stdout.strip()
ENV["nvcc"] = subprocess.run("nvcc --version | tail -2", shell=True, capture_output=True, text=True).stdout.strip()
ENV["cpu"] = subprocess.run("grep -m1 'model name' /proc/cpuinfo; nproc", shell=True, capture_output=True, text=True).stdout.strip()
save_env()

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()

def try_sh(cmd, log):
    """sh() that reports failure instead of stopping the notebook (a guard test that fails exits non-zero)."""
    try:
        sh(cmd, log=log); return True
    except RuntimeError as e:
        print("(continues)", e); return False

# label -> (format, file). "Q6_K_rebuild2" is a second llama-quantize of the same bf16 file.
targets = []
for fmt in FORMATS:
    targets.append((fmt, fmt, BF16 if fmt == "bf16" else f"{WORK}/{NAME}-{fmt}.gguf"))
    if fmt == "Q6_K" and REBUILD_Q6K_TWICE:
        targets.append(("Q6_K_rebuild2", "Q6_K", f"{WORK}/{NAME}-Q6_K-rebuild2.gguf"))

results = []
for label, fmt, gguf in targets:
    t0 = time.time()
    if not os.path.exists(gguf):
        extra = "" if fmt == "Q8_0" else "--output-tensor-type q8_0"
        sh(f"{QUANTIZE} {extra} {BF16} {gguf} {fmt}", log=f"{OUT}/logs/quantize_{label}.log")
    rec = {"label": label, "format": fmt, "gguf": os.path.basename(gguf), "size_bytes": os.path.getsize(gguf), "gguf_sha256": sha256(gguf)}
    print(f"{label}: {rec['size_bytes']} bytes, sha256 {rec['gguf_sha256']}")
    guard_env = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in GUARD.items())
    glog = f"{OUT}/logs/test_llamacpp_lm_{label}.log"
    rec["guard_exit_ok"] = try_sh(f"cd {CODE} && env {guard_env} {EVAL_PY} test_llamacpp_lm.py {gguf}", glog)
    parsed = guard_status.parse_guard_log(open(glog, errors="replace").read(), GUARD)
    text = open(glog, errors="replace").read()
    rec.update({"check3_value": parsed["cache_diff"], "check3_limit": 0.05,
                "check3_pass": parsed["cache_diff"] is not None and not any(l.startswith("FAIL 3") for l in text.splitlines()),
                "check4_warning": [w for w in parsed["warnings"] if w.startswith("4.")],
                "guard_result": parsed["result"], "guard_line": parsed["line"],
                "guard_settings": GUARD, "guard_failures": [l for l in text.splitlines() if l.startswith("FAIL")]})
    rec["diag_gpu_ok"] = try_sh(f"cd {CODE} && {EVAL_PY} check3_diag.py {gguf} --format {label} --out {RES} --n-gpu-layers -1 --tag gpu",
                                f"{OUT}/logs/check3_diag_{label}_gpu.log")
    rec["wall_clock_s"] = round(time.time() - t0)
    results.append(rec); ENV["files"][label] = rec; save_env()
    json.dump(rec, open(f"{RES}/result_{label}.json", "w"), indent=1)

# the same diagnostic on the CPU (n_gpu_layers=0), after every GPU result is safe; each run is time-limited
if CPU_CONTROL:
    for label, fmt, gguf in targets:
        ok = try_sh(f"cd {CODE} && timeout 1500 {EVAL_PY} check3_diag.py {gguf} --format {label} --out {RES} --n-gpu-layers 0 --tag cpu",
                    f"{OUT}/logs/check3_diag_{label}_cpu.log")
        ENV["files"][label]["diag_cpu_ok"] = ok; save_env()
'''),
code('''
# results: one JSON, one merged per-position CSV, an item-free check, the environment, everything under the output folder
import csv as _csv
ref_26nov = {"bf16": 0.0434, "Q6_K": 0.0784, "Q5_K_M": 0.0498, "Q4_K_M": 0.0424}   # RESULTS.md section 6 (bf16/Q4_K_M: 23 Nov; Q6_K/Q5_K_M: 26 Nov)
for rec in results:
    for mode in ("gpu", "cpu"):
        p = f"{RES}/check3_diag_{rec['label']}_{mode}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            rec[f"diag_{mode}"] = {k: d[k] for k in ("check3_value_reproduced", "worst_prompt_id", "worst_prompt_n_cont_tokens",
                                                       "worst_position_in_worst_prompt", "per_prompt_check3_quantity",
                                                       "max_continuation_position_abs_diff_any_prompt",
                                                       "max_context_position_abs_diff_any_prompt", "noise_floor")}
    rec["earlier_run_check3"] = ref_26nov.get(rec["format"])
json.dump({"model": MODEL, "revision": REVISION, "llama_cpp_tag": LLAMA_TAG, "llama_cpp_commit": ENV["llama_cpp_commit"],
           "llama_cpp_python": LLAMA_CPP_PYTHON, "n_ctx_guard": 512, "seed": SEED, "gpu": ENV.get("gpu"), "files": results},
          open(f"{OUT}/check3_results.json", "w"), indent=1)

rows = []
for p in sorted(glob.glob(f"{RES}/check3_positions_*.csv")):
    rows += list(_csv.DictReader(open(p)))
if rows:
    with open(f"{OUT}/check3_positions_all.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# evidence that no benchmark item was fetched: no datasets cache, no dataset repos in the hub cache, no scoring script run
dataset_dirs_after = set(glob.glob(f"{HF_HOME}/hub/datasets--*")) | set(glob.glob(f"{HF_HOME}/datasets/*"))
ENV["no_benchmark_items"] = {"dataset_dirs_before": sorted(DATASET_DIRS_BEFORE),
                             "dataset_dirs_created_by_this_run": sorted(dataset_dirs_after - DATASET_DIRS_BEFORE),
                             "scripts_run": ["convert_hf_to_gguf.py", "llama-quantize", "test_llamacpp_lm.py", "check3_diag.py"],
                             "run_wide_gguf_run": False, "tasks": []}
ENV["finished"] = datetime.datetime.now().isoformat(timespec="seconds"); save_env()
print(json.dumps(ENV["no_benchmark_items"]))
print()
print(f"{'file':16} {'size':>12} {'sha256':18} {'check 3':>8} {'limit':>6} {'pass':>5} {'earlier':>8}  GPU diag  CPU diag")
for r in results:
    g, c = r.get("diag_gpu", {}).get("check3_value_reproduced"), r.get("diag_cpu", {}).get("check3_value_reproduced")
    print(f"{r['label']:16} {r['size_bytes']:12d} {r['gguf_sha256'][:16]:18} {r['check3_value']!s:>8} {r['check3_limit']:>6} "
          f"{r['check3_pass']!s:>5} {r['earlier_run_check3']!s:>8}  {g!s:>8}  {c!s}")
print()
print("llama.cpp", LLAMA_TAG, ENV["llama_cpp_commit"], "| llama-cpp-python", LLAMA_CPP_PYTHON, "|", ENV.get("gpu", "").replace(chr(10), " + "))
for lab in ("Q6_K", "Q6_K_rebuild2"):
    r = next((x for x in results if x["label"] == lab), None)
    if r: print(lab, "check-3 gap per position (worst request):", json.dumps(r.get("diag_gpu", {}).get("worst_position_in_worst_prompt")))
shutil.copytree(f"{OUT}/logs", f"{RES}/logs", dirs_exist_ok=True)
print("outputs under", OUT)
'''),
]

nb = {"cells": CELLS, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU"}}
for i, c in enumerate(nb["cells"]):
    c.setdefault("id", f"c{i:02d}")
out = HERE.parent / "notebook.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n")
print("wrote", out)
