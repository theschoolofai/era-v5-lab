#!/usr/bin/env python3
"""Build g10_short_chain.ipynb (Kaggle): TSAI's 30 Nov rehearsal for Team 10 on a small public model, short runs.

    python build_notebook.py

SFT with three methods (full, LoRA, Deletion Tuning) on one small slice, then RL from each arm, on Qwen/Qwen2.5-Coder-0.5B. The
trainers are Team 10's own (`sft/bench/train.py`, `rl-loop/train.py`, cloned from the week 5 branch and recorded by commit); this
repository's part is the glue: the input fetch with hashes, the slice builder, the held-out eval and the runner and its report
(run_short_chain.py). The notebook embeds its own copy of the glue code, so it runs without a branch being pushed.
"""
from __future__ import annotations

import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {n: HERE / n for n in ("fetch_inputs.py", "make_dolly_slice.py", "eval_nll.py", "run_short_chain.py")}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


CELLS = [
md("""
# G10 short chain: SFT (full, LoRA, DT) then RL, on a small public model (Kaggle)

TSAI, 30 Nov: run the SFT comparison and the DT-then-RL rehearsal on a small public model with SHORT runs; enough steps to show the
loop works end to end (loss falls, checkpoints save and restore, the score files are written). This notebook runs
`Qwen/Qwen2.5-Coder-0.5B` through Team 10's own trainers: `sft/bench/train.py` for full, LoRA and DT on one small Dolly slice in
Qwen's chat template (loss on assistant tokens only), then `rl-loop/train.py` (objective_v1, toy verifiable task) from the base model
and from each arm, each RL run in two legs (stop at half, resume from the saved state).

**Read first**
- A public stand-in: general instructions (no code, no Indic share), a small slice, one seed. It shows the harness works; it is not a result about which method is better.
- The model is dense, so there is **no router to freeze**: the RL loop records `dense model: no router` and the report says so.
- Text bits per byte is WikiText-2 test, not G5's private held-out v1. The RL task is the toy parity-style task, not code or math.

**Kaggle:** Accelerator **GPU T4 x2** (one GPU is used), Internet **on**, no token needed (public model and data). **Smoke first** (`SMOKE = True`,
about 15 minutes), then **restart the session**, set `SMOKE = False` and run all cells (about 1 to 2 hours, an estimate).
"""),
code("""
# --- settings -----------------------------------------------------------------------------------------------
RUN_BY        = ""                       # <-- your GitHub handle, recorded with the results
SMOKE         = True                     # True: tiny sizes to test the pipeline. False: the real short run
MODEL         = "Qwen/Qwen2.5-Coder-0.5B"
REVISION      = "8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301"
DOLLY_REVISION    = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
G10_REPO, G10_REF = "https://github.com/saitej123/era-v5-lab", "g10-week5-post-training"
G10_COMMIT    = "08092b4f7608e002b4e1bd08f2dfb49496f8781c"   # the trainers pinned: tip of g10-week5-post-training on 30 Nov 05:31Z (has #199). None = the tip of G10_REF (recorded either way)
SEED          = 1
N_TRAIN, N_EVAL, MAX_TOKENS = (200, 40, 256) if SMOKE else (2000, 200, 512)
STEPS, BATCH  = (10, 4) if SMOKE else (150, 8)          # equal optimizer steps for every SFT arm
MICRO_TOKENS  = 4096 if SMOKE else 2048              # tokens per micro-batch: memory only (the update is the same); full FT at 512-token rows needs <= 2048 on a 15 GB T4
RL_STEPS      = 4 if SMOKE else 30
TORCH         = "torch==2.11.0"          # CUDA 12.6 build, from the PyTorch index below
TORCH_INDEX   = "https://download.pytorch.org/whl/cu126"
NOTEBOOK_VERSION = "__NOTEBOOK_VERSION__"
assert G10_COMMIT is None or (len(G10_COMMIT) == 40 and all(c in "0123456789abcdef" for c in G10_COMMIT)), G10_COMMIT
"""),
code("""
import datetime, json, os, shutil, subprocess, sys, time
from pathlib import Path
KAGGLE = Path("/kaggle").exists()
WORK = Path("/kaggle/tmp/g10_short" if KAGGLE else "/content/g10_short")
OUT = Path("/kaggle/working" if KAGGLE else "/content") / ("g10_short_out" + ("_smoke" if SMOKE else ""))
CODE = WORK / "code"
for d in (WORK, OUT, OUT / "logs", CODE):
    d.mkdir(parents=True, exist_ok=True)

def sh(cmd, log=None):
    print("$", cmd, flush=True)
    full = f"set -o pipefail; ( {cmd} ) 2>&1" + (f" | tee -a {log}" if log else "")
    rc = subprocess.run(full, shell=True, executable="/bin/bash").returncode
    if rc != 0:
        raise RuntimeError(f"command failed (exit {rc}): {cmd}" + (f"; see {log}" if log else ""))

GPUS = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
print(GPUS)
sh("curl -fsS -o /dev/null https://huggingface.co || (echo 'NO INTERNET: turn it on in the notebook settings' && false)")
# Team 10's trainers, from the week 5 branch (only teams/10-post-training), recorded by commit
G10 = WORK / "era-v5-lab"
if not G10.exists():
    sh(f"git clone -q --depth 1 --filter=blob:none --sparse --branch {G10_REF} {G10_REPO} {G10} && git -C {G10} sparse-checkout set teams/10-post-training")
    if G10_COMMIT:
        sh(f"git -C {G10} fetch -q --depth 1 origin {G10_COMMIT} && git -C {G10} checkout -q {G10_COMMIT}")
COMMIT = subprocess.run(f"git -C {G10} rev-parse HEAD", shell=True, capture_output=True, text=True).stdout.strip()
if G10_COMMIT and COMMIT != G10_COMMIT:
    raise RuntimeError(f"checkout is {COMMIT}, not the pinned {G10_COMMIT}")
TEAM10 = G10 / "teams/10-post-training"
ENV = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "run_by": RUN_BY, "notebook_version": NOTEBOOK_VERSION, "gpu": GPUS,
       "g10_repo": G10_REPO, "g10_ref": G10_REF, "g10_commit": COMMIT, "smoke": SMOKE,
       "settings": {k: globals()[k] for k in ("MODEL", "REVISION", "DOLLY_REVISION", "WIKITEXT_REVISION", "SEED", "N_TRAIN", "N_EVAL", "MAX_TOKENS", "STEPS", "BATCH", "MICRO_TOKENS", "RL_STEPS")}}
def save_env():
    json.dump(ENV, open(f"{OUT}/environment.json", "w"), indent=1)
save_env(); print("G10 commit", COMMIT)
"""),
"__SOURCE_CELL__",
code("""
# one venv with pinned packages (Kaggle's own torch can fail to import); the GPU must be visible to it
VENV = WORK / "venv"; VPY = f"env -u PYTHONPATH {VENV}/bin/python"
if not (VENV / ".ready").exists():
    sh(f"rm -rf {VENV} && pip install -q uv==0.13.6 && uv venv -q --python python3 {VENV} && "
       f"uv pip install -q --python {VENV}/bin/python {TORCH} --index-url {TORCH_INDEX} && "
       f"uv pip install -q --python {VENV}/bin/python transformers==4.57.6 tokenizers numpy pyyaml safetensors huggingface_hub jinja2 pyarrow && touch {VENV}/.ready",
       log=f"{OUT}/logs/venv.log")
probe = subprocess.run(f"{VPY} -c \\"import torch, transformers, json; print(json.dumps(dict(torch=torch.__version__, cuda=torch.cuda.is_available(), transformers=transformers.__version__)))\\"",
                       shell=True, capture_output=True, text=True)
if probe.returncode != 0:
    raise RuntimeError("the venv does not work: " + probe.stderr[-3000:])
ENV["packages"] = json.loads(probe.stdout.strip().splitlines()[-1]); print(ENV["packages"])
if not ENV["packages"]["cuda"]:
    raise RuntimeError(f"torch cannot see the GPU: set TORCH_INDEX to https://download.pytorch.org/whl/cu128, delete {VENV}, and rerun")
save_env()
"""),
code("""
# the pinned model, Dolly-15k and the WikiText-2 test split, each hashed (the model's weights are checked against Hugging Face's sha256)
INPUTS = WORK / "inputs"
if not (INPUTS / "inputs_manifest.json").exists():
    sh(f"{VPY} {CODE}/fetch_inputs.py --model {MODEL} --revision {REVISION} --dolly-revision {DOLLY_REVISION} --wikitext-revision {WIKITEXT_REVISION} --out {INPUTS}",
       log=f"{OUT}/logs/fetch_inputs.log")
shutil.copy(INPUTS / "inputs_manifest.json", OUT / "inputs_manifest.json")
SLICE = WORK / ("slice_smoke" if SMOKE else "slice")
if not (SLICE / "slice_manifest.json").exists():
    sh(f"{VPY} {CODE}/make_dolly_slice.py --dolly {INPUTS}/dolly.jsonl --tokenizer {INPUTS}/model/tokenizer.json --out-dir {SLICE} "
       f"--n-train {N_TRAIN} --n-eval {N_EVAL} --max-tokens {MAX_TOKENS} --seed {SEED} --dolly-revision {DOLLY_REVISION}", log=f"{OUT}/logs/slice.log")
shutil.copy(SLICE / "slice_manifest.json", OUT / "slice_manifest.json")
"""),
code("""
# SFT with full, LoRA and DT, eval, RL from the base model and each arm (two legs each), report. Each stage skips what is already done,
# so a smoke run and the real run keep separate folders; the runner stops if a folder holds results of other settings.
CHAIN = WORK / ("chain_smoke" if SMOKE else "chain")
sh(f"env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {VPY} -u {CODE}/run_short_chain.py --g10 {TEAM10} --model {INPUTS}/model --tokenizer {INPUTS}/model/tokenizer.json --slice-dir {SLICE} --out {CHAIN} "
   f"--text {INPUTS}/wikitext_test.jsonl --device cuda --steps {STEPS} --batch {BATCH} --max-tokens {MAX_TOKENS} --micro-tokens {MICRO_TOKENS} "
   f"--seed {SEED} --rl-steps {RL_STEPS} --g10-commit {COMMIT}", log=f"{OUT}/logs/run_short_chain.log")
"""),
code("""
# results: the report, the small per-arm files (no model weights), a zip
res = OUT / "results"; res.mkdir(exist_ok=True)
for f in ("short_chain.json", "short_chain.md"):
    shutil.copy(CHAIN / f, res / f)
for sub in ("eval", "logs"):
    shutil.copytree(CHAIN / sub, res / sub, dirs_exist_ok=True)
for arm in ("full", "lora", "dt"):
    d = CHAIN / "sft" / arm
    if d.exists():
        (res / "sft" / arm).mkdir(parents=True, exist_ok=True)
        for f in ("train_report.json", "dt_mask.json"):
            if (d / f).exists():
                shutil.copy(d / f, res / "sft" / arm / f)
for name in ("base", "full", "lora", "dt"):
    d = CHAIN / "rl" / name
    if d.exists():
        (res / "rl" / name).mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            if f.is_file():
                shutil.copy(f, res / "rl" / name / f.name)
for f in CHAIN.glob("rl/*.yaml"):
    (res / "rl").mkdir(exist_ok=True); shutil.copy(f, res / "rl" / f.name)
ENV["finished"] = datetime.datetime.now().isoformat(timespec="seconds"); save_env()
for f in ("environment.json", "inputs_manifest.json", "slice_manifest.json"):
    shutil.copy(OUT / f, res / f)
print((res / "short_chain.md").read_text())
zip_path = shutil.make_archive(str(OUT / "g10_short_chain_results"), "zip", res)
print("\\nEverything small is in", res, "and", zip_path, "(Kaggle: the version's Output tab)")
"""),
]


def build(out: Path | None = None) -> Path:
    src = {n: p.read_text() for n, p in SOURCES.items()}
    writer = ["# the glue code, embedded by build_notebook.py",
              "SOURCES = " + json.dumps(src, ensure_ascii=True, indent=0),
              "for _name, _text in SOURCES.items():",
              "    open(f\"{CODE}/{_name}\", \"w\").write(_text)",
              "print(\"wrote\", sorted(SOURCES), \"to\", CODE)"]
    version = hashlib.sha256(("".join(src[k] for k in sorted(src)) + Path(__file__).read_text()).encode()).hexdigest()[:12]
    cells = [code("\n".join(writer)) if c == "__SOURCE_CELL__" else c for c in CELLS]
    for c in cells:
        c["source"] = [line.replace("__NOTEBOOK_VERSION__", version) for line in c["source"]]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}, "accelerator": "GPU"}}
    out = out or HERE / "g10_short_chain.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n")
    return out


if __name__ == "__main__":
    print("wrote", build())
