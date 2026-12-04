#!/usr/bin/env python3
"""Build q8_0_gguf_handoff.ipynb (Kaggle): the Q8_0 GGUF of Qwen2.5-Coder-1.5B, built the way rollout_mismatch.ipynb built it.

    python build_handoff_notebook.py

TSAI (29 Nov): the Q8_0 GGUF for single-stream runs goes into the same private handoff as the W8A16 folder, with its size and
sha256 in the manifest. The Q8_0 file that rollout_mismatch.ipynb scored (k3 0.0018) was deleted after use and never hashed,
only its size was recorded (1,646,572,512 bytes). This notebook rebuilds it with the same steps (llama.cpp b11669 converter to a
bf16 GGUF, then `llama-quantize Q8_0` with no extra flags) and fails if the size differs from the recorded one.
"""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


CELLS = [
md("""
# G12: Q8_0 GGUF of Qwen2.5-Coder-1.5B for the Team 10 handoff

Rebuilds the Q8_0 file that `rollout_mismatch.ipynb` scored (k3 0.0018), with the same steps: llama.cpp **b11669** converter to a bf16
GGUF, then `llama-quantize Q8_0` (no extra flags). That file was deleted after use and never hashed; only its size was recorded
(1,646,572,512 bytes). This notebook stops if the rebuilt size differs, and writes the size and sha256 for the manifest.

Kaggle: Accelerator **None** is enough (CPU only), Internet **On**. No token is needed (Apache-2.0 model). Takes about 15 to 25 minutes.
Download `Qwen2.5-Coder-1.5B-Q8_0.gguf`, `Qwen2.5-Coder-1.5B-Q8_0.gguf.sha256` and `build_info.json` from the output.
"""),
code("""
RUN_BY = ""                                                  # <-- your GitHub handle, recorded in build_info.json
MODEL, REVISION = "Qwen/Qwen2.5-Coder-1.5B", "df3ce67c0e24480f20468b6ef2894622d69eb73b"
LLAMA_TAG = "b11669"
EXPECT_BYTES = 1646572512                                    # size recorded by the rollout_mismatch run (environment.json, formats.Q8_0.gguf_bytes)
NOTEBOOK_VERSION = "__NOTEBOOK_VERSION__"
"""),
code("""
import datetime, hashlib, json, os, shutil, subprocess
from pathlib import Path
KAGGLE = Path("/kaggle").exists()
WORK = Path("/kaggle/tmp/work" if KAGGLE else "/content/work"); OUT = Path("/kaggle/working/handoff_out" if KAGGLE else "/content/handoff_out")
for d in (WORK, OUT):
    d.mkdir(parents=True, exist_ok=True)

def sh(cmd, log=None):
    print("$", cmd, flush=True)
    full = f"set -o pipefail; ( {cmd} ) 2>&1" + (f" | tee -a {log}" if log else "")
    rc = subprocess.run(full, shell=True, executable="/bin/bash").returncode
    if rc != 0:
        raise RuntimeError(f"command failed (exit {rc}): {cmd}" + (f"; see {log}" if log else ""))

sh("curl -fsS -o /dev/null https://huggingface.co || (echo 'NO INTERNET: turn it on in the notebook settings' && false)")
sh(f"df -h {WORK} | tail -1")
"""),
code("""
# llama.cpp at the pinned tag: llama-quantize built CPU-only, and the converter's own venv (same as rollout_mismatch.ipynb)
LLAMA = WORK / "llama.cpp"; QUANTIZE = LLAMA / "build/bin/llama-quantize"
if not LLAMA.exists():
    sh(f"git clone -q --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp {LLAMA}")
if not QUANTIZE.exists():
    sh(f"cmake -S {LLAMA} -B {LLAMA}/build -DLLAMA_CURL=OFF -DGGML_CUDA=OFF && cmake --build {LLAMA}/build -j --target llama-quantize",
       log=f"{OUT}/build_llama_quantize.log")
CONV = WORK / "convert-venv"
if not (CONV / ".ready").exists():
    sh(f"rm -rf {CONV} && pip install -q uv==0.13.6 && uv venv -q --python python3 {CONV} "
       f"&& uv pip install -q --python {CONV}/bin/python --index-strategy unsafe-best-match "
       f"-r {LLAMA}/requirements/requirements-convert_hf_to_gguf.txt {LLAMA}/gguf-py && touch {CONV}/.ready", log=f"{OUT}/convert_venv.log")
commit = subprocess.run(f"git -C {LLAMA} rev-parse HEAD", shell=True, capture_output=True, text=True).stdout.strip()
print("llama.cpp", LLAMA_TAG, commit)
"""),
code("""
# the model at the pinned revision -> bf16 GGUF -> Q8_0
NAME = MODEL.split("/")[-1]; BF16 = WORK / f"{NAME}-bf16.gguf"; Q8 = OUT / f"{NAME}-Q8_0.gguf"
if not BF16.exists():
    sh(f"{CONV}/bin/python -c \\"from huggingface_hub import snapshot_download as s; s('{MODEL}', revision='{REVISION}', local_dir='{WORK}/hf', "
       f"allow_patterns=['*.json','*.safetensors','*.model','*.txt'])\\"")
    # env -u PYTHONPATH: Kaggle injects a sitecustomize hook through PYTHONPATH that needs packages this venv lacks
    sh(f"env -u PYTHONPATH {CONV}/bin/python {LLAMA}/convert_hf_to_gguf.py {WORK}/hf --outtype bf16 --outfile {BF16}", log=f"{OUT}/convert.log")
    shutil.rmtree(WORK / "hf", ignore_errors=True)
if not Q8.exists():
    sh(f"{QUANTIZE} {BF16} {Q8} Q8_0", log=f"{OUT}/quantize_Q8_0.log")          # no extra flags: as in rollout_mismatch.ipynb
size = Q8.stat().st_size
print(Q8.name, size, "bytes; expected", EXPECT_BYTES)
if size != EXPECT_BYTES:
    raise RuntimeError(f"size {size} differs from the {EXPECT_BYTES} bytes of the file the rollout run scored: do not hand this file over until it is explained")
"""),
code("""
# the hash for the manifest, and what built the file
h = hashlib.sha256()
with open(Q8, "rb") as f:
    for b in iter(lambda: f.read(1 << 22), b""):
        h.update(b)
(OUT / f"{Q8.name}.sha256").write_text(f"{h.hexdigest()}  {Q8.name}\\n")
json.dump({"file": Q8.name, "bytes": size, "sha256": h.hexdigest(), "expected_bytes_from_rollout_run": EXPECT_BYTES, "model": MODEL, "revision": REVISION,
           "llama_cpp_tag": LLAMA_TAG, "llama_cpp_commit": commit, "steps": "convert_hf_to_gguf.py --outtype bf16; llama-quantize <bf16> <out> Q8_0 (no extra flags)",
           "notebook_version": NOTEBOOK_VERSION, "run_by": RUN_BY, "finished": datetime.datetime.now().isoformat(timespec="seconds"),
           "note": "the file scored by rollout_mismatch.ipynb was deleted after use and not hashed; only its size was recorded"},
          open(OUT / "build_info.json", "w"), indent=1)
BF16.unlink(missing_ok=True)
print(h.hexdigest(), Q8.name); print(sorted(p.name for p in OUT.iterdir()))
"""),
]


def build() -> Path:
    version = hashlib.sha256(Path(__file__).read_text().encode()).hexdigest()[:12]
    for c in CELLS:
        c["source"] = [line.replace("__NOTEBOOK_VERSION__", version) for line in c["source"]]
    nb = {"cells": CELLS, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}}
    out = HERE / "q8_0_gguf_handoff.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n")
    return out


if __name__ == "__main__":
    print("wrote", build())
