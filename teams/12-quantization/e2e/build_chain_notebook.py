#!/usr/bin/env python3
"""Build e2e_gguf.ipynb (Kaggle): the GGUF half of the quantization chain on one public checkpoint, with every hash recorded.

    python build_chain_notebook.py

TSAI (30 Nov): run the quantization pipeline end to end now, on a model we already use: convert, quantize, score, package, each
step on its own, with the scores and the hashes, in one PR. This notebook is eval_wide.ipynb (llama.cpp b11669 convert and
quantize, the guard test, the full wide pass, paired McNemar tests against bf16), unchanged except for four things, each patched at
an exact anchor (the build stops if eval_wide.ipynb no longer has the anchor):
  1. the settings: Qwen/Qwen2.5-Coder-1.5B at its pinned revision, bf16, Q8_0, Q6_K, Q5_K_M and Q4_K_M, full splits, no gated data;
  2. a cell that writes chain.py (the hash record, standard library only) next to the evaluation code;
  3. the checkpoint files are hashed against Hugging Face and the convert stage is recorded before they are deleted; every
     format's quantize and score stages are recorded before its GGUF is deleted;
  4. at the end: the scores go into chain.json, the paired table is recorded, the chain is verified and chain.json is zipped.
The W8A16 stage runs in rollout_vllm_w8a16.ipynb; `chain.py ingest` adds it to the same chain.json afterwards.

The committed e2e_gguf.ipynb is the notebook of the real run: the built notebook (version e2e-4fb944ce3721) with the two settings edited on Kaggle,
SMOKE = False and RUN_BY. Its version is a hash of eval_wide.ipynb, chain.py and this file, so a rebuild after a later change to any of them gives a
newer version, and a rebuild now also differs in what it records: the quantize stage is hashed right after llama-quantize (the run hashed it after the
scoring) and the paired stage records the samples files it reads (the run recorded the five summary.json files; that stage was re-recorded in chain.json
after the run). The run's notebook also embeds the chain.py of that day (before `release --kept` and `record --input-as`).
"""
import hashlib, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "eval_wide" / "eval_wide.ipynb"
MODEL, REVISION = "Qwen/Qwen2.5-Coder-1.5B", "df3ce67c0e24480f20468b6ef2894622d69eb73b"
FORMATS = ["bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
EXPECT = {"Qwen2.5-Coder-1.5B-Q8_0.gguf": "408b008bce23ad9279c66194a6872d055400f3ad2138ccfac117edff8779f37f"}   # the handoff's Q8_0 (rebuilt twice)


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def patch(cell: dict, old: str, new: str) -> None:
    text = "".join(cell["source"])
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once in eval_wide.ipynb ({text.count(old)}x): {old[:70]!r}")
    cell["source"] = text.replace(old, new).splitlines(True)


SETTINGS = f'''
# --- e2e chain overrides (build_chain_notebook.py) ------------------------------------------------------------------
FORMATS = {FORMATS!r}
MODEL, REVISION = {MODEL!r}, {REVISION!r}
SMOKE = True                   # smoke first (cap 20, bf16 + Q8_0): checks the chain steps in about an hour. Then restart the session, SMOKE = False
CAP = None                     # full splits: MMLU 14,042 items and ARC-C 1,172 (the McNemar tests need them)
SKIP_GATED = True              # MILU is gated and Indic is not this model's job
TASKS = ["mmlu", "arc_challenge"]   # not Belebele: with this tokenizer every Belebele request is truncated at N_CTX (smoke: 80 of 80), so its scores are
                                    # chance-level and cost about 2 s per item (5 languages x 900 items x 5 formats would add many hours)
GUARD = {{}}                     # the guard test at its defaults: checks 1 to 4 must pass
EXPECT = {EXPECT!r}   # Q8_0 must equal the handoff's file
if SMOKE:
    CAP, FORMATS = 20, ["bf16", "Q8_0"]
'''

CHAIN_CELL = '''
# chain.py: the record that links the stages (written here; standard library only)
import shlex
CHAIN_PY = {chain_py}
open(f"{{CODE}}/chain.py", "w").write(CHAIN_PY)
CHAIN = f"{{OUT}}/chain" + ("_smoke" if SMOKE else "") + ".json"

def chain_stage(stage, tool, inputs, outputs, fmt=None, release=False, prefix="", named_inputs=()):
    """Append one stage to chain.json; a stage already there (a resumed session) is not recorded twice."""
    c = json.load(open(CHAIN)) if os.path.exists(CHAIN) else {{"stages": []}}
    if any(s["stage"] == stage and s.get("format") == fmt for s in c["stages"]):
        print("chain:", stage, fmt or "", "is already recorded"); return
    cmd = f"python3 {{CODE}}/chain.py record --chain {{CHAIN}} --stage {{stage}} --tool {{shlex.quote(tool)}}"
    cmd += "".join(f" --input {{i}}" for i in inputs) + "".join(f" --input-as {{n}} {{p}}" for n, p in named_inputs) + "".join(f" --output {{o}}" for o in outputs)
    cmd += (f" --format {{fmt}}" if fmt else "") + (" --release" if release else "") + (f" --prefix {{prefix}}" if prefix else "")
    sh(cmd, log=f"{{OUT}}/logs/chain.log")
'''

CONVERT_PATCH_OLD = '''    shutil.rmtree(f"{WORK}/hf", ignore_errors=True)
ENV["bf16_gguf_bytes"]'''
CONVERT_GUARD_OLD = "if not os.path.exists(BF16):"
CONVERT_GUARD_NEW = '''if os.path.exists(BF16) and not os.path.exists(CHAIN):
    raise RuntimeError(f"a bf16 GGUF of an earlier session is here but there is no {CHAIN}: restart the session (or delete {WORK}) so the checkpoint is downloaded and hashed")
if not os.path.exists(BF16):'''
CONVERT_PATCH_NEW = '''    # chain: the checkpoint files are hashed (the large ones against Hugging Face's list for this revision), then the convert stage
    # is recorded, before the download is deleted
    if not os.path.exists(CHAIN):
        sh(f"python3 {CODE}/chain.py init --chain {CHAIN} --model {MODEL} --revision {REVISION}", log=f"{OUT}/logs/chain.log")
        sh(f"python3 {CODE}/chain.py fetch --chain {CHAIN} --dir {hf}", log=f"{OUT}/logs/chain.log")
    ckpt_files = sorted(p for p in glob.glob(f"{hf}/*") if os.path.isfile(p))
    chain_stage("convert", f"llama.cpp {LLAMA_TAG} convert_hf_to_gguf.py --outtype bf16", ckpt_files, [BF16], fmt="bf16", release=True)
    shutil.rmtree(f"{WORK}/hf", ignore_errors=True)
ENV["bf16_gguf_bytes"]'''

QUANTIZE_OLD = '''    guard_env = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in GUARD.items())'''
QUANTIZE_NEW = '''    # chain: the quantized file is hashed right after llama-quantize, before the guard test and the scoring read it; the score stage hashes
    # it again after scoring, and verify checks that the two hashes are the same
    if fmt != "bf16":
        chain_stage("quantize", f"llama-quantize {LLAMA_TAG} (output layer Q8_0 below 8 bits)", [BF16], [gguf], fmt=fmt, release=True)
    guard_env = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in GUARD.items())'''

LOOP_OLD = '''    if made_here and fmt != "bf16":
        os.remove(gguf)'''
LOOP_NEW = '''    # chain: this format's score stage (its input is hashed again here, after scoring), before the GGUF is deleted
    score_files = sorted(p for p in glob.glob(f"{RUNS}/{fmt}/*") if os.path.isfile(p))
    chain_stage("score", "eval_wide: guard test checks 1 to 4, then MMLU and ARC-C (llama-cpp-python in process)", [gguf], score_files,
                fmt=fmt, prefix=f"{fmt}/")
    if made_here and fmt != "bf16":
        os.remove(gguf)'''

FINAL_OLD = '''ENV["finished"] = datetime.datetime.now().isoformat(timespec="seconds"); save_env()
shutil.copy(f"{OUT}/environment.json"'''
FINAL_NEW = '''# chain: the scores go into chain.json, the paired table is recorded, the chain is verified, chain.json travels with the results
long.to_json(f"{RUNS}/scores_long.json", orient="records")
sh(f"python3 {CODE}/chain.py attach --chain {CHAIN} --key eval_wide_gguf --json {RUNS}/scores_long.json", log=f"{OUT}/logs/chain.log")
if os.path.exists(f"{RUNS}/paired.md"):
    chain_stage("paired", "eval_wide paired.py: McNemar test of each format against bf16, item by item", [],
                [f"{RUNS}/paired.md", f"{RUNS}/scores_long.csv"], prefix="",
                named_inputs=[(os.path.relpath(p, RUNS), p) for p in sorted(glob.glob(f"{RUNS}/*/*.samples.jsonl"))])
expect = " ".join(f"--expect {k}={v}" for k, v in EXPECT.items() if k.split("-")[-1][:-5] in FORMATS)
sh(f"python3 {CODE}/chain.py verify --chain {CHAIN} --files {RUNS} --only-present {expect}", log=f"{OUT}/logs/chain.log")
shutil.copy(CHAIN, f"{RUNS}/chain.json")
ENV["finished"] = datetime.datetime.now().isoformat(timespec="seconds"); save_env()
shutil.copy(f"{OUT}/environment.json"'''


def build(out: Path | None = None) -> Path:
    nb = json.loads(SRC.read_text())
    cells = nb["cells"]
    chain_py = (HERE / "chain.py").read_text()
    version = hashlib.sha256((SRC.read_text() + chain_py + Path(__file__).read_text()).encode()).hexdigest()[:12]
    old_version = re.search(r'NOTEBOOK_VERSION = "(\w+)"', "".join(cells[1]["source"])).group(1)
    patch(cells[1], f'NOTEBOOK_VERSION = "{old_version}"', f'NOTEBOOK_VERSION = "e2e-{version}"')   # recorded with the results
    cells[1]["source"] = ("".join(cells[1]["source"]) + "\n" + SETTINGS.strip("\n") + "\n").splitlines(True)
    patch(cells[6], CONVERT_PATCH_OLD, CONVERT_PATCH_NEW)
    patch(cells[6], CONVERT_GUARD_OLD, CONVERT_GUARD_NEW)
    patch(cells[7], QUANTIZE_OLD, QUANTIZE_NEW)
    patch(cells[7], LOOP_OLD, LOOP_NEW)
    patch(cells[8], FINAL_OLD, FINAL_NEW)
    chain_cell = code(CHAIN_CELL.format(chain_py=json.dumps(chain_py, ensure_ascii=True)))
    nb["cells"] = cells[:4] + [chain_cell] + cells[4:]                                     # after the embedded-sources cell
    md = nb["cells"][0]
    md["source"] = ["# G12: the quantization chain on one checkpoint, GGUF half (Kaggle)\n", "\n",
                    "Qwen/Qwen2.5-Coder-1.5B at its pinned revision: convert to bf16, quantize to Q8_0, Q6_K, Q5_K_M and Q4_K_M, the guard test, the full MMLU and ARC-C\n",
                    "pass on every file, and McNemar tests against bf16, with the sha256 of every input and output in `chain.json` (`chain.py`). This is\n",
                    "`eval_wide.ipynb` with the settings, the hash record and the end-of-run check added (`build_chain_notebook.py`); nothing else changed.\n",
                    "\n", "Kaggle: Accelerator **GPU T4 x2**, Internet **on**, no token needed (the model is public and MILU is left out). **Save Version, Save & Run All (Commit)**;\n",
                    "it takes several hours (llama-cpp-python is compiled with CUDA first). Set `RUN_BY` in the settings cell. **Smoke first** (`SMOKE = True`: cap 20, bf16 and Q8_0), then restart the session and set `SMOKE = False`. The W8A16 stage is `rollout_vllm_w8a16.ipynb`.\n"]
    out = out or HERE / "e2e_gguf.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=True) + "\n")
    return out


if __name__ == "__main__":
    print("wrote", build())
