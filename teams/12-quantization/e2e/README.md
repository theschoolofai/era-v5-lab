# One checkpoint to packaged files: the quantization chain, with hashes

TSAI, 30 Nov: run the quantization pipeline end to end now, on a model we already use, with the scores and the hashes, in one PR; each step can run on its own. This folder is that chain for `Qwen/Qwen2.5-Coder-1.5B` @ `df3ce67c0e24480f20468b6ef2894622d69eb73b`: download, convert, quantize, score, package. The dry run 2 job stays the later check on our own model.

**Result:** [`results/qwen2.5-coder-1.5b/RESULTS.md`](results/qwen2.5-coder-1.5b/RESULTS.md) (generated from the files by `summarize_chain.py`), the chain in [`chain.json`](results/qwen2.5-coder-1.5b/chain.json) and the files to hand over in [`release.json`](results/qwen2.5-coder-1.5b/release.json).

| Stage | Where it ran | What is recorded |
|---|---|---|
| fetch | `e2e_gguf.ipynb` | sha256 of every checkpoint file; the weights checked against the sha256 Hugging Face lists for the revision |
| convert | same notebook | llama.cpp b11669, the bf16 GGUF's hash |
| quantize | same notebook | Q8_0, Q6_K, Q5_K_M and Q4_K_M hashes, each linked to the bf16 hash |
| score | same notebook | guard checks 1 to 4, full MMLU and ARC-Challenge on every GGUF, McNemar tests against bf16, hashes of every score file |
| W8A16 | `rollout_vllm_w8a16.ipynb` | its own manifest, added with `chain.py ingest`; rollout mismatch against the PyTorch bf16 reference attached |
| package | `chain.py release` | the list of files with what each was built from, and which still exist as files |

## Files

| File | What |
|---|---|
| `chain.py` | The record (standard library only): `init`, `fetch`, `record`, `ingest`, `attach`, `verify`, `release`. `verify` fails if a stage's input is not an earlier output or a checkpoint file, if a file changed, or if the checkpoint differs from Hugging Face's hash |
| `build_chain_notebook.py` → `e2e_gguf.ipynb` | `eval_wide.ipynb` with the settings, the hash record and an end-of-run check added at four exact anchors (the build stops if an anchor moves). The committed `e2e_gguf.ipynb` is **the notebook of the real run**: the built notebook (version `e2e-4fb944ce3721`) with the two settings edited on Kaggle, `SMOKE = False` and `RUN_BY = "SomaKorada07"` (`environment.json` records the rest: five formats, full splits, no guard overrides). The executed copy could not be downloaded, because the Kaggle notebook slot was later reused for another notebook. A rebuild gives a newer version (see "Run and code" below) |
| `summarize_chain.py` | writes `RESULTS.md` from `chain.json`, `release.json`, `scores_long.json` and `paired.md`; refuses a chain that does not verify |
| `scores_from_runs.py` | compact rollout-mismatch scores from a `torch_reference.json`, for `chain.py attach` |
| `test_chain.py`, `test_build_chain_notebook.py` | 31 tests, no GPU; they fail if the guard leaves its defaults, if verify stops checking the checkpoint against Hugging Face, or if the quantize hash moves after the scoring |

## Run each stage on its own

```bash
python chain.py init --chain chain.json --model Qwen/Qwen2.5-Coder-1.5B --revision df3ce67c0e24480f20468b6ef2894622d69eb73b
python chain.py fetch --chain chain.json --dir <snapshot dir>
python chain.py record --chain chain.json --stage convert --tool "llama.cpp b11669 convert_hf_to_gguf.py --outtype bf16" \
    --input <each checkpoint file> --output <bf16.gguf> --format bf16 --release
python chain.py record --chain chain.json --stage quantize --tool "llama-quantize b11669" --input <bf16.gguf> --output <q8_0.gguf> --format Q8_0 --release
python chain.py verify --chain chain.json --files <dir of the score files> --only-present --expect <gguf name>=<sha256>
python chain.py release --chain chain.json --out release.json --kept <file> ... --kept-in "<where those files are>"
```

On Kaggle (GPU T4 x2, Internet on): import `e2e_gguf.ipynb`, set `RUN_BY`, run with `SMOKE = True` first (cap 20, bf16 and Q8_0), then restart and set `SMOKE = False` (Save & Run All; about 4 hours).

## Run and code

The notebook that ran differs from the code in this folder in two things, both fixed for future runs after TSAI's review:
- **Quantize hash.** The run hashed each quantized GGUF after the guard test and the scoring, so for those four files the quantize-to-score link compares two hashes taken at the same moment. The bf16 file was hashed after the convert, before scoring, so its link is a real check. The builder now hashes each quantized file right after `llama-quantize`. For the Q8_0 file the bytes are anyway tied to the private handoff's hash, which was taken before any scoring.
- **Paired stage.** The run recorded the five `summary.json` files as the inputs of the paired stage; `paired.py` reads the per-format `samples.jsonl` files. `chain.json` was corrected after the run: the stage's inputs are now those ten files, named with their format (`Q8_0/mmlu.samples.jsonl`), re-hashed from the downloaded files, and the stage says so in its `notes`. The builder records them this way.

## What it shows and what it does not

- The chain holds on the real run: 12 stages, 35 outputs, and every score file re-hashed. The Q8_0 GGUF has the same sha256 as the private handoff's file, built four separate times.
- **Only the Q8_0 GGUF and the W8A16 folder exist as files** (a private Kaggle dataset, lab tests only; manifest in `rollout/handoff/`). The bf16, Q6_K, Q5_K_M and Q4_K_M GGUFs were deleted after scoring: their hashes are in the chain, and `release.json` marks them `kept: false`.
- **The W8A16 stage ran in another notebook** that did not hash its input checkpoint; it is tied to the revision and to Hugging Face's sha256, and `chain.json` says so.
- The rollout-mismatch scores come from separate notebooks whose GGUFs were not hashed (sizes match); they are attached, not produced here.
- One checkpoint, one seed; MMLU and ARC-Challenge only (Belebele is left out: every request is truncated at the 4,096-token context with this tokenizer). Not our own model: dry run 2 (#1028) stays the check on that.

## The chain feeds the release check

`../eval_wide/ship_check.py` reads `chain.json` from a results folder: each `score` stage's single GGUF input is the file that was scored, so its sha256 goes into `ship_rows.json` (`scored_gguf`), and `model` / `revision` give the model's identity. The stage must list all of the format's per-item files of the folder byte for byte, or the check exits 2. `../ollama/package_ollama.py` then refuses a packaged GGUF whose sha256 differs from the scored one (always), and refuses a real release (`--card` with a finished card) whose rows carry no scored sha256 (see `../ollama/README.md`).
