# Dry run 2, real checkpoint: the G12 flow end to end (2 Dec 2026)

Team 12 (Quantization). Both requests of #1028 (Granite export, ERNIE export) run on TSAI's real dry run 2 checkpoint (`dryrun2-1234`, 1,221 steps, COMPLETED), the checkpoint TSAI shared with Teams 10 and 12 on 2 Dec. Every number below is read from the files in this folder (`granite/`, `ernie/`, `inputs.json`, `check.log`); nothing is typed by hand.

## Inputs, with hashes

| File | sha256 | Note |
|---|---|---|
| `checkpoint.pt` (1,460,016,876 bytes) | `03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac` | equals TSAI's `sha256.txt` (starts `03378a4e11c21182`) |
| `manifest.json` | `b9a9baa4b648add6bfdb1b294e52004abd2dd5f3fae8bd3247b66df9cd964124` | equals `sha256.txt`; its `config.model` is passed with `--spec` |
| `summary.json` | `be354857da34af3566e2080b007a65cbddce7e01b692e610bf332ab4aeae08a0` | run `dryrun2-1234`, 1221 steps, COMPLETED; `final_model_sha256` `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47` |
| `model.safetensors` (711,028,884 bytes) | `10e2f017defc7a41228604f87f86b10a616ad709c31651d7e24a8e9aef9e5cd9` | made from `checkpoint.pt` by `scripts/export_dryrun2_checkpoint.py`; same bytes on every run |
| `tokenizer.json` | `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` | frozen p1536, from `teams/03-tokenizer/release/` |

**The model is the one TSAI trained.** G5's `model_hash` (sha256 over the sorted names, dtypes, shapes and values of the state dict), recomputed from `checkpoint.pt` and again from `model.safetensors`, is `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47` both times, equal to `summary.json`'s `final_model_sha256`. The script exits 1 if it is not. 483 tensors, 180,741,793 parameters, step 1221.

The sha256 of the scripts and of Team 10's `effort_suite.py` and `effort_manifest.json` that the runs used are in `inputs.json` (`scripts_sha256`). The staging check (`check.log`) passes 9 of 9: the 25 `code_contests` and 6 `hendrycks_math` files match the manifest, llama.cpp is b11669 (`620d2225`), and the venv has transformers 4.57.6 and llama-cpp-python 0.3.36.

## Commands

From the repository root, as in `jobs/2026-11-27-dryrun2-quantize-eval.md` (`./inputs` and `./work` are the staged folders; paths are shown relative). The export script and the staging are in `rerun_all.sh` and `stage_sources.log`.

```bash
python teams/12-quantization/scripts/export_dryrun2_checkpoint.py --checkpoint checkpoint.pt --out ./inputs/dryrun2-1234/model.safetensors --expect-sha 8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47
# run 1 (Granite export, both biases dropped)
python teams/12-quantization/scripts/run_flow.py --checkpoint ./inputs/dryrun2-1234/model.safetensors --tokenizer ./inputs/tokenizer.json --eval teams/12-quantization/prompts/eval_own_20.json --work ./work --out ./out/dryrun2-g12 --formats bf16,Q8_0,Q6_K,Q5_K_M,Q4_K_M --manifest teams/10-post-training/eval/effort_manifest.json --source-dir code_contests=./inputs/code_contests --source-dir hendrycks_math=./inputs/hendrycks_math --qe-args --llama-bin ./work/llama.cpp-b11669/build/bin --spec ./inputs/dryrun2-1234/manifest.json --verify 16 --drop-router-bias --drop-head-bias
# run 2 (ERNIE 4.5 MoE export, router bias kept): the same, with --out ./out/dryrun2-g12-ernie and, in place of the last two flags,
#   --target ernie4_5_moe --drop-head-bias
```

Run 1: exit 0 in 3 min 40 s. Run 2: exit 0 in 6 min 18 s. The job's cap is 45 minutes each. Hardware: one 64 GB laptop (llama.cpp with `-ngl 99`), not the single GPU of the request.

## Run 1: Granite export (router bias and head bias dropped)

| Test | Result |
|---|---|
| Export target | `granite_moe_shared` |
| A1 against G5 as trained | **FAIL**: max logit difference 6.34 (limit 0.001), same top-1 on 869 of 1024 positions |
| A1 with router_bias zeroed | **PASS**: 5.72e-05, same top-1 on 1024 of 1024 |
| A3 (llama.cpp against G5) | **FAIL**: max logprob difference 0.108 (limit 0.05), same top-1 on 16 of 16 prompts (2 skipped) |
| Router bias | dropped with --drop-router-bias; max abs 0.331 (blocks.7.moe.router_bias) |
| Head bias | dropped with --drop-head-bias; max abs 10.69 |
| Head bias effect (random inputs; `G5 model with its unigram bias against the export without it…`) | same top-1 on 1 of 1024, max logit difference 11.27, mean KL 2.97 nats |

| Format | bits/weight | Size (GB) | Score on 20 items | tokens/s (eval) | GGUF sha256 | Same output as bf16, Team 10's 55 slots | Same output as bf16, our 45 slots |
|---|---|---|---|---|---|---|---|
| bf16 | 16.0 | 0.61 | 0.0 | 603.0 | `ca5c0ef353ea6ba7…` | – | – |
| Q8_0 | 8.58 | 0.32 | 0.0 | 657.9 | `da5c232c1f0c9c3d…` | 37/55 (prefix 0.73) | 21/45 (prefix 0.60) |
| Q6_K | 7.09 | 0.27 | 0.0 | 617.6 | `3710b2106a3051eb…` | 26/55 (prefix 0.55) | 13/45 (prefix 0.42) |
| Q5_K_M | 6.37 | 0.24 | 0.0 | 705.5 | `03b5dd1fe274bc76…` | 20/55 (prefix 0.44) | 7/45 (prefix 0.26) |
| Q4_K_M | 5.69 | 0.22 | 0.0 | 597.0 | `338f0eea662fb26b…` | 17/55 (prefix 0.37) | 4/45 (prefix 0.18) |

Finish reasons on the 100 prompts: bf16 0 stop / 100 length, Q8_0 0 stop / 100 length, Q6_K 0 stop / 100 length, Q5_K_M 0 stop / 100 length, Q4_K_M 0 stop / 100 length. Decoding: greedy, seed 0, 128 new tokens, context 2,048.

## Run 2: ERNIE 4.5 MoE export (router bias kept, head bias dropped)

| Test | Result |
|---|---|
| Export target | `ernie4_5_moe` |
| A1 against G5 as trained | **PASS**: max logit difference 5.34e-05 (limit 0.001), same top-1 on 1024 of 1024 positions |
| A3 (llama.cpp against G5) | **PASS**: max logprob difference 0.0119 (limit 0.05), same top-1 on 16 of 16 prompts (2 skipped) |
| Router bias | kept: mlp.moe_statics.e_score_correction_bias, selection only, as in G5; max abs 0.331 (blocks.7.moe.router_bias) |
| Head bias | dropped with --drop-head-bias; max abs 10.69 |

| Format | bits/weight | Size (GB) | Score on 20 items | tokens/s (eval) | GGUF sha256 | Same output as bf16, Team 10's 55 slots | Same output as bf16, our 45 slots |
|---|---|---|---|---|---|---|---|
| bf16 | 16.0 | 0.61 | 0.0 | 394.7 | `b1adf256a5a14702…` | – | – |
| Q8_0 | 8.58 | 0.32 | 0.0 | 403.0 | `7f71478d5e48f02a…` | 32/55 (prefix 0.66) | 20/45 (prefix 0.61) |
| Q6_K | 7.09 | 0.27 | 0.0 | 115.9 | `02e693cee6ecdd5b…` | 27/55 (prefix 0.59) | 11/45 (prefix 0.37) |
| Q5_K_M | 6.37 | 0.24 | 0.0 | 360.6 | `d58994ada7260a06…` | 18/55 (prefix 0.40) | 10/45 (prefix 0.33) |
| Q4_K_M | 5.69 | 0.22 | 0.0 | 424.0 | `1fcedf1dac779cd5…` | 14/55 (prefix 0.31) | 6/45 (prefix 0.20) |

Finish reasons on the 100 prompts: bf16 0 stop / 100 length, Q8_0 0 stop / 100 length, Q6_K 0 stop / 100 length, Q5_K_M 0 stop / 100 length, Q4_K_M 0 stop / 100 length. Decoding: greedy, seed 0, 128 new tokens, context 2,048.

## What this shows and what it does not

- **The flow runs on the real checkpoint with no manual step**, for both exports: staging check 9 of 9, both runs exit 0, every file written, the GGUF files deleted at the end, the outputs about 1 MB in all (the limit is 50 MB).
- **Granite cannot hold the router bias**: A1 against the trained routing fails (the size of the miss is the result above) and passes with router_bias zeroed, so the wiring is right and the miss is the bias. **ERNIE keeps the router bias** and A1 passes against the trained model; A3 is also within its limit there. The head bias is dropped in both (see the numbers above): the GGUF files are not the checkpoint's own logits.
- **The 20-item score is 0.0 for every format in both runs**, so it separates nothing; the model saw one English shard for 1,221 steps (TSAI's result note), as the job predicted. The only signal between formats is how many of the 100 greedy outputs equal bf16's, which falls from Q8_0 to Q4_K_M in both runs. Every prompt ended by length, none by a stop token. One checkpoint, one seed, 100 prompts: no format is named a winner.
- **Team 10's 55 slots carry no text and no ids**: those rows hold only hashes and token counts (checked in all ten prompt files), and their task ids are the ones in the committed `effort_manifest.json`.

## Reproducibility

Three passes of the flow were made; the evidence above is pass 2.

| Pass | Input file | Result |
|---|---|---|
| 1 | `model.safetensors` with metadata (sha256 `cb920eca…`) | first runs; not committed |
| 2 | `model.safetensors` without metadata (`10e2f017…`) | the runs in `granite/` and `ernie/` (exit 0, 3 min 40 s and 6 min 18 s) |
| 3 | the same file as pass 2 | repeat in `repeat/` (exit 0, 3 min 07 s and 6 min 21 s) |

- **Same input, same results (pass 3 against pass 2).** `compare_repeat.py` (run from this folder; it writes `repeat/comparison.json` and exits 1 on any difference) finds, for both exports: the GGUF sha256 of all five formats identical, the A1 and A3 numbers identical, the agreement with bf16 identical, and 0 of 500 (Granite) and 0 of 500 (ERNIE) per-prompt output hashes different. The flow gives the same files and the same outputs on the same input.
- **Why pass 2 exists.** `safetensors` writes metadata keys in varying order, so the same weights gave different file bytes (`cb920eca…` first, `6abd0b6d…` on a second export). The export script now writes no metadata, so the same checkpoint always gives the same bytes (eight exports in the test and two on the real checkpoint). The model hash is `8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47` for every one of these files.
- **Pass 1 against pass 2.** The A1 and A3 numbers are equal to every digit, the agreement with bf16 is identical and 0 of 500 per-prompt output hashes differ in each run, but the GGUF file hashes differ: the two input files differ in their bytes (the metadata). I did not find out why that changes the GGUF bytes; the GGUF hashes above identify the files of pass 2.

## The job's expectations against what was observed

From `jobs/2026-11-27-dryrun2-quantize-eval.md` ("Expected result" and "Run 2 expected"):

| Expected | Observed | Holds |
|---|---|---|
| Run 1: A1 with router_bias zeroed PASS | 5.72e-05, top-1 1024/1024 | yes |
| Run 1: A1 against the trained routing FAILS by design | FAIL, 6.34, top-1 869/1024 | yes |
| Run 1: A3 reported, its top-1 count is the useful part | FAIL the 0.05 limit (0.108); top-1 16/16 | reported |
| Run 2: A1 PASS | PASS, 5.34e-05, top-1 1024/1024 | yes |
| Run 2: A3 reported | PASS (0.0119); top-1 16/16 | reported |
| Q8_0 close to bf16 on the prompts, Q6_K close, Q4_K_M further away | identical outputs on Team 10's 55 slots, Q8_0 / Q6_K / Q4_K_M: Granite 37 / 26 / 17, ERNIE 32 / 27 / 14 | yes, in the order expected |
| No score level is assumed | 0.0 on the 20 items for every format in both runs | the score separates nothing |
| Outputs 50 MB or less, GGUF files deleted | about 1 MB per run; no `*.gguf` left in `./work` after either run | yes |
| `scores.json` carries both A1 results and the bias statistics (run 1); `export_router_bias` starts with "kept" (run 2) | yes in both | yes |

## Limits

- One 64 GB laptop, not the single GPU of the request; times are for this machine. The tokens/s columns are from one pass on a laptop and vary a lot between formats and runs (ERNIE Q6_K: 115.9, Granite Q6_K: 617.6); they are not a speed measurement. `tokenizer_roundtrip` is null in `scores.json` because the job's commands do not pass `--roundtrip` (`quantize_eval.py` runs `tokenizer/gguf_roundtrip.py` only with that flag), so the GGUF-versus-`tokenizer.json` token-id check was not part of this request and was not run.
- The checkpoint is TSAI's, shared by a time-limited link; no link and no weights are committed (`checkpoint.pt`, `model.safetensors` and the GGUF files stay out of the repository; only their hashes are here).
- Not run here: the bit-width quality tests on this model (the 20-item score cannot separate the formats), a GPU run, and any claim about quality of the dry run 2 model.
