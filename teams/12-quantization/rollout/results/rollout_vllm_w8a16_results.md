# vLLM W8A16 rollouts against a PyTorch bf16 reference: Qwen2.5-Coder-1.5B (G12 task 3, with Team 10)

**Status:** 29 Nov 2026, Kaggle T4 x2, notebook `rollout_vllm_w8a16.ipynb` version `a7d1c529316b` (recorded in `environment.json`, run by SomaKorada07). One model, one seed, one quantization recipe.
Every number below is read from the JSON files in `torch_reference_qwen2.5-coder-1.5b_vllm_w8a16/`.

Follow-up to the W4A16 run (same notebook, same model, prompts, seed and settings; only the weight bit-width changed): Team 10 asked whether a vLLM sampler on a quantized copy of the policy stays inside the trust region. The 4-bit copy did not; this is its 8-bit counterpart (the GPU-side analogue of llama.cpp's Q8_0), scored against the PyTorch bf16 model that trains it.

## Setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-Coder-1.5B@df3ce67c0e24480f20468b6ef2894622d69eb73b` |
| Sampler | vLLM 0.33.0 on a T4, dtype `half` (a T4 has no bf16 compute, so fp16): the unquantized model (`vllm_fp16`) and the W8A16 copy (`vllm_W8A16`), temperature 1, top-k, top-p and min-p off |
| Quantization | llm-compressor 0.15.0 GPTQ, scheme W8A16 (8-bit symmetric weights, group size 128), `lm_head` kept in bf16 (tied to the embedding, which stays bf16); calibration 256 documents x 1024 tokens of `HuggingFaceFW/fineweb-edu/sample-10BT` (web text, not code; licence ODC-By 1.0 per its Hugging Face dataset card); 1169 s |
| Quantized folder | 196 of 196 decoder linears packed, 1.80 GB (0.58 of the base), 8 files; sha256 of every file in `W8A16_manifest.json` (the exported zip was checked against it) |
| W8A16 kernel on the T4 | `MarlinLinearKernel` for CompressedTensorsWNA16 (from the vLLM log of the sampling process) |
| Prompts | 50 of `prompts/fixed_100.jsonl`, balanced: 10 each of english, indic, code, tool_call, reasoning; 8 rollouts each (400 per format), at most 256 new tokens |
| Reference | the Hugging Face model in PyTorch bf16 on CUDA, fp32 logits (`rl-loop/policy.py`'s setup); intervals resample prompts (2,000 resamples) |

## Result

| Format | Outside [0.8, 1.2] (95% interval) | k3 (95% interval) | Top-1 (95% interval) | vLLM batched tok/s | vs the vLLM baseline |
|---|---|---|---|---:|---:|
| vllm_fp16 | 0.32% [0.18%, 0.48%] | 0.00080 [0.00061, 0.00101] | 98.16% [97.83%, 98.49%] | 2778.89 | 1.00x |
| vllm_W8A16 | 0.80% [0.52%, 1.10%] | 0.00123 [0.00096, 0.00151] | 97.77% [97.30%, 98.17%] | 2835.99 | 1.02x |

For comparison (same model, prompts and reference):

| Run | Outside [0.8, 1.2] | k3 (95% interval) | Top-1 |
|---|---|---|---|
| vllm_W4A16 (the 4-bit run, #965) | 39.68% | 0.1186 [0.1007, 0.1375] | 83.28% |
| llama.cpp Q8_0 (single-stream decode, a different engine) | 1.58% | 0.0018 [0.0015, 0.0023] | 97.69% |

## By category (PyTorch reference; k3 with its 95% interval, share of tokens outside in brackets)

| Format | code | english | indic | reasoning | tool_call |
|---|---|---|---|---|---|
| vllm_fp16 | 0.00036 [0.00030, 0.00042] (0.0%) | 0.00059 [0.00054, 0.00064] (0.0%) | 0.00179 [0.00153, 0.00208] (1.0%) | 0.00028 [0.00020, 0.00036] (0.0%) | 0.00065 [0.00054, 0.00078] (0.2%) |
| vllm_W8A16 | 0.00065 [0.00054, 0.00076] (0.2%) | 0.00088 [0.00080, 0.00095] (0.2%) | 0.00269 [0.00240, 0.00297] (2.3%) | 0.00049 [0.00040, 0.00058] (0.3%) | 0.00099 [0.00082, 0.00120] (0.5%) |

## Per prompt and per simulated step against Team 10's k3 limit of 0.05 (steps: 16 prompts drawn from the 50, 20,000 draws)

| Format | Prompts above 0.05 | Rollouts above 0.05 | Steps above 0.05 | Step k3 median / p95 | Largest prompt |
|---|---:|---:|---:|---|---:|
| vllm_fp16 | 0% | 0.0% | 0.0% | 0.0008 / 0.0011 | 0.003 |
| vllm_W8A16 | 0% | 0.0% | 0.0% | 0.0012 / 0.0016 | 0.003 |

## What it says

- **This 8-bit copy meets Team 10's k3 limit with a wide margin.** Pooled k3 is 0.00123 (0.00096 to 0.00151), 33 times below 0.05 even at the top of its interval; 0.80% of sampled tokens are outside the trust region. No category's interval reaches 0.05 (the highest upper end is 0.0030); indic is the largest (k3 0.00269). No prompt and no simulated step exceeds 0.05 (largest prompt 0.003).
- **Against the 4-bit run on the same recipe:** k3 is 97 times smaller (0.1186 for W4A16). The only change was the bit-width, so the failure of the 4-bit copy is a bit-width effect of this recipe, not of the pipeline.
- **It is not free:** the share of tokens outside the trust region is 0.80% against 0.32% for the unquantized model, and their intervals do not overlap ([0.52%, 1.10%] vs [0.18%, 0.48%]); k3 0.00123 vs 0.00080 (intervals overlap); top-1 agreement 97.77% vs 98.16% (intervals overlap).
- **Against llama.cpp Q8_0 on the same model and prompts** (k3 0.0018, [0.0015, 0.0023]): the intervals overlap, so the data do not rank them. The engines and kernels differ, so this is a comparison of two 8-bit paths, not of two samplers.
- **No speed gain here:** 1.02x the vLLM baseline in batched throughput on a T4 (the Marlin kernel is used; the folder is 0.58 of the base size). The memory saving is real, the speed saving was not seen on this GPU.
- **Behaviour is close to the baseline:** 194 of 400 rollouts end at an end-of-text token, against 193 for the baseline (the 4-bit copy had 156), and the new tokens total 75001 against 74005.

## Limits

- **One recipe, one calibration set, one seed.** GPTQ calibrated on web text (fineweb-edu), not code; RTN, other group sizes or a code calibration were not run. The result is for 8-bit weights of this recipe on this model.
- **A T4 computes in fp16,** the reference is bf16; the baseline row shows the gap is small, but the exact bf16 GPU path was not run (it needs an L4 or A100).
- **vLLM's tokens/s is batched throughput** (all 400 sequences at once), not the single-stream decode speed of the llama.cpp rows; compare it only with the vLLM baseline. No training or kernel speed claim is made, so no gradient-coverage check applies.
- **The step shares** are drawn from 50 prompts with completions of at most 256 tokens (Team 10's are 1,536 or more); read them as indicative. With k3 this far below 0.05 the conclusion does not depend on them.
- **The kernel line** comes from the vLLM log of the sampling process; the log holds the smoke and the real load, and both used the same kernel.
- **This is the same run's baseline:** the `vllm_fp16` row reproduces the one of the W4A16 run in every quality number shown (same seed, same prompts); its batched tok/s differs between the two runs (2682.63 and 2778.89), so each speed ratio is against the baseline of its own run.
- The quantized folder (a zip of about 1.8 GB) is not committed; releasing any model file is TSAI's decision (Qwen2.5-Coder-1.5B is Apache-2.0). The token-id dumps are not committed either.
