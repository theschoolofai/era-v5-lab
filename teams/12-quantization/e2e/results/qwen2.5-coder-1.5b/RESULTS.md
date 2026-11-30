# One checkpoint to packaged files: Qwen/Qwen2.5-Coder-1.5B @ `df3ce67c0e24`

**Run:** Kaggle (2 x Tesla T4), notebook `e2e-4fb944ce3721`, 2026-11-30T06:31:36 to 2026-11-30T10:13:25, run by SomaKorada07. One checkpoint, one seed, MMLU and ARC-Challenge only (full splits). Every number below is read from `chain.json`, `release.json`, `scores_long.json` and `paired.md`.

## The chain

Each stage's inputs are the outputs of an earlier stage or files of the checkpoint, byte for byte (sha256); `chain.py verify` checks it.

| # | Stage | Format | Tool | Inputs | Outputs |
|---|---|---|---|---|---|
| 0 | convert | bf16 | llama.cpp b11669 convert_hf_to_gguf.py --outtype bf16 | 7 file(s), first `config.json` (984abd4b3f21) | 1 file(s), first `Qwen2.5-Coder-1.5B-bf16.gguf` (6f821506f93c) |
| 1 | score | bf16 | eval_wide: guard test checks 1 to 4, then MMLU and ARC-C (llama-cpp-python in process) | 1 file(s), first `Qwen2.5-Coder-1.5B-bf16.gguf` (6f821506f93c) | 4 file(s), first `bf16/arc_challenge.samples.jsonl` (1c488033a1c9) |
| 2 | quantize | Q8_0 | llama-quantize b11669 (output layer Q8_0 below 8 bits) | 1 file(s), first `Qwen2.5-Coder-1.5B-bf16.gguf` (6f821506f93c) | 1 file(s), first `Qwen2.5-Coder-1.5B-Q8_0.gguf` (408b008bce23) |
| 3 | score | Q8_0 | eval_wide: guard test checks 1 to 4, then MMLU and ARC-C (llama-cpp-python in process) | 1 file(s), first `Qwen2.5-Coder-1.5B-Q8_0.gguf` (408b008bce23) | 4 file(s), first `Q8_0/arc_challenge.samples.jsonl` (855945d5a8e9) |
| 4 | quantize | Q6_K | llama-quantize b11669 (output layer Q8_0 below 8 bits) | 1 file(s), first `Qwen2.5-Coder-1.5B-bf16.gguf` (6f821506f93c) | 1 file(s), first `Qwen2.5-Coder-1.5B-Q6_K.gguf` (8f256a5736c0) |
| 5 | score | Q6_K | eval_wide: guard test checks 1 to 4, then MMLU and ARC-C (llama-cpp-python in process) | 1 file(s), first `Qwen2.5-Coder-1.5B-Q6_K.gguf` (8f256a5736c0) | 4 file(s), first `Q6_K/arc_challenge.samples.jsonl` (ef6a32e05343) |
| 6 | quantize | Q5_K_M | llama-quantize b11669 (output layer Q8_0 below 8 bits) | 1 file(s), first `Qwen2.5-Coder-1.5B-bf16.gguf` (6f821506f93c) | 1 file(s), first `Qwen2.5-Coder-1.5B-Q5_K_M.gguf` (521b95dbcd02) |
| 7 | score | Q5_K_M | eval_wide: guard test checks 1 to 4, then MMLU and ARC-C (llama-cpp-python in process) | 1 file(s), first `Qwen2.5-Coder-1.5B-Q5_K_M.gguf` (521b95dbcd02) | 4 file(s), first `Q5_K_M/arc_challenge.samples.jsonl` (2c514d7bff49) |
| 8 | quantize | Q4_K_M | llama-quantize b11669 (output layer Q8_0 below 8 bits) | 1 file(s), first `Qwen2.5-Coder-1.5B-bf16.gguf` (6f821506f93c) | 1 file(s), first `Qwen2.5-Coder-1.5B-Q4_K_M.gguf` (eca19a2ba641) |
| 9 | score | Q4_K_M | eval_wide: guard test checks 1 to 4, then MMLU and ARC-C (llama-cpp-python in process) | 1 file(s), first `Qwen2.5-Coder-1.5B-Q4_K_M.gguf` (eca19a2ba641) | 4 file(s), first `Q4_K_M/arc_challenge.samples.jsonl` (7d5df2a32ecd) |
| 10 | paired |  | eval_wide paired.py: McNemar test of each format against bf16, item by item | 10 file(s), first `bf16/arc_challenge.samples.jsonl` (1c488033a1c9) | 2 file(s), first `paired.md` (8ba307317ae0) |
| 11 | w8a16 |  | llm-compressor 0.15.0 GPTQ W8A16 (8-bit symmetric weights, group size 128, lm_head kept in bf16), rollout_vllm_w8a16.ipynb a7d1c529316b | 1 file(s), first `model.safetensors` (535485b26038) | 8 file(s), first `w8a16/chat_template.jinja` (cd8e9439f057) |

Checkpoint: `model.safetensors` 3,087,467,144 bytes, sha256 `535485b26038ac24f4e8a86e1a73ed417d8992e3192f6305b7fcc4fb92efa210`, equal to the sha256 Hugging Face lists for revision `df3ce67c0e24480f20468b6ef2894622d69eb73b`.

## The files

private Kaggle dataset somakorada/era-v5-g12-qwen25coder15b-w8a16-q8-0 (manifest.sha256 in teams/12-quantization/rollout/handoff/); the bf16, Q6_K, Q5_K_M and Q4_K_M GGUFs were deleted after scoring and exist as hashes only

| File | Stage | Kept as a file | Bytes | sha256 |
|---|---|---|---:|---|
| `Qwen2.5-Coder-1.5B-bf16.gguf` | convert | no (hash only) | 3,093,668,832 | `6f821506f93c9a9c818c75061f1ba4bd72423da36fcf0a457014f95b188eca4f` |
| `Qwen2.5-Coder-1.5B-Q8_0.gguf` | quantize | yes | 1,646,572,512 | `408b008bce23ad9279c66194a6872d055400f3ad2138ccfac117edff8779f37f` |
| `Qwen2.5-Coder-1.5B-Q6_K.gguf` | quantize | no (hash only) | 1,329,259,488 | `8f256a5736c0fab500ac4f52a69fc4cc403ef6f8918fe3eb81246411afe7d4e6` |
| `Qwen2.5-Coder-1.5B-Q5_K_M.gguf` | quantize | no (hash only) | 1,181,570,016 | `521b95dbcd024745e2e36d9ca267885dfdf7243ee236217d9e89e5199ec4be31` |
| `Qwen2.5-Coder-1.5B-Q4_K_M.gguf` | quantize | no (hash only) | 1,042,568,160 | `eca19a2ba6411e6e261e1f4a96d194b6b264dc64ca4e8522300daceb17675a34` |
| `w8a16/chat_template.jinja` | w8a16 | yes | 2,507 | `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` |
| `w8a16/config.json` | w8a16 | yes | 1,511 | `c8c34baea653fdcfec8a054c364dc715af909f258ee641d11a9b34489b6ae214` |
| `w8a16/generation_config.json` | w8a16 | yes | 117 | `9000f1a5fbff76d39189a2abd3d7c93880d7a8a27f5027b0776fafac86f5aac5` |
| `w8a16/model.safetensors` | w8a16 | yes | 1,797,790,344 | `b3e496844d0c97320e142dc6d4e3d3a338807bc6ea908ca02419f9de7e8e6547` |
| `w8a16/quantize_meta.json` | w8a16 | yes | 615 | `c8c168f98f61916faa5b5b0d2da8a24cb7b8ec0624e64270a84e9081661fc679` |
| `w8a16/recipe.yaml` | w8a16 | yes | 323 | `2bdbef911db2e849872903cb7f7b9f0d421387aaf60a15d5fd34c1aeac3620dc` |
| `w8a16/tokenizer.json` | w8a16 | yes | 11,421,892 | `3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8` |
| `w8a16/tokenizer_config.json` | w8a16 | yes | 695 | `35c37fe281bb6e5ed2a6699349c8dc7191a79c4c829abbffab33133908f11daa` |

## GGUF scores against bf16 (llama.cpp b11669, llama-cpp-python, guard checks 1 to 4 at their defaults)

| Format | arc_challenge (n) | mmlu (n) | Guard |
|---|---|---|---|
| bf16 | 39.7 (1,172) | 53.0 (14,042) | default |
| Q8_0 | 40.1 (1,172) | 53.0 (14,042) | default |
| Q6_K | 39.2 (1,172) | 52.7 (14,042) | default |
| Q5_K_M | 39.9 (1,172) | 52.2 (14,042) | default |
| Q4_K_M | 38.7 (1,172) | 51.5 (14,042) | default |

Paired against bf16 on the same items (differences in points, McNemar test), from `paired.md`:

| Format | Task | n | Base | Format | Difference (95% CI) | b / c | McNemar p |
|---|---|---|---|---|---|---|---|
| Q4_K_M | mmlu | 14042 | 53.0 | 51.5 | -1.5 (-2.0 to -1.0) | 728 / 514 | 0.000 |
| Q4_K_M | arc_challenge | 1172 | 39.7 | 38.7 | -0.9 (-2.5 to +0.6) | 50 / 39 | 0.289 |
| Q5_K_M | mmlu | 14042 | 53.0 | 52.2 | -0.8 (-1.3 to -0.4) | 476 / 357 | 0.000 |
| Q5_K_M | arc_challenge | 1172 | 39.7 | 39.9 | +0.3 (-0.8 to +1.3) | 17 / 20 | 0.743 |
| Q6_K | mmlu | 14042 | 53.0 | 52.7 | -0.3 (-0.6 to -0.0) | 249 / 201 | 0.027 |
| Q6_K | arc_challenge | 1172 | 39.7 | 39.2 | -0.4 (-1.3 to +0.4) | 15 / 10 | 0.424 |
| Q8_0 | mmlu | 14042 | 53.0 | 53.0 | +0.0 (-0.2 to +0.3) | 142 / 145 | 0.906 |
| Q8_0 | arc_challenge | 1172 | 39.7 | 40.1 | +0.4 (-0.3 to +1.2) | 7 / 12 | 0.359 |

## Reading the tables

- Intervals that exclude zero in the paired table (a measured difference from bf16, whatever the p < 0.01 rule says): Q4_K_M mmlu -1.5 (-2.0 to -1.0), p < 0.001; Q5_K_M mmlu -0.8 (-1.3 to -0.4), p < 0.001; Q6_K mmlu -0.3 (-0.6 to -0.0), p 0.027.
- Q6_K passes `docs/bitwidth_proposal.md`'s rule (an MMLU p below 0.01 fails; here p 0.027), but its MMLU interval excludes zero: it is a small measured loss, not a zero as for Q8_0. The proposal names Q6_K as the candidate when size matters; on its three earlier Q6_K models the MMLU p was 1.00, 0.47 and 0.50.
- Q4_K_M: the rollout k3 0.04678 has a 95% interval [0.03641, 0.06211] that straddles Team 10's limit of 0.05: the data do not say whether it is under the limit.

## Rollout mismatch of the W8A16 copy in vLLM, against the PyTorch bf16 reference (Team 10's limit: k3 0.05)

vLLM 0.33.0 on a T4 (fp16), 50 prompts x 8 rollouts, at most 256 new tokens, temperature 1, scored by the PyTorch bf16 model; rollout_vllm_w8a16.ipynb a7d1c529316b

| Format | Outside [0.8, 1.2] (95% interval) | k3 (95% interval) | Top-1 (95% interval) |
|---|---|---|---|
| vllm_fp16 | 0.32% [0.18%, 0.48%] | 0.00080 [0.00061, 0.00101] | 98.16% [97.83%, 98.49%] |
| vllm_W8A16 | 0.80% [0.52%, 1.10%] | 0.00123 [0.00096, 0.00151] | 97.77% [97.30%, 98.17%] |

## Rollout mismatch of the GGUF samplers, against the PyTorch bf16 reference

llama.cpp b11669 samplers, 50 balanced prompts x 8 rollouts, scored by the PyTorch bf16 model (rollout_mismatch.ipynb 1edb192ad957). The GGUF files of that run were deleted after use and not hashed; their sizes equal those of the files in this chain (1646572512, 1329259488, 1181570016, 1042568160 bytes), and the Q8_0 file was rebuilt four times with the same sha256.

| Format | Outside [0.8, 1.2] (95% interval) | k3 (95% interval) | Top-1 (95% interval) |
|---|---|---|---|
| bf16 | 0.31% [0.17%, 0.49%] | 0.00066 [0.00051, 0.00084] | 98.30% [97.93%, 98.67%] |
| Q8_0 | 1.58% [1.10%, 2.11%] | 0.00184 [0.00145, 0.00228] | 97.69% [97.21%, 98.18%] |
| Q6_K | 6.20% [5.06%, 7.34%] | 0.00533 [0.00434, 0.00643] | 96.26% [95.45%, 97.01%] |
| Q5_K_M | 13.75% [11.95%, 15.55%] | 0.01239 [0.01042, 0.01447] | 94.07% [93.09%, 95.11%] |
| Q4_K_M | 25.45% [22.47%, 28.16%] | 0.04678 [0.03641, 0.06211] | 90.28% [88.70%, 91.80%] |

## Limits

- One checkpoint, one seed; MMLU and ARC-Challenge are English tasks (Belebele is left out: every request is truncated at the 4,096-token context with this tokenizer).
- The bf16, Q6_K, Q5_K_M and Q4_K_M GGUFs were deleted after scoring; their hashes are in the chain. Only the Q8_0 GGUF and the W8A16 folder exist as files (private Kaggle dataset, lab tests only).
- The W8A16 stage ran in another notebook; its input checkpoint was not hashed there. It is tied to the revision and to Hugging Face's sha256, and its outputs are those listed by that run's own manifest.
- The rollout-mismatch scores come from separate notebooks (their GGUF files were not hashed; sizes match); they are attached to the chain, not produced by it.
