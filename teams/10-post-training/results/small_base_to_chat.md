# Small base-to-chat run: SmolLM2-360M, Dolly SFT then GRPO on GSM8K (Lab 5, 28-29 Nov 2026)

**Status: final.** SFT (run v5) and GRPO (run k5, commit `e7ee38e6`) are final. The GRPO half of run v5 is **invalid**
(stop-token bug, below); its numbers are kept only as the record of the bug. Both runs used this branch's own optimizer
switch (`optim`); after the merge with `g10-week5-post-training` the same configs use the shared `capstone/hybrid_optim.py`
via `optimizer` (same Muon / AdamW split; resume and pause tests pass with both optimizers).

**Evidence level: surrogate, one seed.** SmolLM2-360M base (dense, tied head, its own tokenizer) continues E9
(`e9_sft_before_rl.md`): E9 screened SFT models for RL signal but never ran RL. What transfers to the capstone is the
order of the stages and the AdamW / Muon comparison, not the numbers.

## Setup

- Code: `capstone/kaggle_e2e/stage.py` (stages), `push.py` (one private Kaggle kernel, 2 x T4). Run v5 = commit
  `a3d2c03e`, 35,361 s, every stage exit 0. Pinned sources: SmolLM2-360M `f8027fd0`, databricks-dolly-15k `bdd27f4d`,
  allenai/RLVR-GSM `b1488451`.
- SFT data: Dolly (human-written, CC-BY-SA), G10 ChatML v0 via `sft/convert.py`, effort tier 1k. Decontamination (Team 9
  fingerprints v2 + canary scan): 4 of 15,011 rows flagged and dropped; 14,768 train / 200 test rows (hash split).
- RL data: GSM8K train problems from RLVR-GSM (human-written; no added instruction text): 4 of 7,473 flagged against
  GSM8K test and dropped; 7,213 train / 256 held-out. Evaluation: 300 fixed GSM8K test problems. **Surrogate-only mechanics run (`SmolLM2-360M`):** `RLVR-GSM` is GSM8K train and is **excluded from capstone RL v1 training** under TSAI's 21 Nov benchmark rule (`rl-math-omr-aops-v1` is used instead per Team 1 `#914`).
- Prompt parity: RL prompts (`apply_chat_template`, G10 template, effort 1k) equal the SFT rows' prompt ids on 300 / 300
  rows, before and after SFT.
- SFT recipe: E9 arm A1 (full fine-tune, FP32, lr 1e-4, 150 updates x 8,000 supervised tokens, packing, gradient
  checkpointing); Hybrid Muon arm: 2-D weights on Muon (lr 0.002, 361.76M parameters incl. the tied embedding), the rest
  (62.4K) on AdamW.

## SFT results (valid)

| model | GSM8K acc (300, greedy) | closed turn | Dolly test bpb | format valid (200) | forgetting bpb (G5 held-out v1) |
|---|---|---|---|---|---|
| base | 2.7% | 0% | 0.781 | 0 | 0.985 |
| SFT AdamW | 3.0% | 95% | 0.650 | 166 | 0.995 (+0.010) |
| SFT Hybrid Muon | 2.7% | 92% | 0.654 | 166 | 1.025 (+0.040) |

| SFT arm | train s (T4) | real tok/s | optimizer share of step | last loss | mean loss last 20 | CUDA peak |
|---|---|---|---|---|---|---|
| AdamW | 6,007 | 492 | 0.28% | 1.779 | 1.885 | 7.6 GB |
| Hybrid Muon | 7,086 | 417 | 7.0% | 1.599 | 1.881 | 8.3 GB |

Reading: Dolly SFT at 360M closes 95% of turns (E9 A1: 96%) and leaves GSM8K where the base is (one seed, 300 problems:
a 1-point gap is within noise). Hybrid Muon is 18% slower, ends with a lower last-batch loss but the same mean loss over
the last 20 updates, slightly worse test bpb and four times the forgetting (+0.040 vs +0.010; english, code and Indic
groups all worse). At E9's recipe, Muon gives no SFT gain here and forgets more.

## GRPO results (run k5, valid)

Both arms start from SFT AdamW. objective_v1, 16 prompts x 8 samples per step at temperature 1, max 384 new tokens,
lr 1e-6 (Hybrid: Muon lr 2e-5), 100 steps each, rollouts end on `<|im_end|>`. Screen: 128 train prompts x 8 samples.

| | value |
|---|---|
| screen samples at the 384-token cap | 1.95% (mean 73 tokens) |
| screen pass rate | 2.25% |
| mixed prompts (0 < passes < 8) | 20 of 128 = 15.6% (histogram 0:108, 1:18, 2:1, 3:1) |
| groups carrying gradient per step (of 16) | AdamW 4.5, Hybrid Muon 4.7 |
| step time (T4) | AdamW 112 s, Hybrid Muon 113 s |
| held-out reward (256 problems, k=1), step 0 -> 100 | AdamW 2.0% -> 3.1%, Hybrid Muon 2.0% -> 2.3%; range 0.8-3.5% with no trend |

| model | GSM8K acc (300, greedy) | closed turn | Dolly test bpb | format valid (200) | forgetting bpb |
|---|---|---|---|---|---|
| SFT AdamW (start) | 3.0% | 95% | 0.650 | 166 | 0.995 |
| + GRPO AdamW | 3.0% | 95% | 0.650 | 162 | 0.995 |
| + GRPO Hybrid Muon | 2.3% | 95% | 0.650 | 158 | 0.995 |

Reading: the screen clears E9's ~10% mixed-group line (15.6%), yet 100 GRPO steps changed nothing measurable with either
optimizer: GSM8K and held-out reward move within noise (one problem in 300 is 0.33 points; held-out standard error is
about 0.9 points), and bpb and forgetting are unchanged to the third decimal, so the weights barely moved. Mixed groups
are necessary but not sufficient at this step size: about 4.5 gradient-carrying groups per step at lr 1e-6 over 100 steps
is too little update. What this run does not show: that GRPO cannot help at 360M (a larger learning rate or more steps
were not tried), or that Muon is worse for GRPO (the 0.7-point gap is 2 problems).

## GRPO in run v5: invalid (stop-token bug)

The RL loop ended rollouts on the tokenizer's eos (`<|endoftext|>`), but a G10 ChatML turn ends with `<|im_end|>`.
Rollouts therefore ran past the answer into invented turns: 99.4% of screen samples and 98.8% of held-out samples hit the
384-token cap (mean 383 tokens), against 95% closed turns in ~44 tokens for the same model under greedy evaluation with
the right stop token. Rewards were scored on that text, so the screen (16 of 128 mixed) and both GRPO runs (AdamW 100
steps, Hybrid Muon 97 steps, no held-out trend) measure the bug, not GRPO or Muon. Fix: `model.stop_token` in the RL loop,
and a screen check that stops a run whose samples mostly hit the cap.

## Weights

Kept as private Kaggle kernel output of `g10-e2e-full` version 5 (not in the repository). sha256:
SFT AdamW `5707a0413fb82dcccb8fe66d4b354ac66ae02a2b1543e21348b0db7a2852e8d1`, SFT Hybrid Muon
`3913bbd2b053e9a77ba2ab33294c0ddba7eefc6a7c3c1ef2f39e71fd2ca9e2cd`.

## Performance

| what | measured |
|---|---|
| `rl-data/build_gsm.py`, 7,473 RLVR-GSM rows | 1.44 s wall, 3 runs (~5,200 rows/s incl. Parquet load) |
| GRPO memory probe on T4, `sampler_max_rows` 64 | peak 12.0 of 14.6 GB (limit 90%); run v4 without chunking ran out of memory |
| `hf_batch` chunking cost, 128 rows x 64 new tokens, tiny Llama on CPU, 3 runs | one call 1.49 s; chunks of 64 1.74 s (+17%); chunks of 32 2.23 s |
| SFT on T4 (150 updates x 8,000 tokens) | AdamW 492 tok/s, Hybrid Muon 417 tok/s |
| GRPO step on T4 (16 x 8 rollouts, 384 max new tokens) | AdamW 112 s, Hybrid Muon 113 s |

Chunking is off unless `train.sampler_max_rows` is set, so existing configs keep their speed.

## Cost

Kaggle GPU: 15.84 h used of the 20 h plan (v1-v4 1.00 h of failed attempts, v5 9.82 h, k5 5.02 h).
