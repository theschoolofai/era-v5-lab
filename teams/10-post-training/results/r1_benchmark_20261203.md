# T10 R1: post-training benchmark beyond the effort suite (3 Dec 2026)

**Open stand-in, not the capstone model.** Qwen/Qwen2.5-1.5B-Instruct @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
(Apache-2.0), its own chat template, greedy (temperature 0), one 16 GB CUDA GPU, batch 1. The numbers show that the
harness, the new slots and Stage C run end to end and what they measure; they say nothing about the G5 model.

TSAI's R1 ask: run the benchmark beyond the effort suite, meaning the tool, Indic and general slots, and Stage C. The review
repository holds no evaluation file, so the interface is a standalone module, `eval/r1_benchmark.py` (described in
`eval/README.md`, section R1), for TSAI to port.

## What changed

| Item | Before | Now |
|---|---|---|
| Slots resolved | v1 55 of 100; v2 proposal 85 (no run) | v3 proposal 100 of 100 (`eval/effort_manifest_v3_proposed.json`, `manifest_sha256` `b7c85f5051dc5ea3af2579c2c7628d90134dc1da7e4389c743b9b8107a43bfc5`) |
| Indic slots | 15 unavailable (no source) | 15 items from Team 10 `eval`-only templates (14 Marathi, 1 Hindi), answers re-derived at run time, none stored |
| Tool (20) and general (10) slots | never run | Stage B and Stage C run |
| Stage C | never run | run on all 14 preregistered slots (4 code, 4 math, 2 tool, 2 general, 2 Indic) |
| Model config | none | every plan and run takes `{name, context}`; the tests take it as an input (`R1_CONFIG`) |

Two bugs found and fixed on the way, each with a test in `eval/test_r1_benchmark.py`:
1. `HFBackend.prompt_ids` returned the key names `['input_ids', 'attention_mask']` with transformers 5, where
   `apply_chat_template(tokenize=True)` returns a `BatchEncoding`; it now reads `input_ids` (both return types tested).
2. The first `r1_benchmark.run` draft did not apply the suite's fixed `api_call` / `answer_key` format lines, and its
   prompt resolver did not pass the math answer reader. Runs from that draft were deleted, not reported. In the code
   that is committed, the defaults are the ones `effort_suite.py run` uses (instruction sha256 `728cb5c0…` for
   `api_call`, `00708ac0…` for `answer_key` in every record).

## Stage B: the 45 new slots, every label, common cap 1024

`results/r1_benchmark_20261203/stageB/` (180 cells, 180 ran; `effort_stageB.jsonl` sha256 `5f96ce47ec37e58f123fb0cb0d6c218f3fe6732b933851e70390c65eb9d77ee7`).

| category | 1k | 4k | 16k | 64k | median tokens | censored at cap |
|---|---:|---:|---:|---:|---:|---:|
| tool_agentic (20) | 11 | 12 | 12 | 11 | 32.5 | 0 of 80 |
| general (10) | 6 | 6 | 6 | 6 | 2 | 0 of 40 |
| indic (15) | 1 | 0 | 0 | 1 | 181 to 218 | 3 of 60 |

- The label changes nothing at a fixed cap: against 1k, 43 of 45 prompts score the same at each higher label (1 gained,
  1 lost; `summary.json` `matched_vs_1k`), and the median length change is 0 tokens.
- **General:** 6 of 10 is one above the best constant letter (always E scores 5 of 10, `eval/README.md` v2 section). Ten
  QASC slots cannot separate this model from a constant answer.
- **Indic:** 54 of the 58 misses are `no answer tag` (3 `wrong answer`, 1 `answer is not an integer`). Every template prompt asks, in its own language, for the final
  answer inside `<answer>...</answer>` (the template lint in `rl/indic/generate.py` enforces it); the stand-in answers in
  Marathi prose without the tag. This is a format result for the stand-in, not a checker gap.
- **Tool:** one API-Bank slot (`tool_agentic-16`) is correct at 4k and 16k only; the other 19 give the same result at every label.

## Stage C: label budget + 1024 reply allowance, bounded by the context (32,768 here)

`results/r1_benchmark_20261203/stageC/` (new categories, sha256 `eae08dfb003fc4cbdcaae2e9bd900eca0cecc283341b0c5982c2d15de3f22e4a`) and
`results/r1_benchmark_20261203/stageC_code_math/` (code and math, sha256 `8d5f0f308f7c2d590cc659f4225b30e08e51e7e48b1d94dd7081ae16d6e5d491`).
Code was scored by `rl-data/stdio_check.py` in its Docker sandbox (no network, read-only, all capabilities dropped).

| category (slots) | 1k (cap 2048) | 4k (cap 5120) | 16k (cap 17408) | 64k | median tokens 1k / 4k / 16k |
|---|---:|---:|---:|---|---|
| code (4) | 0 of 4 | 0 of 4 | 0 of 4 | unsupported | 608 / 644 / 635 |
| math (4) | 3 of 4 | 3 of 4 | 3 of 4 | unsupported | 497 / 448 / 506 |
| tool_agentic (2) | 1 of 2 | 1 of 2 | 1 of 2 | unsupported | 31 / 31 / 31 |
| general (2) | 1 of 2 | 1 of 2 | 1 of 2 | unsupported | 2 / 2 / 2 |
| indic (2) | 0 of 2 | 0 of 2 | 0 of 2 | unsupported | 470 / 331 / 8831 |

- 42 cells ran, 14 unsupported: at context 32,768 the 64k budget (65,536) cannot fit next to any prompt, so every 64k
  cell is recorded `unsupported` with the reason and never run at a smaller cap.
- With room to think, the stand-in still writes the same length at every label (code medians within 6%, math within 13%).
  The 16k Indic median (8,831) is one reply of 253 tokens and one that repeats a phrase until the 17,408 cap, not reasoning.
- Code misses: 11 `wrong answer on a test`, 1 `error on a test`. Math misses: 3 `wrong answer`.

## The same plan at the dry-run-2 config

`r1_config_dryrun2.json` is `dryrun2-1234`, context 2048 (its checkpoint manifest `block_size`). Only 1k is testable:

```
$ python teams/10-post-training/eval/r1_benchmark.py ceilings --prompt-tokens 400
{"config": "dryrun2-1234", "context": 2048, "labels": {"1k": {"budget": 1024, "cap": 1648, "testable": true, "note": "bounded by context 2048 to 1648"}, "4k": {"budget": 4096, "cap": 1648, "testable": false, "note": "context 2048 cannot hold prompt 400 + budget 4096"}, "16k": {"budget": 16384, "cap": 1648, "testable": false, "note": "context 2048 cannot hold prompt 400 + budget 16384"}, "64k": {"budget": 65536, "cap": 1648, "testable": false, "note": "context 2048 cannot hold prompt 400 + budget 65536"}}}
```

At the production context TSAI sets on 5 Dec, the same command and `R1_CONFIG=PROD.json` on the tests give the table for
that config.

## Cost

| run | cells ran | generated tokens | generation wall s | tok/s (batch 1) | process wall | peak device memory |
|---|---:|---:|---:|---:|---|---|
| Stage B, new categories | 180 | 19,557 | 305.3 | 64.1 | 5:03 | 5,024 MiB |
| Stage C, new categories | 18 | 19,457 | 286.3 | 68.0 | 4:41 | 5,024 MiB |
| Stage C, code and math | 24 | 14,297 | 218.3 | 65.5 | 3:42 | 4,359 MiB |

Peak device memory is the largest reading of the device counter, sampled every 5 s (idle reading 472 MiB), so it
includes the CUDA context. Idle time between cells is not resolved: the summed per-cell generation time (305.3 s for
Stage B) and the process wall time (5:03, including the model load) agree to about 1%, so it is small but not measured.

## Commands

```bash
# CPU tests (no model, no network); the R1 tests at any config with R1_CONFIG=FILE
python -m pytest teams/10-post-training/eval -q -p no:cacheprovider
# 119 passed, 2 skipped (the 2 v2 tests that need EFFORT_V2_DATA)

# manifest (deterministic; test_the_builder_is_deterministic rebuilds it)
python teams/10-post-training/eval/effort_suite.py build-v3-manifest --out teams/10-post-training/eval/effort_manifest_v3_proposed.json
# {"manifest_sha256": "b7c85f5051dc5ea3af2579c2c7628d90134dc1da7e4389c743b9b8107a43bfc5", "resolved": 100}
python teams/10-post-training/eval/effort_suite.py verify --manifest teams/10-post-training/eval/effort_manifest_v3_proposed.json \
    --categories tool_agentic,general,indic --source-dir qasc=DIR/qasc --source-dir api_bank=DIR/api-bank
# "prompts_verified": 45

# runs (CFG.json = {"name": "qwen2.5-1.5b-instruct-standin", "context": 32768}; HF_HUB_OFFLINE=1)
python teams/10-post-training/eval/r1_benchmark.py run --stage B --backend hf --model Qwen/Qwen2.5-1.5B-Instruct \
    --config CFG.json --out teams/10-post-training/results/r1_benchmark_20261203/stageB \
    --source-dir qasc=DIR/qasc --source-dir api_bank=DIR/api-bank
# {"stage": "B", ..., "cells_ran": 180, "cells_unsupported": 0}
python teams/10-post-training/eval/r1_benchmark.py run --stage C ... --out .../stageC          # same sources
# {"stage": "C", ..., "cells_ran": 18, "cells_unsupported": 6}
python teams/10-post-training/eval/r1_benchmark.py run --stage C ... --out .../stageC_code_math --categories code,math \
    --execute-code --source-dir code_contests=DIR/code_contests/data --source-dir hendrycks_math=DIR/hendrycks_math
# {"stage": "C", ..., "cells_ran": 24, "cells_unsupported": 8}
python teams/10-post-training/eval/r1_report.py teams/10-post-training/results/r1_benchmark_20261203/*/effort_stage*.jsonl
```

`DIR` holds the pinned files (QASC and API-Bank at the v2 revisions; `deepmind/code_contests` @ `802411c3`, the 4
Stage C shards only; `EleutherAI/hendrycks_math` @ `21a56338`, algebra and geometry train). Every prompt is re-read and
its sha256 checked against the manifest before anything runs. The math run needs `math-verify`.

## Not done, and why

- **The G5 model with the G10 template (`--backend team5`).** Needs the p1536 `tokenizer.json`, which is gitignored in
  `teams/03-tokenizer/release/` and not in the sample-1pct download. `dryrun2-1234` would test the 1k label only
  (context 2048). Needs the production checkpoint and config: **needs GPU run** after 5 Dec.
- **Stage C at 64k.** No context here holds a 65,536-token budget; recorded unsupported, as the rule says.
- **One seed, greedy.** Stage A/B on OLMoE and Qwen3.6 used two samples at T 0.7; this run is one greedy sample per cell.
- **v3 is a proposal.** `effort_manifest.json` (v1) and `effort_manifest_v2_proposed.json` are unchanged. v3 becomes
  the suite only on the lead's sign-off; the Indic slots switch to reader-approved templates once Team 2 signs them.
- **Human read of the 45 new prompts:** not done (QASC distractors can be valid; Indic items are template fills).
- Every output record carries `do_not_train: true`; the 15 Indic task ids and prompt hashes are in the manifest's
  `training_exclusion`, and `effort_suite.py guard` checks training files against them.
