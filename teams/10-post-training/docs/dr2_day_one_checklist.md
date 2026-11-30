# Team 10 dry run 2: day-one checklist (SFT and GRPO)

One page to work through before the first SFT or GRPO job on the dry run 2 (DR2) checkpoint. Each line gives a rule,
the Week 5 evidence behind it (29–30 Nov 2026) and where the code or check lives. **Nothing here was run on the DR2
checkpoint.** The evidence comes from stand-ins: a 24.7M MoE, SmolLM2-135M, and Qwen2.5 0.5B models. Treat every
size below as a reason to measure again, not as a forecast. Paths are relative to `teams/10-post-training/`.

## 0. Before anything: which branch the job runs from

| Check | Why | How |
|---|---|---|
| The job tree has the #196, #197 and #198 code | Commit `68905fde` moved #195–#198 off `g10-week5-post-training`; they reached `main` through #1022. At `0a5e4dc8`, even with #199–#203 merged in, the week 5 branch has no router freeze in `capstone/sft_g5.py`, no `neutral_generate_kwargs`, no `tail_repetition_loop` and no `--max-truncated` | `git grep -n "def neutral_generate_kwargs" -- rl-loop/policy.py` must print a line. If it prints nothing, merge `main` first |
| Open PRs #199–#203 merge together | Trial merge on `0a5e4dc8`: all five merge cleanly in sequence. Requested tests on the merged tree: 150 passed, 2 skipped (both need `EFFORT_V2_DATA`) | PR body of this file has the full matrix |
| Week 5 merged into `main` later | Only #202 conflicts with `main` (`docs/post_training_plan_v1.md` line 39, next to `main`'s line 40), and the fix is one line | Same matrix |

## 1. SFT on DR2

| # | Rule | Evidence | Where |
|---|---|---|---|
| S1 | Routers frozen by default, router checksum equal before and after | The full arm of `sft_g5.py` had been training the routers while the recipe said frozen (H7) | `capstone/sft_g5.py` (#197, on `main`); `--train-router` is the opt-out for control arms only |
| S2 | `--log-routing` before and after **every** arm. RL takes its reference routing from the post-SFT weights, not the base | H7 stand-in: after 120 steps with frozen routers, 14.6% to 19.8% of (token, layer) pairs changed their top-2 expert set. Training the router added only 8% to 9% of the shift. No method held routing still. DT moved it least, by 1.5 to 2.9 points of about 16 | `results/h7_moe_routing_shift_20261129.md` (#200) |
| S3 | **One pass** over OCR-2, no extra epochs | E9 2x2: going from 1x to 10x exposure added +0.036 bpb of forgetting (main effect +0.0358) with no generation gain. Counts between 1 and 10 were not tested | `results/e9_format_exposure_2x2_20261130.md` (#203) |
| S4 | Carry `short_x1` beside `full_x1` in the DR2 pilot. The primary endpoint is **pass**, with the `print(0)` control next to every number. "Runs" and closure are format diagnostics only | At 135M, 0 of 864 draws passed. The constant `print(0)` met the "runs" endpoint on 16 of 16 problems, so `short_x1` won on turn closure, not on correctness | same |
| S5 | Score full-trace models at **≥ 2,048** new tokens | At 1,024 tokens, full-trace models were cut off in 69% to 88% of draws and looked like format failures | same |
| S6 | Gate forgetting **per slice**, with Indic reported separately from en/sci/math/code | The aggregate hid opposite signs: short rows forgot less on en, sci and math, and more on code and 10 of 11 Indic slices | `capstone/forget_bpb_kept.py` already writes `slices`. **Open:** `sft/tests/forgetting.py` gates only the aggregate |
| S7 | Keep **FP32 master weights** | Step 1 moved 99.97% to 100% of the FP32 entries. Stored in BF16, the same update would have moved 2.2% | E9 2x2 (#203); `rl-loop/train.py` `fp32_master` defaults to true |
| S8 | Report `tail_repetition_loop` next to `hit_budget` for every invalid generation | H12 (Qwen3-8B surrogate): 34 of 76 invalid DT + markers generations (44.7%) were repetition loops, against 4 of 58 (6.9%) for tuned full FT. A double budget is not expected to close that gap | `sft/bench/gen_diagnostics.py` (#196, on `main`); `results/h12_8b_rep_loop_and_olmoe_decode_20261129.md` (#200) |
| S9 | Keep the trained weights until every probe is done | E9's eight weight files were deleted with the volume, so any further probe means retraining | `capstone/keep_weights.py`; `capstone/dryrun2_dt_compare.py --keep-weights-dir` |

## 2. GRPO on DR2

| # | Rule | Evidence | Where |
|---|---|---|---|
| R1 | Sampler neutral: `repetition_penalty=1.0` and the other `generation_config.json` warpers turned off. Read the real checkpoint's `generation_config.json` | With the checkpoint's own config (`repetition_penalty=1.05`), even an **exact** bf16 copy showed k3 0.0170 and 12.2% of tokens outside `[0.8, 1.2]`. Neutralised: 0.079%. Without the fix, `objective_v1`'s mask fires on penalty noise alone | `rl-loop/policy.py` `neutral_generate_kwargs` (#196, on `main`); `results/quant_rollout_tis_mbpp_20261130.md` gate G2 (#203) |
| R2 | Truncation screen before training | It stops at the screen when too many samples are cut off (`NO_GO_TRUNCATED`) | `capstone/rl_job_v1.py --max-truncated` (#198, on `main`) |
| R3 | HF decode: `use_cache=True` plus `pin_experts_for_decode` | OLMoE-1B-7B on an H200 (transformers 5.22.1): `config.json` ships `use_cache: false`, so every token re-read the whole prefix. `generate()` also switched `grouped_mm` experts to `batched_mm`, which ran out of memory at 256 rows. Both failures were silent | `rl-loop/policy.py`, `rl-loop/rollout.py` (#201) |
| R4 | LoRA arm: check that the sampler holds the update, `retained_proj >= 0.5`, using the streaming merge | #199's LoRA arm at lr 1e-5: on the saved step-40 adapter, 6.5% of merged entries changed after the bf16 cast, and the sampler held about 21% of the update (#199 review thread). The 0.5 floor is a judgement call, not a measurement. The streaming merge also cuts peak sync tensor bytes from 2,047.5 MB to 715.8 MB at 0.5B, with identical bytes | `rl-loop/lora_sync_guard.py` (#202). **Open:** not wired into `train.py` yet; the wiring belongs to #199 |
| R5 | Matched-lr rerun: full FT 5e-6, LoRA 1e-4 to 2e-4, DT `alpha_steps` = `steps` × `ppo_epochs`, `save_trainable` in every arm for the forgetting check, the #914 v3 pool, a second seed if the budget allows | #199 ran each arm at its own lr (full 1e-6, LoRA 1e-5), so it ranks nothing. Its 40 steps squeezed the paper's 150-step alpha ramp | `rl-loop/config/dr2_matched_compare_template.yaml` (template, not run) |
| R6 | Know the trainer's limits before booking GPU time | `train.lora` and `train.dt` both raise on `model.kind: team5_adapter`, so on DR2 only the full arm runs through `rl-loop/train.py`. DT `targets: gate` needs `nn.Linear` `gate_proj` layers (a dense HF model). An HF OLMoE under transformers 5.x stores its experts as fused 3D tensors, so DT raises `no nn.Linear matched` | `rl-loop/test_dr2_template_config.py` checks both |
| R7 | `objective_v1` as written: symmetric `[0.8, 1.2]`, `ppo_epochs: 1`. Do not raise the lr to go faster | 0.5B coder model: four updates per batch gave +2.7 points, below the 3-point line and inside the 2.9-point redraw noise. A 4x lr gave the same pass@1 and cut token entropy by 61% | `results/rl_objective_mbpp_20261129.md` (#200) |
| R8 | **Quantized-rollout contract.** Do not run stock `objective_v1` when a meaningful share of tokens falls outside the band. Use `algo: dr_grpo` with `tis_clip: 2.0`, or decouple (mask the learner's own ratio and put a clipped weight on the sampler ratio). Keep `max_k3 <= 0.05` as a hard stop wherever `objective_v1` is the objective. Alarm on `masked_frac` at the first update when `ratio_source` is `rollout_lp` | `objective_v1` on 4-bit-class rollouts lost the whole RL gain: Vq − Vb = −4.39 points (98.33% interval −6.74 to −2.15). It broke at 22% to 26% of tokens outside the band and was fine at 0.08%. `dr_grpo` learned with or without TIS. The 2% alarm line is provisional, not measured. `objective_v1` with an 8-bit-class copy, the plan of record, was **not** run live | `results/quant_rollout_tis_mbpp_20261130.md` (#203); the `variants` block in the template |
| R9 | GSPO only after calibration: read `seq_ratio_p95` and `seq_ratio_p99`, then set `clip_eps` | The default 0.2 on the sequence ratio is about 500 times wider than the paper's `1 − 3e-4 / 1 + 4e-4`, and it rarely clips. `GSPOClipWarning` fires above 0.01. **Open:** the stats are not in the trainer log yet | `rl-loop/grpo.py` `gspo_ratio_stats` (#201) |
| R10 | No "RL newly solved" claim without a fresh base redraw | Worked case: base redraw 5/68, trained 8/68, +4.412 points, interval −4.412 to +13.235, `inconclusive` | `eval/rediscovery.py` (#200) |
| R11 | At every evaluation, log token entropy, length stats with the share at the cap, and the failure-reason split | In every 0.5B coder run, pass@1 rose while entropy fell by a third, and every gain was "the program now runs" | `train.py` eval rows already carry `length_stats` and `reasons`. Entropy is logged only by the `quant` sampler. **Open:** `rollout.completion_length_stats` (#201) is not wired in |

## 3. Lab 5 rubric traceability (non-Indic items, `capstone lab 5.md` Team 10 section)

Indic Task 2 (#781) and Task 3 are tracked in `results/week5_plan.md` (I2, T3) and left out here.

| Lab 5 item | PRs | Committed files | Still open (who) |
|---|---|---|---|
| Task 1: licence row per new source | #882, #960 | `licences/licence_table.md` | Remaining `needs TSAI decision` rows (TSAI) |
| Task 4: plan from base model to chat model (SFT data, RL step, framework and version, rollout engine, evaluation) | #882, #960, #202 (measured versions) | `docs/post_training_plan_v1.md` | `verl v0.4.1` is a target and has never been run by Team 10 (#202 says so). Indic SFT pointers (Team 2) |
| Task 5: faster rollouts survey | #882, #960 | `rl/fast_rollouts_v1.md` | none |
| Design 0: data requests to Teams 1 and 2 | #882, #183, #189, #985 | `docs/data_request_teams1_2_v1.md`, `rl-data/manifests/rl_code_topup_cf_v1.json` | The CF top-up stays out of training until Team 9's stored-pool check passes (Team 1, Team 9) |
| Design 1: SFT plan and small run | #882, #960, #195 / #1022, #203 | `results/small_sft.md`, `results/small_base_to_chat.md`, `results/e9_format_exposure_2x2_20261130.md` | DR2 SFT run (TSAI job) |
| Design 2: full FT vs DT vs LoRA, Muon, recompute | #882, #960, #889, #199, #200 | `results/lab5_dt_study.md`, `results/lab5_dt_muon_recompute.md`, `results/grpo_full_lora_dt_compare.md`, `results/h7_moe_routing_shift_20261129.md` | Matched-lr GRPO rerun (R5, R6). `optim.py:78` fix (#875, Team 5) |
| Design 3: GRPO setup and small working run | #882, #960, #196 / #1022, #201 | `docs/post_training_plan_v1.md` §3, `results/small_rl.md`, `rl-loop/metrics_feed.py` | Team 8 confirms the `metrics_feed.py` additions (Team 8) |
| Design 4: fast GRPO with a quantized copy | #960, #965, #964, #929, #203 | `rl-loop/quant_rollout.py`, `rl-loop/rollout_check.py`, `results/quant_rollout_tis_mbpp_20261130.md` | Real quantized copy and its speed (Team 12). Mini-benchmark rows (Team 9). `objective_v1` at 8-bit, live (R8) |
| Design 5: forgetting vs learning | #882, #960, #203 | `capstone/forget_bpb_kept.py`, `sft/tests/forgetting.py` | Per-slice gate (S6). Tier B watcher rows on DR2 (Team 9) |
| Design 6: waste | #882, #960 | `capstone/dryrun2_dt_compare.py` (`--no-before`), `rl-loop/rollout_cache.py` | none |
| Muon update: (a) no hard-coded AdamW, (b) momentum in the checkpoint, (c) optimizer share of step time | #882, #960 | `capstone/hybrid_optim.py`, `rl-loop/test_lab5_team8_and_muon_resume.py`, `results/lab5_gpu_muon_recompute.md` | (c) on the DR2 model (TSAI job) |
