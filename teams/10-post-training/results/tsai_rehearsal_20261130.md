# TSAI rehearsal, 30 Nov 2026: SFT comparison and DT-then-RL on small public models (Lab 5, Team 10)

Short runs on public surrogate models, one seed, mechanics only. Nothing here transfers numerically to the capstone model: scale, architecture (tied head, dense Qwen2.5-0.5B; a 10.5M Team 5 stand-in), optimizer (AdamW), tokenizer and data all differ. The order of the stages, the file formats between them and the defects found do transfer.

Executed tree: `origin/main` plus the files of this PR as a local merge commit (`1542d6d1f58b497f6736abb4c6e9abb9f981ab7d`, tree `2078aa4cd5603d2edc707679251fa08f3e03f5ab`; main at `f8e71dd540c6f480a5a4dbfed773f8e992b0793c`). PR base: `saitej/g10-week5-gate` (includes #195 to #198 via #1022, so offline unit tests run directly with 0 skips; on legacy `g10-week5-post-training` alone they skip). Between the executed main (`f8e71dd5`) and `saitej/g10-week5-gate`, Team 5's #892 modified `teams/05-architecture/harness/week2/model.py` (and sibling week2 files): Part C GPU and CPU measurements were taken on `f8e71dd5`, while offline unit tests pass on the rebased `saitej/g10-week5-gate` tree.

The rehearsal collector reads the run artifacts. `results/tsai_rehearsal_20261130_evidence/checks.json` records each registered check and its source.

## The four items TSAI named

| Item | Evidence | Checks |
|---|---|---|
| Loss falls | Part A first and last 20-update means A2 2.395 -> 2.248; A4 2.349 -> 1.986; A5 2.327 -> 1.977; A6 2.284 -> 1.986 | C-A2 pass, C-C8 cpu pass / gpu pass |
| Checkpoints save and restore | SFT resume full WITHIN_RUN_NOISE (resumed at 80), lora WITHIN_RUN_NOISE (resumed at 80). RL resume WITHIN_RUN_NOISE | C-A5 pass, C-A6 pass, C-B7 pass, C-C4 cpu fail / gpu fail |
| Router freeze holds | Team 5 MoE stand-in with a live router_bias (bias_gamma 0.001): router weights and router_bias byte-identical after full FT, LoRA, DT and RL; three wrong-reader cases fail as they should (frozen decision D5 not proved because C-C4 cpu fail and C-C4 gpu fail) | C-C1..C-C5 cpu: pass, pass, pass, fail, pass; gpu: pass, pass, pass, fail, pass |
| Score files are written | train_report.json, eval JSON, metrics.jsonl, evals.jsonl, summary.json, screen.json, SHA256SUMS | C-X1 pass, C-X2 pass |

## Part A: SFT comparison on Qwen/Qwen2.5-0.5B (base)

Dolly rows: train 14363, dev 200, test 200 (generation subset 192); 120 updates with >= 2,000 supervised targets per update (minimum budget; actual min 2,000, max 2,530, total 253,747), seed 1, bf16 autocast with FP32 weights and AdamW state. Test bpb interval: paired bootstrap over the test rows (2,000 resamples, seed 1130), arm minus base (and arm minus selected full FT below). Closed turns and valid replies are greedy generation on the test rows with a prompt of at most 384 tokens. Closure probe: mean log p(<|im_end|>) at supervised turn ends / at mid-reply targets (teacher forced). One seed: no arm is called better.

| Arm | Status | Method | lr | Marker rows | Loss first20 -> last20 | Test bpb | vs base (95% CI) | Closed | Valid | log p end / mid | Forget change | Deleted | Peak MiB | s | s/update |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | measured | none | n/a | no | n/a -> n/a | 0.7889 | n/a | 0.000 | 0.000 | -22.31 / -25.26 | 0.0000 | n/a | n/a | n/a | n/a |
| A1 | not run | full | n/a | no | n/a -> n/a | n/a | n/a | n/a | n/a | n/a / n/a | n/a | n/a | n/a | n/a | n/a |
| A2 | measured | full | 0.000100 | no | 2.395 -> 2.248 | 0.7680 | -0.0209 [-0.0573, 0.0102] | 0.698 | 0.698 | -1.69 / -19.25 | 0.4279 | n/a | 17969 | 117.8 | 0.982 |
| A3 | not run | lora | n/a | yes | n/a -> n/a | n/a | n/a | n/a | n/a | n/a / n/a | n/a | n/a | n/a | n/a | n/a |
| A4 | measured | lora | 0.001000 | yes | 2.349 -> 1.986 | 0.6783 | -0.1106 [-0.1383, -0.0879] | 0.823 | 0.823 | -1.49 / -20.70 | 0.0577 | n/a | 11829 | 119.6 | 0.997 |
| A5 | measured | dt | 0.000500 | yes | 2.327 -> 1.977 | 0.6764 | -0.1125 [-0.1377, -0.0921] | 0.875 | 0.875 | -2.01 / -21.31 | 0.0043 | 340365 | 12132 | 100.3 | 0.836 |
| A6 | measured | dt | 0.002000 | yes | 2.284 -> 1.986 | 0.6790 | -0.1099 [-0.1368, -0.0884] | 0.839 | 0.839 | -1.71 / -21.12 | 0.0304 | 2026160 | 12132 | 100.0 | 0.833 |
| A7 | measured | markers | 0.000100 | yes | 2.417 -> 2.019 | 0.6886 | -0.1002 [-0.1235, -0.0819] | 0.849 | 0.849 | -2.76 / -20.91 | -0.0001 | n/a | 9976 | 85.8 | 0.715 |
| A8 | not run | dt | n/a | no | n/a -> n/a | n/a | n/a | n/a | n/a | n/a / n/a | n/a | n/a | n/a | n/a | n/a |
| A9 | not run | lora | n/a | no | n/a -> n/a | n/a | n/a | n/a | n/a | n/a / n/a | n/a | n/a | n/a | n/a | n/a |

Paired test bpb intervals vs full FT (`A2`, arm minus full FT; 2,000 resamples, seed 1130):

| Arm | Method | vs full FT (95% CI) |
|---|---|---|
| A0 | none | +0.0209 [-0.0102, 0.0573] |
| A4 | lora | -0.0897 [-0.1084, -0.0747] |
| A5 | dt | -0.0916 [-0.1113, -0.0744] |
| A6 | dt | -0.0890 [-0.1074, -0.0733] |
| A7 | markers | -0.0794 [-0.1005, -0.0605] |

Rate selection (dev rows only, lower nats per target token; the test table above did not enter it):

| Method | dev nats/token per arm | Selected |
|---|---|---|
| full | A2 2.3758 | A2 (lr 0.0001) |
| lora | A4 2.1348 | A4 (lr 0.001) |
| dt | A5 2.1318, A6 2.1378 | A5 (lr 0.0005) |

## Part B: DT-then-RL

The DT arm's exported canary contains model.safetensors, dt_keep_masks.bin, dt_keep_masks.bin.json and SHA256SUMS. The driver installs Team 10's chat template, checks the checkpoint digest before calling the trainer and passes the mask with `enforce: false`. The short run measures update and resume mechanics.

Screen (B1): 192 train prompts x 8: mixed 87, all pass 0, all fail 105, pass rate 0.1029, truncated 0.0833.

| Step | reward | group kinds | stepped | stored / grad-nonzero share | deleted_nonzero | tokens | step s |
|---|---|---|---|---|---|---|---|
| 1 | 0.211 | mixed 13, all-0 3, all-1 0 | yes | 1.000 / 1.000 | 0 | 9817 | 30.4 |
| 2 | 0.234 | mixed 11, all-0 5, all-1 0 | yes | 0.999 / 1.000 | 0 | 17032 | 30.8 |
| 3 | 0.133 | mixed 7, all-0 9, all-1 0 | yes | 0.998 / 1.000 | 0 | 25090 | 28.1 |
| 4 | 0.266 | mixed 12, all-0 4, all-1 0 | yes | 0.997 / 1.000 | 0 | 20868 | 31.3 |
| 5 | 0.289 | mixed 11, all-0 5, all-1 0 | yes | 0.997 / 1.000 | 0 | 19515 | 30.9 |
| 6 | 0.359 | mixed 11, all-0 4, all-1 1 | yes | 0.997 / 1.000 | 0 | 16399 | 29.6 |
| 7 | 0.539 | mixed 13, all-0 1, all-1 2 | yes | 0.996 / 1.000 | 0 | 15083 | 30.8 |
| 8 | 0.555 | mixed 9, all-0 3, all-1 4 | yes | 0.996 / 1.000 | 0 | 15281 | 30.0 |
| 9 | 0.516 | mixed 10, all-0 2, all-1 4 | yes | 0.996 / 1.000 | 0 | 16639 | 29.1 |
| 10 | 0.531 | mixed 15, all-0 0, all-1 1 | yes | 0.996 / 1.000 | 0 | 24818 | 30.8 |
| 11 | 0.492 | mixed 16, all-0 0, all-1 0 | yes | 0.995 / 1.000 | 0 | 30065 | 30.9 |
| 12 | 0.484 | mixed 12, all-0 3, all-1 1 | yes | 0.995 / 1.000 | 0 | 31887 | 30.6 |

B4 used the same DT checkpoint for 2 updates with the keep mask removed. 340365 deleted entries became nonzero (C-B6 pass).

Kill and resume (B1 against the unbroken twin B2): {"max_diff_before_kill": 0.25008534640073776, "max_diff_after_kill": 0.19198225811123848, "state_equal": false, "kill_step": 6, "verdict": "WITHIN_RUN_NOISE"}.

| Run | status | held-out start -> end | step s (after step 1) | rollout tok/s | peak GiB |
|---|---|---|---|---|---|
| B1 | COMPLETE | 0.100 -> 0.234 | 30.25 | 860.4 | 15.24 |
| B2 | COMPLETE | 0.100 -> 0.344 | 27.92 | 629.2 | 15.24 |
| B4 | COMPLETE | 0.031 -> 0.125 | 29.73 | 469.8 | 14.75 |

B1 held-out reward change, first to last evaluation: 0.1348 (95% CI 0.0820 to 0.1895, 128 problems, one seed). 12 updates support no learning claim.

B2 held-out reward change, first to last evaluation: 0.2441 (95% CI 0.1816 to 0.3086, 128 problems, one seed). 12 updates support no learning claim.

B4 held-out reward change, first to last evaluation: 0.0938 (95% CI -0.0312 to 0.2188, 8 problems, one seed). 2 updates support no learning claim.

Held-out truncated share (mean tokens) across evaluations [0, 6, 12]: B1 `0.084 -> 0.121 -> 0.986` (mean tokens `100.3 -> 139.7 -> 254.2`); unbroken twin B2 `0.084 -> 0.023 -> 0.018` (mean tokens `100.3 -> 112.3 -> 110.8`).

Rebuilt `B1` final model (`C-B10`, vs DT arm `A5`): test bpb `0.7400` (DT `0.6764`), closed `0.062` (DT `0.875`), valid `0.062`, log p(`<|im_end|>`) end/mid `-12.12` / `-23.33`, forgetting change vs base `0.0088` (DT `0.0043`).
On greedy Dolly evaluation, `75.5%` of `B1_final` replies hit the token budget (matching `B1`'s `98.6%` held-out RL truncation), whereas unbroken twin `B2` (same config and seed) ended at `1.8%` truncated: the loss of turn closure is observed in one of two runs, not proven of the method.

## Part C: router freeze on Team 5's MoE with a live router_bias

Team 5's `LanguageModel`, trained here for 40 steps by Team 5's own `train_week2.py` from an overlay arm that inherits main's `dryrun2.yaml` (head_mode kas_v2, moe.bias_gamma 0.001) with only sizes changed. Every RL output of this stand-in carries `FIXTURE_SMOKE_NOT_A_RESULT`, written by the trainer itself.

- CPU (Mac, FP32, one thread): router_bias nonzero entries per layer {'blocks.0.moe.router_bias': 16, 'blocks.1.moe.router_bias': 16}, max |bias| 0.04000; arms with byte-identical routers: full, lora, dt, after_rl; wrong readers: gamma 0 reader flips 0.5506 of probe positions (layer-token mean: 1,262 / 2,292 = 55.06% layer-token decisions over 2 layers x 1,146 token positions) to another expert set, a state dict without router_bias loads without error and fails our check (yes), a 1e-3 router move changes the hash (yes); toy held-out reward by step [(0, 0.421875), (10, 1.0), (20, 1.0), (30, 1.0), (40, 1.0)]; label FIXTURE_SMOKE_NOT_A_RESULT.
  - routing shift after full SFT (router frozen; reported, not a pass rule): probe_rows 8, router_frozen True, layers 2, tokens 1146, experts 16, any_layer_set_flip 0.9991
  - routing shift after lora SFT (router frozen; reported, not a pass rule): probe_rows 8, router_frozen True, layers 2, tokens 1146, experts 16, any_layer_set_flip 0.8551
  - routing shift after dt SFT (router frozen; reported, not a pass rule): probe_rows 8, router_frozen True, layers 2, tokens 1146, experts 16, any_layer_set_flip 0.3883
- GPU (Colab): router_bias nonzero entries per layer {'blocks.0.moe.router_bias': 16, 'blocks.1.moe.router_bias': 16}, max |bias| 0.04000; arms with byte-identical routers: full, lora, dt, after_rl; wrong readers: gamma 0 reader flips 0.2814 of probe positions (layer-token mean: 645 / 2,292 = 28.14% layer-token decisions over 2 layers x 1,146 token positions) to another expert set, a state dict without router_bias loads without error and fails our check (yes), a 1e-3 router move changes the hash (yes); toy held-out reward by step [(0, 0.3359375), (10, 1.0), (20, 1.0), (30, 1.0), (40, 1.0)]; label FIXTURE_SMOKE_NOT_A_RESULT.
  - routing shift after full SFT (router frozen; reported, not a pass rule): probe_rows 8, router_frozen True, layers 2, tokens 1146, experts 16, any_layer_set_flip 1.0000
  - routing shift after lora SFT (router frozen; reported, not a pass rule): probe_rows 8, router_frozen True, layers 2, tokens 1146, experts 16, any_layer_set_flip 0.9930
  - routing shift after dt SFT (router frozen; reported, not a pass rule): probe_rows 8, router_frozen True, layers 2, tokens 1146, experts 16, any_layer_set_flip 0.1771

Frozen decision `D5` (router freeze including `router_bias`; triggered if any of `C-C1`..`C-C6` fails): not proved (`C-C4 cpu fail` at `3/40` optimizer updates, `C-C4 gpu fail` at `5/40` optimizer updates; router weights and `router_bias` remained byte-identical across full FT, LoRA, DT, and RL).

## Every check of the registration

| Check | Status | Source |
|---|---|---|
| C-A1 | pass | sft/<arm>/train_report.json |
| C-A2 | pass | sft/<arm>/train_report.json |
| C-A3 | pass | sft/<arm>/train_report.json |
| C-A4 | pass | sft/<arm>/train_report.json |
| C-A5 | pass | sft/<arm>/restore_check.json, eval/<arm>/eval_test.json |
| C-A6 | pass | sft/K_<method>/train_report.json, sft/K_<method>/arm_run.json |
| C-A7 | pass | sft/<arm>/train_report.json |
| C-A8 | pass | eval/<arm>/*.json, prep/manifest.json |
| C-A9 | pass | selection.json, eval/<arm>/eval_dev.json |
| C-B1 | pass | keep_canary/verify.json, keep_canary/dt.export.json |
| C-B10 | pass | eval/B1_final/*.json |
| C-B2 | pass | rl/B1/summary.json |
| C-B3 | pass | rl_in/dt.rl_input.json, rl/B1/logprob_gate.json |
| C-B4 | pass | rl/B1/metrics.jsonl |
| C-B5 | pass | rl/B1/metrics.jsonl, rl/B2/metrics.jsonl, rl/B1/regrown_*.json |
| C-B6 | pass | rl/B4/regrown_trainable.json |
| C-B7 | pass | rl/B1/rl_run.json, rl/B1/prekill/killed_row.json, rl/B1/metrics.jsonl, rl/B2/metrics.jsonl |
| C-B8 | pass | raw_d1/rl/C_B8/swap_test.json |
| C-B9 | pass | tests.json |
| C-C1/cpu | pass | partc/proof.json |
| C-C1/gpu | pass | partc/proof.json |
| C-C2/cpu | pass | partc/sft/<arm>/sft_report.json |
| C-C2/gpu | pass | partc/sft/<arm>/sft_report.json |
| C-C3/cpu | pass | partc/proof.json |
| C-C3/gpu | pass | partc/proof.json |
| C-C4/cpu | fail | partc/rl/smoke_summary.json |
| C-C4/gpu | fail | partc/rl/smoke_summary.json |
| C-C5/cpu | pass | partc/proof.json |
| C-C5/gpu | pass | partc/proof.json |
| C-C6/cpu | pass | follows from C-C3 |
| C-C6/gpu | pass | follows from C-C3 |
| C-C7/cpu | pass | partc/sft/<arm>/sft_report.json |
| C-C7/gpu | pass | partc/sft/<arm>/sft_report.json |
| C-C8/cpu | pass | partc/sft/<arm>/sft_report.json |
| C-C8/gpu | pass | partc/sft/<arm>/sft_report.json |
| C-X1 | pass | evidence/SHA256SUMS |
| C-X2 | pass | leak scan |
| C-X3 | pass | collect.py |
| C-X4 | pass | SPEND.jsonl, logs/final_*.txt |

## Registered predictions

| Prediction | Observation | Basis |
|---|---|---|
| P1 | miss | Selected full FT loss, test bpb and turn closure |
| P2 | partial (measured hit; A9 no-rows comparison trimmed) | LoRA closure threshold. Fewer closed turns without marker rows: unmeasured |
| P3 | partial (measurable half miss: DT 0.6764 < full FT 0.7680; A8 trimmed) | DT test bpb and closure relative to base, full FT and the marker-only arm |
| P4 | miss | Marker-only valid reply threshold. Fraction of full FT bpb gain: 4.8057 |
| P5 | miss | Order of forgetting changes across selected arms and the 0.05 bpb limit |
| P6 | hit | GSM screen pass rate, mixed groups and capped generations |
| P7 | miss | Paired GSM held-out change within two standard errors |
| P8 | partial (masked-run zero rows hit; B4 regrew 340,365 after 2 steps, 1-step count not separately measured) | Masked-run zero rows. B4 regrown after 2 steps: 340365. B4 after one step was not separately counted |
| P9 | partial (redone step + loss noise hit; pre/post twin weight-distance comparison unavailable) | Redone RL step and final state against the unbroken twin |
| P10 | CPU hit, GPU hit | Frozen router tensors, changed routes and held-out toy reward |

## Defects B1 to B8 (not fixed here)

| # | Location (origin/main) | What was measured here | Status |
|---|---|---|---|
| B1 | `sft/bench/train.py:793-794`; `rl-loop/keep_zero.py:36-37`; `capstone/sft_g5.py:650-651` | Bench writes `dt_mask.bin` + `dt_mask.json`; `keep_zero` requires `<path>.json`. Wrapped by `canary.py export/verify` (C-B1 pass). | not fixed here (wrapped) |
| B2 | `sft/bench/train.py:685-686`; `dt/mask.py:86,94-95` | Confirmed on CPU (`rc=1`: `--save-every is not implemented for dt (mask schedules keep their own step counters)`). | not fixed here |
| B3 | `capstone/sft_g5.py:581-620,678,690-713` | Gap confirmed by code read: no mid-run save or resume for any method in `sft_g5.py`. | not fixed here |
| B4 | `rl-loop/train.py:958-968` | Confirmed on tied-head SmolLM2-135M CPU (file 272 keys vs state_dict 273, strict load fails on `lm_head.weight`). Wrapped via `run_rl.py` weight-hash check. | not fixed here (wrapped) |
| B5 | `rl-loop/train.py:351,368-371` | Confirmed in C-B8 CPU swap test: driver refused both swaps; trainer alone continued on a mask-consistent embedding swap (`trainer_alone_continued=True`). | not fixed here |
| B6 | `sft/bench/train.py:806-814`; `rl-loop/tasks.py:84` | Bench saves base chat template; RL uses `apply_chat_template`. Wrapped by `run_rl.py rl-input` installing G10 template (L5 300/300 parity). | not fixed here (wrapped) |
| B7 | `sft/bench/evaluate.py:227-229`; `capstone/kaggle_e2e/stage.py:368` | Checked on `Qwen/Qwen2.5-0.5B` base in G0-4 (`neutralise_for_eval=False`; base has no `repetition_penalty`, unlike Instruct snapshots). | not fixed here |
| B8 | `capstone/run_standin_smoke.py:59-102` | Hard-coded numbers and empty-string SHA256SUMS confirmed on executed main `f8e71dd5`; never imported or called here. | fixed on `g10-week5-gate` by merged PR #210 (requires `--allow-mock` and synthetic banners); never imported or called here |

## Stops and amendments

- User-approved launch gate amendment: D2 CPU `C-C4` (`3/40` optimizer updates) remains a failure in every report; GPU rehearsal ran the frozen recipe (`C-C4` gpu `5/40` also remains a failure).
- Earlier operational stops before the completing L4 session: `STOP_G0_6` (S0 pytest tokenizer env fixed); T4 S1 OOM (`--grad-checkpointing` / `micro_rows=4` enabled for `< 18 GiB` GPUs; inactive on the completing L4); `STOP_CAPACITY` (Colab HTTP 503 cleared on cooled-down retry).
- `G0-6` on the completing L4: 9/9 test suites exited 0 (13 skipped tests inside those suites: 1 in `rl-loop/test_stop_token.py`, 9 in `sft/bench/tests`, 3 in `capstone/test_sft_router_freeze.py`).
- Post-S1 budget projection exceeded the 10.5-unit working limit; prereg section 9 trim order applied automatically: `A9, B3, A1, A3, A8` (never-trimmed core arms retained).
- Pre-registered A1 condition observed (`A2` closed `0.698 < 0.80`); Part A was not rerun at 240 updates because the post-S1 trim was already active under the 10.5-unit working limit, while A4/A5/A6/A7 closed 0.823 to 0.875 at 120 updates. A2 and A3 were not needed.
- No runtime RL amendment (A2/A3 not triggered).

Colab units used: 7.44 cumulative (cap 12.0). Provider balance delta is 7.44 units (199.40 -> 191.96), while per-session ledger rows sum to 7.33 units (0.11 units billed between sessions 3 and 4 (198.33 -> 198.22)).

## What this does not show

No claim is made about which post-training method is better for the capstone, and no metric transfers numerically. Differences from the capstone include model scale (0.5B dense and 10.5M MoE stand-in), architecture (tied head, no KE2 on Qwen; 40-step stand-in MoE), optimizer (AdamW vs hybrid Muon), tokenizer, surrogate datasets (Dolly and GSM8K), one training seed, short horizons (120 SFT updates, 12 RL updates), and the trimmed arms (`A9, B3, A1, A3, A8`). A second seed, 1.5B, untied head, hybrid Muon, and OLMoE were not run.

## Exact commands

```bash
# Offline unit tests on rebased g10-week5-gate (VM G0-6 result: 13 passed in 10.37s; 0 skipped)
pytest -q -p no:cacheprovider teams/10-post-training/capstone/rehearsal_20261130/test_rehearsal.py
# Collect and verify results deterministically from raw score files (full private-text scan -> exact SHA256SUMS)
python teams/10-post-training/capstone/rehearsal_20261130/collect.py \
  --raw <study>/raw --partc-cpu <study>/private/partc_cpu --d1 <study>/private/d1 \
  --colab-logs <study>/logs --spend <study>/SPEND.jsonl --tree <study>/TREE.json \
  --private-texts <study>/private/d1/prep/dolly_kept.jsonl <study>/private/d1/prep/gsm_tasks.jsonl \
    <study>/private/partc_cpu/sft/full/generations.jsonl <study>/private/partc_cpu/sft/dt/generations.jsonl \
    <study>/private/partc_cpu/sft/lora/generations.jsonl \
  --stage-files teams/10-post-training/capstone/rehearsal_20261130/README.md \
    teams/10-post-training/capstone/rehearsal_20261130/*.py \
  --evidence teams/10-post-training/results/tsai_rehearsal_20261130_evidence \
  --results teams/10-post-training/results/tsai_rehearsal_20261130.md
# Note: omitting --private-texts/--stage-files rebuilds the public evidence without private shingles (C-X2 reports fail).
```

## Data

SFT rows: databricks/databricks-dolly-15k @ bdd27f4d (CC BY-SA 3.0, written by Databricks employees; attribution: Databricks, Inc.). RL problems: allenai/RLVR-GSM @ b1488451 (MIT; GSM8K problems). Surrogate mechanics only: the licence table marks this set excluded from capstone RL training (TSAI 21 Nov: benchmark data never trains the model). Forgetting text: Team 5 held-out v1 (never trained on). No row, problem, prompt or generation is in this file or the evidence folder.

