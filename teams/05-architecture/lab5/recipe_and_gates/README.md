# Training recipe (lead addition 10) and two go/no-go gates (lead addition 12)

**Owner:** Deepjyoti Saha (Team 5). **PR:** #893. **Builds on:** the week-4 recipe (#713), dry run 2 (#869), packed rows (#890).
**Status (29 Nov):** the recipe plan is posted on #893 for TSAI's review. The switches for the two tests are in this PR, with tests; the job request for the team GPU is `jobs/2026-11-29-recipe-tests.md`, checked on CPU (`jobs/evidence/2026-11-29-recipe-tests/test-log.md`). Results and the two gate values (for #951's sheet) follow the runs.
**Depends on #890.** The test arms train on packed rows, so this branch carries #890's code (merged in on 29 Nov). Merge #890 first; until then #890's commits show in this PR.

**In one paragraph.** The main run needs one training recipe in which every number has a source. This note takes dry run 2's recipe setting by setting, reads dry run 2's own record for evidence, and proposes to keep most settings, and to test two: an output z-loss (PaLM's 1e-4), and the batch size once rows are packed (3 packed rows, about dry run 2's real tokens per step, against 8). Both run on dry run 2's model with 6 routed experts (82.0M parameters), 1,221 steps, 2 seeds: 6 runs on the team GPU. Each run also saves weight-only snapshots, so checkpoint averaging can be scored without extra training. QK-norm and checkpoint averaging are proposals waiting for TSAI's feedback. The tests rank options at this size; they do not show how the recipe behaves at the main-run size. **The main-run batch size is open:** Test 2 sets the batch for the tests and shows whether more tokens per step work at today's learning rates; the main-run value is set after it, by T4 and TSAI, with a critical-batch sweep as a possible follow-up request (section 12).

Contents: 1. What it delivers · 2. Starting point · 3. The recipe, setting by setting · 4. The two tests · 5. What changed on 29 Nov to make the tests runnable · 6. Checks before the request · 7. Proposals for TSAI's feedback · 8. Gates · 9. TSAI's review and what changed · 10. What it cannot tell · 11. Plan · 12. Follow-ups after the six runs

## 1. What it delivers

1. **Recipe.** The learning-rate schedule, the batch size, how the learning rate is reset after each growth stage, guards against loss spikes (z-loss, QK-norm, gradient clipping) and checkpoint averaging, each with its current value, dry run 2's evidence and its source.
2. **Two tests on the team GPU:** z-loss, and the batch size with packed rows (section 4).
3. **The two gate values for the main run:** the router-evenness line and the tokens-per-second floor, for Stephen's gate sheet and checker (#951, merged: `lab5/go_no_go/gates_v1.yaml`, `check_gates.py`), which already run every gate on a run's `metrics.jsonl` (section 8).

Who does what (#893, 28 Nov): the learning-rate reset after growth is Udit Singhania's (#897); the gate sheet and checker are Stephen Raj Arokiasamy's (#951); the recipe, the two tests and the two threshold values are this note's.

## 2. Starting point

- #713 set the WSD schedule (5% warm-up, flat, 10% linear decay to zero) and added head SGD and TST as switches, off by default.
- TSAI's Lab 5 optimizer rule: Muon on every 2D matrix, including the embedding projection, the head matrices and the router; AdamW only on 1D parameters; no weight decay on Muon. The recipe follows it: the trainer records the grouping `all_2d_muon_0d_1d_adamw` (81.85M parameters on Muon, 0.14M on AdamW in the test model).
- Dry run 2 (#869, `results/dryrun2-1234`): 222 of 1,221 steps were clipped (18.2%): all 61 warm-up steps, 93 of steps 62 to 200, and 68 after. The largest gradient norm before clipping was 26.9, at step 1; after step 200 the median is below 1 and the largest 1.7 (`run_report.py`). 8.4M real tokens in 1,221 steps, about 6,880 per step, in rows that were 41.8% real tokens.

## 3. The recipe, setting by setting

Current state: dry run 2's recipe (`configs/arms/dryrun2.yaml`, which inherits `exp2_muon.yaml` and `t2.yaml`). Evidence: dry run 2's `metrics.jsonl`, read on 29 Nov.

| Setting | Current state | Dry run 2's evidence | Proposal | Source |
|---|---|---|---|---|
| Peak learning rates | Muon 0.006, AdamW 0.001 | Trained to the end without diverging; not tuned at the lab's batch size | **Keep.** The batch choice keeps the real tokens per step these rates were given for | TSAI, 22 Nov: "a starting point, not a tuned answer"; `dryrun2.yaml` (#713) |
| Schedule (WSD) | 5% warm-up (steps 1 to 61), flat, 10% linear decay to 0 (steps 1,100 to 1,221) | The decay took training loss from 5.49 to 5.40, about the flat phase's own pace; the last ~50 steps added nothing (5.403, then 5.404). Held-out bits per byte is too noisy to tell schedules apart (2.16 at step 0, up to 2.44, 2.06 at the end) | **Keep.** The decay length and a floor are questions for TSAI | #713: `warmup_frac: 0.05`, `decay_frac: 0.1`, `final_lr_frac: 0.0`; 5% from TSAI's "roughly 4-5%" (Team 5 decision B8) |
| Optimizer internals | AdamW 0.9 / 0.999, eps 1e-8; Muon momentum 0.95, Nesterov, 5 Newton–Schulz steps | The gradient norm settles by itself (median 22.5 at steps 1 to 5, below 1 after step 200) | **Keep** | AdamW: harness `runtime.yaml`, the Adam and AdamW defaults. Muon: Team 6 `models/optim.py` (0968eb8), as in Muon's write-up (Jordan, 2024) |
| Weight decay | None on Muon; AdamW 0.0 | Cannot show anything: each token is seen once in 8.4M tokens | **Keep;** asked TSAI whether it holds at the main-run length | TSAI, 21 Nov (no weight decay on Muon); `t2.yaml`; why we ask again: Liu et al. (2025) |
| Head SGD-momentum | Off | Not used | **Keep off** | TSAI, 21 and 22 Nov: optional, unconfirmed at scale |
| Gradient clip | Norm 1.0 | Section 2: all warm-up steps clipped; after step 200 no late spikes | **Keep 1.0.** 0.5 would clip most normal late steps; a looser cap exposes the start. Clipped steps are a measure in test 1 | `t2.yaml`: `run.grad_clip: 1.0` |
| Batch size, tests | 8 padded rows of 2,048 (about 6,880 real tokens per step) | With packed rows (99.5% fill) the same 8 rows would carry about 16,300 real tokens, 2.4 times as many | **3 packed rows** (about 6,110 real tokens per step). **Test 2** compares it with 8 packed rows | `t2.yaml`: `batch_size: 8`; #890: 99.5% packed fill on the 41 shards; #869: 41.8% fill |
| Batch size, main run | Not set | None at the main-run size: the tests run at 82M parameters and about 6,110 real tokens per step | **Open.** Set after Test 2 by T4 and TSAI, at the final model size: Test 2 shows whether more tokens per step work at today's learning rates; a critical-batch sweep (section 12) would measure the best value; a batch warm-up in the main run is the alternative. The sequence-length plan (#891) keeps tokens per step the same across its length switch (half the rows at twice the length), whatever value is chosen | Reference: the TST paper (arXiv 2605.06546) trained at 2M tokens per step for 270M to 3B models and 8M for a 10B MoE |
| z-loss | None | No direct evidence (z was not logged); early clipping is mostly the random start | **Test 1:** weight 1e-4, with mean z logged on every arm | PaLM (Chowdhery et al., 2022) |
| Checkpoint averaging | None: only the final weights are kept | Held-out bits per byte moves by up to 0.3 between nearby evaluations, the kind of wobble averaging smooths | **Proposal** (section 7), scored on the tests' snapshots | LAWA (Kaddour, 2022); Sanyal et al. (2023); Hägele et al. (2024) |
| QK-norm | None | No attention problem seen (attention scores were not logged) | **Proposal** (section 7), lower priority | Wortsman et al. (2023); OLMo 2 |
| Reset after growth | Not defined | — | **Udit's rule** | #897 |

## 4. The two tests (team GPU)

Job request: `jobs/2026-11-29-recipe-tests.md`.

| | |
|---|---|
| **Questions** | (1) Does a z-loss of 1e-4 reduce clipping and early gradient spikes without costing held-out bits per byte? (2) With packed rows, should a step keep dry run 2's 8 rows (2.4 times its real tokens, the same learning rates) or take 3 (about its real tokens)? |
| **Model** | Dry run 2's T2 shape with 6 routed experts instead of 16: 82.0M total (81,986,081 counted by the trainer), 44.2M per token. Inside TSAI's 49M to 100M, with the same work per token as dry run 2, so its learning rates apply (Team 5 decision D7) |
| **Rows** | Packed (#890), SDPA with the document mask. The control takes 3 rows of 2,048 per step (D11) |
| **Length** | Dry run 2's 1,221 steps (D8) |
| **Seeds** | 1234 and 1235 |
| **Machine** | The team GPU, bf16, as dry run 2; the 90-minute cap per run |
| **Measures** | Held-out bits per byte; clipped steps before and after step 200; the largest gradient norm; mean z and the z-loss term (every arm logs them); real tokens per second; expert load; weight-only snapshots for averaging |
| **Read** | A change is adopted if it helps on its measure without making held-out bits per byte worse by more than the gap between the two seeds |

The arms (`configs/arms/recipe/`):

| Arm file | Changes from its parent | Rows per step | Real tokens per step (about) | Attention | Used for |
|---|---|---:|---:|---|---|
| `control.yaml` | From `dryrun2.yaml`: 6 routed experts; packed rows, pool 16; 3 rows; SDPA; the mean-z log on (`z_loss_weight: 0.0`, no penalty) | 3 | 6,110 | SDPA with the mask | The control for both tests |
| `z_loss.yaml` | `z_loss_weight: 1.0e-4` | 3 | 6,110 | SDPA | Test 1 |
| `batch_8rows.yaml` | `batch_size: 8` | 8 | 16,300 | SDPA | Test 2 |
| `qk_norm.yaml` | `qk_norm: true`; eager | 3 | 6,110 | Eager | QK-norm screen (proposal) |
| `control_scores.yaml` | `qk_norm: false`; eager | 3 | 6,110 | Eager | The QK-norm screen's control |

Real tokens per row: 2,048 positions × 99.5% packed fill (#890, 41 shards) ≈ 2,038. SDPA gives the same logits and gradients as eager with the document mask and runs 1.29 times faster on a T4 (#890). The QK-norm screen arms run eager because the largest attention score is logged on the eager path only.

The six runs: control, z-loss and 8 rows, each at seeds 1234 and 1235, controls first. Each run saves weight-only snapshots every 20 steps from step 1,001 to 1,221 (`--weight-snapshots 1001:1221:20`; the decay starts at step 1,100), so averaging can be scored afterwards with no extra training.

## 5. What changed on 29 Nov to make the tests runnable

- **#890's packed-row code merged into this branch**, so one branch has both the T4 switches and packing. Two small conflicts, both resolved by keeping both sides:
  - `week2/config.py`: the allowed `run` keys. This PR added `z_loss_weight`; #890 added `pack` and `pack_pool`.
  - `week2/model.py`: the attention input. This PR applies QK-norm to the query and key; #890 passes per-document positions to the rotary step. Now: project, QK-norm if on, then the rotary step with the per-document positions.
- **A z-loss bug fixed.** The trainer computes the next-token loss on one of two paths. The plain path passed packed rows' document ids and positions to the model; the z-loss path (`scored_ntp_and_z`, written before packing) did not. On packed rows, a document would then have attended to the documents before it in the row, and its positions would not have restarted: the z-loss arm would have trained on a different task from the control. Now both paths pass the same segments; test `test_packed_rows_pass_their_segments`.
- **The control moved to packed rows** (3 rows, SDPA) and `batch_8rows.yaml` was added (D11).

## 6. Checks before the request

Full record: `jobs/evidence/2026-11-29-recipe-tests/test-log.md`. Laptop CPU: every GPU arm through the job's own script, with the real 82.0M model, the frozen p1536 tokenizer and the raw P32 byte table, cut to fit a CPU (a 64-token context, fp32, seed 1234).

| Arm | Positions per step | Loss, steps 1 to 4 | Mean z, step 1 | z-loss term, step 1 | Gradient norm, step 1 | Held-out bpb, step 0 / 4 |
|---|---:|---|---:|---:|---:|---|
| control | 192 (3 rows) | 10.484, 10.188, 9.455, 9.077 | 15.018 | 0 | 22.664 | 3.2117 / 2.7379 |
| z-loss | 192 | 10.484, 10.188, 9.455, 9.078 | 15.018 | 0.02255 | 22.701 | 3.2117 / 2.7377 |
| 8 rows | 512 (8 rows) | 10.534, 9.592, 9.024, 9.094 | 15.080 | 0 | 20.284 | 3.2117 / 2.6821 |

- All three arms run on packed rows, with the row counts as set.
- The z-loss term is the PaLM penalty: 1e-4 × 15.018² = 0.02255, matching the logged term to four digits. It acts through the gradient (step-1 norm 22.701 against 22.664).
- **Averaging, end to end:** snapshots of steps 4 to 8, their average (`average_weights.py`), and each scored through the trainer's step-0 evaluation (`--init-weights`). The step-8 snapshot scores 2.6218, exactly what the trained model scored at step 8. The average scores 2.6466, worse here, as expected while the loss still falls fast. The real runs take their snapshots late, where averaging is meant to help. This checks the path, not the method.
- Unit tests: `tests/test_recipe_switches.py`, 15 passed (z-loss, the config values, averaging, QK-norm). Team 5 suite: 346 passed, 12 skipped, 1 failed. The failure, `test_week2_kas_terms.py::test_confirmed_parameter_names_are_grouped_with_the_output_head`, fails the same way on main alone (d3fb672b), after main's change to Muon grouping; this PR does not touch it.

## 7. Proposals for TSAI's feedback

Two other candidates. TSAI's brief asks for two recipe tests on the team GPU, so these two are planned on Colab instead, open to TSAI's feedback (asked on #893, 29 Nov). They are not in the job request; the switches and arm files are in this PR, so either can run once TSAI answers.

- **QK-norm** (Wortsman et al. 2023, OLMo 2): an RMS norm on each head's query and key before RoPE (`model.qk_norm`), with the largest attention score per layer logged. It changes the model, and dry run 2 shows no attention problem, so it is lower priority. Proposed: a Colab screen of `qk_norm.yaml` against `control_scores.yaml`.
- **Checkpoint averaging** (LAWA, Kaddour 2022; Sanyal et al. 2023; Hägele et al. 2024): weight-only snapshots (`--weight-snapshots`), `average_weights.py`, and the average scored through the trainer's step-0 evaluation (`--init-weights`). Three variants: the final checkpoint, the average over the decay, and the average over the late flat phase (which tests whether WSD's flat phase gives a usable model without a decay). Scored on the six runs' snapshots.
- **Questions for TSAI:** is a Colab smoke screen enough for these two? Which averaging variant matters most for the main-run plan? Is 10% decay to 0 what you expect for the main run? Does "no weight decay" hold at the main-run length?

## 8. Gates

The gates are checked by Stephen's checker from #951 (merged): `lab5/go_no_go/check_gates.py` reads `lab5/go_no_go/gates_v1.yaml` and reports pass, fail or pending for each gate from a run's `metrics.jsonl`. This PR adds no checker of its own; it supplies two of the sheet's values.

| Gate in `gates_v1.yaml` | Value now in the sheet | What T4 supplies |
|---|---|---|
| `router_evenness` | Busiest expert under 5 times the even share in every layer at every recorded step; no idle expert after step 200 | The final values come from the router-balance tests (#892, T3); this note records them when they are in |
| `throughput` | Real tokens per second at least the rate that finishes the token budget in the time budget; `idle_allowance: 0.10`; the budgets stay empty until posted | The measured rates, posted on #951: 2,299 real tokens per second in dry run 2, about 24% of the run outside training steps (so 0.10 looks optimistic), 2.24 times with packed rows |

## 9. TSAI's review and what changed

TSAI reviewed the first version on 28 Nov.

| TSAI's point | What changed |
|---|---|
| Name the two tests and the machine | Section 4: z-loss and batch size, the 82.0M model, packed rows, 1,221 steps, two seeds, the team GPU in bf16; the job request |
| Keep "behaviour at the main-run size" as a limit of the evidence, not a claim | Section 10 |
| Make sure the dates do not read as dates TSAI gave | Section 11 |

"This stays a draft until the code and evidence are in": the code and the CPU evidence are in; the GPU evidence follows the runs.

## 10. What it cannot tell

This is a limit of the evidence, not a claim about the main run.

- **Size and length:** the tests run 1,221 steps at 82M parameters. They rank options at this size, and do not show how the recipe behaves at the main-run size or length.
- **Tokens, below TSAI's protocol:** each run sees about 7.5M real tokens in the control and z-loss arms (3 rows × about 2,038 real tokens × 1,221 steps) and about 19.9M in the 8-row arm. TSAI's protocol for recipe tests is 100M to 500M tokens. Team 5 chose dry run 2's length for this lab (D8) so the six runs fit in about 9 GPU hours; a 100M-token run (about 48 GPU hours) is the follow-up, and the request offers to resize if TSAI wants it now.
- **Batch size:** the test keeps TSAI's learning rates. A larger batch usually wants a higher learning rate, so if 8 rows does worse, the cause may be the learning rate, not the batch. Test 2 therefore shows whether a larger batch works at today's rates, not which batch is best, and it does not give the main-run batch size. A retuned-rate comparison (a critical-batch sweep) is a follow-up (section 12).
- **Seeds:** two seeds give a rough noise floor, not a confidence interval.

## 11. Plan

These are Team 5's own target dates, not dates set by TSAI.

| Step | What | Target |
|---|---|---|
| 1 | Approach note (this PR) | Sat 28 Nov, done |
| 2 | Recipe plan for TSAI's review (#893 comment), switches and tests | Sun 29 Nov, done |
| 3 | Packed rows in, the job request and its CPU checks | Sun 29 Nov, done |
| 4 | The two tests on the team GPU | Mon 30 Nov to Tue 1 Dec, once accepted |
| 5 | Results, final recipe, and the two gate values for #951's sheet | Wed 2 Dec, 07:00 IST |
| 6 | The follow-ups (section 12) proposed to TSAI with the results; a new job request only if TSAI wants one | With step 5 |

## 12. Follow-ups after the six runs

Proposed to TSAI with the results; none is in the current job request. Each would be its own job request, in the same template, with Shivanshu's approval.

| Follow-up | Question | What it would run | Size | When it matters |
|---|---|---|---|---|
| **Critical-batch sweep** | What batch size should the main run use? | The test model (82M) at about 4 batch sizes (for example 3, 8, 16, 32 packed rows), each with 2 to 3 learning rates, 1 seed first; compare the compute to reach the same loss. The critical batch is where a larger batch stops cutting the steps needed | About 8 to 12 runs, about 12 to 18 GPU hours (each 82M run is about 1.5 hours: six runs, about 9) | Needed for a measured main-run batch size. Cheaper path: a one-seed screen on Kaggle or Colab first, then the best two on the team GPU with 2 seeds |
| **100M-token recipe test** | Do the kept settings hold at TSAI's protocol length (100M to 500M tokens)? | The control and the best arm at about 100M real tokens | About 48 GPU hours | If TSAI wants the protocol length before the main run |

**Reading Test 2 for the sweep:** if 8 rows is clearly worse than 3 at the same learning rates, a larger batch needs a retuned rate and the sweep is worth running; if 8 rows is as good or better, larger batches already work at today's rates and the main run can start from a larger batch, or grow it (batch warm-up). **Alternatives to a sweep:** TSAI sets the main-run batch size from published practice, or the main run uses a batch warm-up.
