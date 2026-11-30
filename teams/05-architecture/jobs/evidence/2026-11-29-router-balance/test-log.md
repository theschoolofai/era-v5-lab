# Test log: router-balance arms (jobs/2026-11-29-router-balance.md)

The same script (`teams/05-architecture/harness/train_week2.py`) and arm files, run before the request: on a Colab T4 (dry run 2's arm at full shape) and on a laptop CPU (every arm, small shape). Smoke mode marks these "not a quality result"; they check that the setup is right and every arm runs.

## 1. Colab T4, dry run 2's arm, full shape (28 Nov)

Training text: the first 10,000 documents of sample-v0 shard `en-fineweb-edu-train-000000` (9,999,399 tokens), decoded with the frozen p1536 tokenizer (sha256 e6b93a93...); decoding and re-encoding gives the same tokens on the 50 documents checked. Held-out: `teams/05-architecture/heldout_v1/data/heldout_v1.jsonl` (sha256 21c6e4b2...). Arm: dry run 2's arm with `run.dtype: fp32` (the T4 has no fast bf16).

```
python teams/05-architecture/harness/train_week2.py --config <dry run 2's arm, fp32> --runtime teams/05-architecture/configs/runtime.yaml --tokenizer-release frozen-p1536 --tokenizer p1536_tokenizer.json --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --train-data train.jsonl --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl --device cuda --seed 1234 --out out/sizing --smoke --smoke-steps 1221 --stop-after 20 --expert-load-every 10 --no-checkpoint
```

```
T3 SIZING RESULT
GPU: Tesla T4
exit code 0, wall 415s, 20 training steps logged
step time (median, steps 4+): 9.22 s
real tokens/s: 692
GPU memory allocated (max logged): 2.14 GiB
start-up + step-0 evaluation (wall minus steps): 224s
expert_load rows: [10, 20]
step-10 busiest share per layer: [44.8, 49.7, 49.5, 47.2, 49.5, 48.0, 49.7, 48.7]
val/bpb at step 0: 2.160660032078147
estimate for one 600-step run without evaluations: 92 min
```

Held-out bits per byte at step 0, 2.1607, is dry run 2's step-0 value (#869), and every layer's busiest expert is at 45% to 50% by step 10, as in dry run 2: the setup reproduces dry run 2's start.

Second run, the same with 8, 4 and 2 rows per pass (copied runtime file, evaluation every 600 steps), 10 steps each:

```
T3 SIZING RESULT 2
GPU: Tesla T4
rows per pass 8: exit 1, out of memory True | torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 768.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 535.81 MiB is free.
rows per pass 4: exit 1, out of memory True | ... Tried to allocate 512.00 MiB ... 147.81 MiB is free.
rows per pass 2: exit 1, out of memory True | ... Tried to allocate 752.00 MiB ... 691.81 MiB is free.
```

So the T4 runs one row per pass at 9.2 s per step: a full 1,221-step run takes about 3 hours, which is why the arms need the team GPU.

## 2. Laptop CPU, every arm, small shape (28 Nov)

200 documents of the same training text, 10 held-out documents, rows of 64 positions, 2 rows per step, 2 steps, expert load every step:

```
python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/arms/router_balance/<arm>.yaml --runtime teams/05-architecture/configs/runtime.yaml --tokenizer-release frozen-p1536 --tokenizer p1536_tokenizer.json --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --train-data train.jsonl --heldout-data heldout.jsonl --device cpu --seed 1234 --out out/<arm> --smoke --smoke-steps 1221 --stop-after 2 --smoke-seq-len 64 --smoke-batch-size 2 --expert-load-every 1 --no-checkpoint
```

| Arm | Exit | val/bpb, step 0 | Loss, steps 1 and 2 | Layer 0, experts 0 to 5, step 2 | bias_gamma |
|---|---|---:|---|---|---:|
| base (A0) | 0 | 3.1902 | 10.476, 10.614 | 95, 0, 0, 0, 1, 0 | 0.001 |
| gamma_low (A1) | 0 | 3.1902 | 10.476, 10.615 | 95, 0, 0, 0, 1, 0 | 0.0001 |
| gamma_high (A2) | 0 | 3.1902 | 10.476, 10.615 | 90, 0, 0, 0, 1, 0 | 0.01 |
| fast_start (A3) | 0 | 3.1902 | 10.476, 10.615 | 90, 0, 0, 0, 1, 0 | 0.001 (0.01 to step 200) |
| sample_window (A4) | 0 | 3.1902 | 10.438, 10.569 | 22, 7, 2, 4, 14, 19 | 0.001 |
| aux_loss (A5) | 0 | 3.1902 | 10.476, 10.613 | 95, 0, 0, 0, 1, 0 | 0.001 |
| zero_guard (A6) | 0 | 3.1902 | 10.476, 10.614 | 95, 0, 0, 0, 1, 0 | 0.001 |
| guard_row_mask (A7) | 0 | 3.1902 | 10.476, 10.614 | 95, 0, 0, 0, 1, 0 | 0.001 |
| gamma_mid (A2b) | 0 | 3.1902 | 10.476, 10.613 | 94, 0, 0, 0, 1, 0 | 0.003 |
| aux_loss_strong (A5b) | 0 | 3.1902 | 10.476, 10.614 | 96, 0, 0, 0, 1, 0 | 0.001 |
| sample_window_bias (A4b) | 0 | 3.1902 | 10.438, 10.567 | 22, 8, 2, 4, 14, 20 | 0.001 |

Every arm runs; the step-0 score is the same for all (same model and data); A2 and A3 move the bias faster (90 instead of 95 at step 2); A4 spreads the choices at once. Two CPU steps cannot show the rest; that is what the runs are for.

## 3. Colab T4 screen of the early-collapse arms (29 Nov)

Before asking for the team GPU, the arms that target the early collapse were screened on a Colab T4: dry run 2's model, recipe, batch and 1,221-step schedule in fp32, expert load every 5 steps, no held-out evaluation after step 0. An arm fails at the first logged step from step 25 with any layer's busiest expert above 31.25% (TSAI's 5 times line) and is stopped there. Commit 25d0e51b, seed 1234, notebook `t3_screen_a2_a4_a5.ipynb` (Drive checkpoints, resumable).

```
T3 SCREEN RESULT
GPU: Tesla T4 | commit 25d0e51b
rule: fail at the first logged step from 25 with any layer busiest > 31.25%; expert load every 5 steps
A2 (gamma_high): FAIL at step 25: busiest 47.3% in layer 0 | attempts 1 | val/bpb step 0 2.160660032078147
A4 (sample_window): FAIL at step 75: busiest 31.4% in layer 5 | attempts 1 | val/bpb step 0 2.160660032078147
A5 (aux_loss): FAIL at step 25: busiest 47.5% in layer 1 | attempts 1 | val/bpb step 0 2.160660032078147
```

Per layer, from the runs' `metrics.jsonl`:

| Arm | Layers above 31.25% | What the per-layer data shows |
|---|---|---|
| A2 (bias step 0.01) | 5 of 8 at step 5; 6 of 8 at step 25 | The busiest expert changes at almost every logged step (layer 0: expert 9, 4, 14, 10, 4): the larger step overshoots and moves the collapse from expert to expert |
| A4 (sampling, 200 steps) | 0 of 8 to step 70; 1 of 8 at step 75 | Every layer at 10% to 17% for 40 steps, no expert at zero; then layer 5 alone climbs (expert 11: 21%, 26%, 28%, 31.4%) while sampling ignores the bias |
| A5 (loss weight 0.001) | 8 of 8 to step 20; 5 of 8 at step 25 | Like dry run 2's start (44% to 50% in every layer); three layers come down by step 25 (23%, 18%, 29%) |

A1 (bias step 0.0001) is not run: at a tenth of dry run 2's step, the bias cannot fix in 1,221 steps what dry run 2 fixed by about step 350. A3 is the same as A2 for its first 200 steps, so it fails with A2. Limits: fp32 on a T4, one seed, 25 to 75 steps. Second screen of stronger settings: below.

### Second screen (29 Nov)

Same rule, shape and notebook (`t3_screen2_a5b_a2b_a4b.ipynb`), commit ceac45e4, seed 1234. Each arm is the stronger setting its first-screen failure pointed to.

```
T3 SCREEN RESULT 2
GPU: Tesla T4 | commit ceac45e4
rule: fail at the first logged step from 25 with any layer busiest > 31.25%; expert load every 5 steps
A5b (aux_loss_strong): FAIL at step 25: busiest 40.7% in layer 3 | attempts 1 | val/bpb step 0 2.160660032078147
A2b (gamma_mid): FAIL at step 25: busiest 49.7% in layer 0 | attempts 1 | val/bpb step 0 2.160660032078147
A4b (sample_window_bias): PASS to step 250: highest busiest share from step 25 29.6% | attempts 1 | val/bpb step 0 2.160660032078147
```

Per layer at step 25, busiest share in percent / experts at zero, layers 0 to 7:

| Arm | Layers 0 to 7 | Layers above 31.25% | Compared with the first screen |
|---|---|---|---|
| A5b (loss weight 0.01) | 22/2, 28/6, 26/2, 41/3, 36/3, 18/1, 39/2, 30/2 | 3 of 8 | Better than A5 (5 of 8, worst 47.5%), not enough |
| A2b (bias step 0.003) | 50/1, 23/1, 26/2, 47/2, 35/3, 41/2, 48/3, 42/5 | 6 of 8 | Same as A2 (6 of 8): the bias step size does not fix the start |
| A4b (sampling plus bias, 200 steps) | 12/0, 11/0, 9/0, 11/0, 11/0, 9/0, 9/0, 11/0 | 0 of 8 | A4 was even too at step 25; A4b stays even to step 200 |

A4b over its 250 steps (busiest share across all layers; no expert at zero at any logged step):

| Steps | Busiest share | Note |
|---|---|---|
| 5 to 200 (sampling on) | 10.8% to 21.2% | Even; at step 200 every layer is at 7% to 12% |
| 205 (sampling off) | 25.4% | Jumps within 5 steps: layers 4, 5 and 7 at 23% to 25% |
| 205 to 250 | 23.3% to 29.6% (step 220, layer 7) | Stays under the line, 1.6 points below at its highest; 27.6% at step 250 |

Training loss (next-token) at step 25: A4b 8.067, A2b 8.070, A5b 8.082; A4b at step 250: 6.650. About 1,900 tokens/s for all three on the T4 in fp32. Limits: one seed, 250 of 1,221 steps. The jump when sampling stops means A4b must run the full schedule on the team GPU to show whether it stays under the line after step 250.

## 4. Tests

`python -m pytest teams/05-architecture/tests -q`: 332 passed, 12 skipped (29 Nov), including `tests/test_router_balance_arms.py` (21 tests: each switch does what it says, is off by default, Udit's two row-mask checks, and the guard's buffer on a zero-gradient first step) and `tests/test_run_report.py` (17, including the expert-load charts, peak memory and idle time). The exact count is in the PR's latest commit message.

## 5. Resuming checkpoints (29 Nov)

Laptop CPU, the small shape of section 2, Team 7 checkpoint store, stop and resume.

| Check | How | Result |
|---|---|---|
| A6 and A7 resume (56534dbf) | Stop at step 4, resume to step 6, against a straight run to 6 | Same losses at steps 5 and 6 |
| Old checkpoints continue (`--resume-allow-change`, 4e75162a) | A checkpoint from 24a1cfd2 (old code, 90-minute cap) at step 4, resumed by the new code with the switch to step 6 and then normally to step 8, against a straight 24a1cfd2 run to step 8 | Same losses at steps 5 to 8 for A0, A6 and A7 |
| Growth window across a resume (design task 3) | `--route-window 2:4` (sampled routing for steps 3 to 6), stop at step 4, resume to step 8 without the flag, against a straight run to 8 | Same losses and expert loads at steps 5 to 8; the window changes routing (step 3 differs from a run without it; steps 1 and 2 are the same) |


## 6. Colab T4 runs to step 800: A0, A4b, A6, A7 (29 Nov)

Dry run 2's model, recipe, batch and 1,221-step schedule in fp32 on a Colab T4, seed 1234, expert load every 5 steps, held-out evaluation at steps 0 and 600, **no early stop**: every arm runs to step 800 so all can be compared at the same steps. The learning rate is still at its plateau at step 800, so compare arms with each other, not with dry run 2's final loss. Commit 4e75162a. **Resumed runs: A0 and A6** (marked in the table) were stopped and resumed across the code fixes with `--resume-allow-change` (section 5 shows such a resume matches a straight run); A4b and A7 ran straight. No other section's run was resumed. Two Colab accounts: A0 then A4b on one, A6 then A7 on the other. Notebooks: `notebooks/t3_resume_a0_a4b.ipynb`, `notebooks/t3_resume_a6_a7.ipynb`.

Every number below comes from the metrics files in `colab-800/` and is recomputed by `python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/colab-800/summarize.py` A4b's first run was cut off at step 650 (its printed trace is kept in `colab-800/A4b-printed-trace.txt`); the numbers below are from its rerun to step 800 (29 Nov afternoon, the same commit, seed and settings), whose busiest share matches the first run's at every printed step to 650.

| Arm | Reached | Busiest share, highest from step 25 | Last logged step above 31.25% | Idle experts from step 300 (50+ steps at zero) | Held-out bpb, step 600 | Training loss, steps 781 to 800 |
|---|---|---|---|---|---|---|
| A0 (dry run 2, the control), **resumed** | 800 | 50.0% | 385 | 0 (longest 25 steps) | 2.297 | 5.790 |
| A4b (sampling plus bias, steps 0 to 200) | 800 | **30.9% (step 255)** | **none** | **0** (no expert at zero for 5 steps in a row) | **2.187** | 5.796 |
| A6 (#919's guard), **resumed** | 800 | 50.0% | 305 | 1: layer 4, expert 6, at zero from step 725 to 800 (layers counted from 1) | 2.317 | 5.785 |
| A7 (Sourav's guard plus row mask) | 630 | 50.0% | 280 | 0 to step 630 (longest 15 steps) | 2.281 | — |

Busiest share every 100 steps (%):

| Step | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
|---|---|---|---|---|---|---|---|---|
| A0 | 43.2 | 41.2 | 34.2 | 25.9 | 14.1 | 16.8 | 13.8 | 12.8 |
| A4b | 14.5 | 12.0 | 20.6 | 17.7 | 10.6 | 9.8 | 11.9 | 11.5 |
| A6 | 47.2 | 40.4 | 34.1 | 19.9 | 13.3 | 12.7 | 13.8 | 15.6 |
| A7 | 47.4 | 40.5 | 27.4 | 22.7 | 16.7 | 17.0 | — | — |

**What this shows.**
- **The early collapse is reproduced, and only A4b prevents it.** A0, A6 and A7 reach 50% by step 25 to 50 (51 to 53 experts at zero at step 25) and stay above the line to step 280 to 385. A6 and A7 do not change it, as expected: they target the late idle experts. A4b stays at 10% to 21% while sampling is on (steps 5 to 200); when it stops at step 200 the busiest share rises, to 30.9% at step 255 at most, 0.35 points under the line, then falls to about 10% to 15% from step 425 to step 800. At most 2 experts are at zero at any logged step from step 25, and none stays at zero for 5 steps in a row.
- **The late idle experts are not reproduced on Colab by step 800.** In dry run 2 they appeared from about step 650; here A0 has none (no expert at zero for more than 25 steps in a row). So these runs cannot show whether A6 or A7 fixes them. A6 has one expert at zero from step 725 to the end; with one seed and a control without the problem, this does not say the guard causes it.
- **Loss.** Held-out bits per byte at step 600: A4b 2.187, against 2.281 to 2.317 for A0, A6 and A7, which are within 0.04 of each other. A4b is 0.110 lower than A0; with one seed each, and held-out bits per byte moving by more than that between evaluations in dry run 2, this is a lead to confirm with a second seed, not a result. Training loss at steps 781 to 800 is the same across arms: A0 5.790, A4b 5.796, A6 5.785.
- **So A4b is the candidate for the early collapse:** under the line at every logged step from step 25 to 800, with no idle experts and no cost in training loss. Its closest approach (30.9%, step 255, just after sampling stops) is the point to watch at full length and in bf16.

**What was lost, and why.** Colab's GPU limit cut both accounts' runtimes in the first attempt: A4b at about step 650 (rerun to 800, above) and A7 at about step 630. Colab writes to Google Drive in the background, and the upload ran about 30 minutes behind (A0's `progress.txt` records step 800 at 06:14 UTC; Drive received it at about 06:43 UTC). So A4b's checkpoints (steps 137 to 547) and metrics, and A7's step-483 weights file, never reached Drive. A0, A6 and A7's metrics did.

**Reruns (29 Nov).**
- A4b again from step 0 to step 800 on Colab: done (above).
- A0 and A7 to the full 1,221 steps, side by side on Kaggle's two T4s: done, section 7.

**Files.** `colab-800/<arm>/metrics.jsonl` (every logged step, with the per-layer expert load), `result.json` (the notebook's summary), `trainer-log-N.txt` (the trainer's output per attempt); `screen1/`, `screen2/`: the metrics of the two screens in section 3; `notebooks/`: every Colab and Kaggle notebook used.

## 7. Kaggle, the full 1,221 steps: A0 and A7 side by side (29 Nov)

The same setup as section 6 (dry run 2's model, recipe, batch and schedule in fp32, seed 1234, expert load every 5 steps), on Kaggle's two T4s, one arm per GPU, **to the end of the schedule, decay included**. Held-out evaluation at steps 0, 600, 1,200 and 1,221. Commit 4e75162a. Notebook: `notebooks/t3_long1221_a0_a7_kaggle.ipynb`. Every number below is recomputed by `python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/summarize.py` from `kaggle-1221/<arm>/metrics.jsonl`. Layers are counted from 1, experts from 0. The last logged expert load is at step 1,220 (it is logged every 5 steps).

| Arm | Busiest share, highest from step 25 | Last logged step above 31.25% | Idle experts from step 300 (50+ steps at zero) | Held-out bpb, step 600 | step 1,200 | step 1,221 | Training loss, steps 1,201 to 1,221 |
|---|---|---|---|---|---|---|---|
| A0 (dry run 2, the control) | 50.0% (step 40) | 385 | **layer 7, expert 10: at zero from step 835 to 915, back for a while, then at zero from step 945 to the end** (280 steps) | 2.297 | 2.022 | 2.032 | 5.468 |
| A7 (Sourav's guard plus row mask) | 50.0% (step 35) | 280 | layer 8, expert 3: at zero from step 815 to 935 (125 steps), **then back in use to the end** | 2.281 | **1.944** | **1.959** | **5.449** |

Busiest share every 100 steps (%):

| Step | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 | 1,100 | 1,200 | 1,220 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 43.2 | 41.2 | 34.2 | 25.9 | 14.1 | 16.8 | 13.8 | 12.8 | 13.9 | 13.6 | 14.9 | 15.1 | 16.4 |
| A7 | 47.4 | 40.5 | 27.4 | 22.7 | 16.7 | 17.0 | 16.8 | 14.1 | 15.1 | 14.4 | 14.1 | 14.8 | 13.0 |

**What this shows.**
- **The late idle experts do appear at Colab scale, but only over the full schedule.** By step 800 (section 6) A0 had none; here one of A0's experts stops getting tokens at step 835, and from step 945 it stays at zero to the end (280 steps, through the whole decay). That is the dry run 2 problem, smaller (one expert here).
- **A7's idle expert comes back.** One A7 expert is at zero for 125 steps (815 to 935) and then is used again until the end. That is what the guard and the row mask are for: with no gradient, the optimizer keeps moving an idle expert's router row on stale momentum; A7 stops that, so the expert can win tokens again. (Corrected 29 Nov after Sourav Dhar's review: the router is on Muon (since #736) and weight decay is 0 in dry run 2's settings, so it is Muon's momentum that moves an idle row: it shrinks by 0.95 a step, and Newton-Schulz scales a small router row back up to a sizeable step (Sourav Dhar, a7x/ evidence).)
- **Loss.** At the end A7 is lower: held-out bits per byte 1.959 against 2.032 at step 1,221 (0.073 lower), 1.944 against 2.022 at step 1,200, and training loss 5.449 against 5.468 over the last 20 steps. One seed each; at step 600, before any idle expert, the two are within 0.02 (2.281 against 2.297).
- **The early collapse is the same in both** (50% at step 35 to 40, above the line to step 280 to 385), as expected: A7 does not target it. Only A4b fixes that (section 6).

**What this does not show yet.** Whether A6 (#919's guard alone, without the row mask; #919 is approved, so this is what main will do) is enough, and whether A4b and A7 work together. Both run next (below).

**Next run (29 Nov), done: section 8. A6 and A4b+A7 to 1,221, side by side on Kaggle** (`notebooks/t3_long1221_a6_a4b_a7_kaggle.ipynb`). A4b+A7 is the new arm `configs/arms/router_balance/sample_window_bias_guard_mask.yaml`: A4b's `model.moe` (sampling plus bias for steps 0 to 200) and A7's `optim` (`skip_zero_grad` and `mask_idle_rows`), nothing else changed; `tests/test_router_balance_arms.py` checks that it is exactly the two. A laptop CPU check (2 steps, 176,398,881 parameters) runs both arms.

**Files (section 7).** `kaggle-1221/<arm>/metrics.jsonl`, `kaggle-1221/summarize.py`.

## 8. Kaggle, the full 1,221 steps: A6 and A4b+A7 side by side (29 Nov)

The same setup as section 7, on Kaggle's two T4s, one arm per GPU (R22). Branch `g5-lab5-router` as pushed with ab7dfe17, which added the arm file `sample_window_bias_guard_mask.yaml` (A4b+A7); A6 is `zero_guard.yaml`. (The metrics zip does not record the commit; the notebook clones the branch at start.) Notebook: `notebooks/t3_long1221_a6_a4b_a7_kaggle.ipynb`. Every number is recomputed by `python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/summarize.py`, which now covers all four full runs. Layers counted from 1, experts from 0.

| Arm | Busiest share, highest from step 25 | Last logged step above 31.25% | Idle experts from step 300 (50+ steps at zero) | Held-out bpb, step 600 | step 1,200 | step 1,221 | Training loss, steps 1,201 to 1,221 |
|---|---|---|---|---|---|---|---|
| A0 (section 7) | 50.0% (step 40) | 385 | layer 7, expert 10: from 945 to the end | 2.297 | 2.022 | 2.032 | 5.468 |
| A6 (#919's guard) | 50.0% (step 40) | 305 | three: layer 3, expert 9 (805 to 1,090); layer 4, expert 6 (725 to 845); layer 7, expert 15 (975 to 1,215, back only at step 1,220) | 2.317 | 2.004 | 2.010 | 5.491 |
| A7 (section 7) | 50.0% (step 35) | 280 | layer 8, expert 3: 815 to 935, then back | 2.281 | 1.944 | 1.959 | 5.449 |
| **A4b+A7** | **30.9% (step 255)** | **none** | **none** | **2.194** | 2.040 | 2.031 | 5.515 |

Busiest share every 100 steps (%):

| Step | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 | 1,100 | 1,200 | 1,220 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A6 | 47.2 | 40.4 | 34.1 | 19.9 | 13.3 | 12.7 | 13.8 | 15.6 | 15.9 | 20.3 | 17.0 | 19.3 | 18.2 |
| A4b+A7 | 14.5 | 12.0 | 20.8 | 19.0 | 11.5 | 13.1 | 12.0 | 13.3 | 13.7 | 11.5 | 10.2 | 10.7 | 12.6 |

**What this shows.**
- **A4b+A7 fixes both problems in one run:** under the line at every logged step from step 25 (highest 30.9% at step 255, as A4b alone in section 6) and no idle expert; its late busiest share (10% to 14%) is the lowest of the arms.
- **The guard alone (A6) is not enough:** three experts sit idle for 125 to 290 steps; one comes back only at the last logged step. With the row mask (A7) one expert, for 125 steps; with A4b as well, none.
- **Loss:** A4b+A7 ends level with A0 on held-out bits per byte (2.031 against 2.032) and 0.103 lower at step 600; its training loss over the last 20 steps is 0.047 higher. A7 alone has the lowest end score (1.959). One seed each; the confirmation (2 seeds, bf16) decides.

**Recommendation** (README, "Recommendation and what goes to TSAI"; D16): A4b+A7, with A4b+A7x (Sourav Dhar's exact row mask, merged 29 Nov: no threshold, routers only, the cost of #919's guard; evidence in `a7x/`) as an optional pair of runs in the confirmation.

**Files (section 8).** `kaggle-1221/A6/metrics.jsonl`, `kaggle-1221/A4b+A7/metrics.jsonl`.

## 9. Warm-up (A3) against A2 on CPU, and evenness per layer (30 Nov)

**Warm-up.** A CPU check confirms it: run for 6 steps with the same seed and data, A2 and A3 give the same expert load in every layer at every step and the same losses (test log section 9), so A2's screen (47.3% at step 25) is A3's too. Setup: laptop CPU, dry run 2's model (176.4M), `--smoke --smoke-seq-len 64 --smoke-steps 6 --expert-load-every 1`, seed 1234, the 400-document training file and 30 held-out documents of section 2's checks; arms `gamma_high.yaml` (A2) and `fast_start.yaml` (A3).

**Evenness per layer over time** for every arm: `lab5/router_balance/results/evenness_per_layer.svg` and the per-layer tables in `results/results.md`, both from `lab5/router_balance/charts.py` on the committed metrics. A0, A6 and A7 fall below 20% evenness (one expert at 5 times the even share) in every layer during the early collapse; A4b and A4b+A7 never do (lowest 20.2%, A4b, layer 5, step 255).

## 10. A7 and A7x: where the masks differ (30 Nov)

TSAI's re-review asked for "proposed solution, to be tested to TSAI's protocol". The proposal is A4b+A7x (Sourav Dhar's exact router-row mask) with A4b+A7 as the fallback, so two checks, with no new GPU run, say what of A4b+A7's result carries over.

**Check 1, Kaggle metrics.** `python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/low_load_counts.py` (output `kaggle-1221/low_load_counts.txt`). From the expert load logged every 5 steps over the full 1,221 steps: experts with exactly 1 or 2 tokens in a step, the only case where A7's 1e-6 threshold could hold a live router row. A4b+A7: 7 of 31,232 logged expert-steps (steps 210 to 345; five of them layer 4, expert 10, at steps 265 to 280). A7: 347; A0: 278; A6: 251.

**Check 2, CPU.** `python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/a7_a7x_shadow.py --tokenizer <p1536 tokenizer.json> --train-data <first 2,000 documents of the Colab training file> --heldout-data <30 held-out documents> --steps 60 --out <dir>` (report `kaggle-1221/a7_a7x_shadow_report.json`). Dry run 2's model at full size in fp32, 8 rows of 256 per step, seed 1234, 60 steps; A7 against A7x and A4b+A7 against A4b+A7x; at every Muon step every row each mask held, with expert load every step.

| | A7 against A7x | A4b+A7 against A4b+A7x |
|---|---|---|
| Router rows of experts with no token (expert-layer-steps) | 1499: all held by A7; A7 also held 1 live row | 0 (A4b's window): the router masks never differ |
| Head `tok_u` rows held per step by A7 (A7x: none) | 17,246 (126,983 of 131,072 at some step) | 16,506 (126,508 at some step) |
| Loss gap, largest / mean of the last 10 steps | 0.105 / 0.036 | 0.016 / 0.007 |

Reading: in A4b+A7x the routers behave as in A4b+A7; the difference is A7's freezing of rare units' head rows, so A4b+A7x's loss is untested. Rounding divergence between two runs was not measured separately. A CPU, 60-step check: it shows where the masks act, not how the runs end.
