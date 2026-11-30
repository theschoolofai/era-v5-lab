# TST in the paper's form: a small screen (Team 5, follow-up to #891)

**Status, 1 Dec: trainer changes built and tested; the Kaggle screen is ready to run.** No results yet. This PR is a small test of Token Superposition Training (TST) as the paper runs it. #891 (T2) reviewed TST and recommended testing it first; this is that test, kept apart so #891 stays a plan.

## Why

- **The paper** (Peng, Gigant, Quesnelle, arXiv 2605.06546) reports a better loss at the same compute, including up to 2.5&times; less compute at equal loss on a 10B MoE.
- **Our trainer's TST is a different form** (`harness/week2/tst.py`, TSAI's 21 Nov recipe): it bags the same window, so each step sees the same data with less compute. TSAI found no gain with it on KE2.
- So **the paper's form has never been tested on our model.** This screen tests it.

## The screen

| | Control | TST, the paper's form |
|---|---|---|
| Steps 1 to 30% | Normal training | Bags of 4 tokens, plain average, each position predicts the next bag; **4&times; the tokens per step**, so the same compute per step |
| Steps 30% to 100% | Normal training | Normal training |

- **Model:** T4's 82M model (dry run 2's design with 6 routed experts).
- **Rows:** unpacked in both arms. Packing with TST is a fix needed for the main run, not for a fair small test.
- **Run:** 1,221 steps, seed 1234, fp32, on two T4s (Kaggle), one arm per GPU, about 3 hours.

## Trainer changes (built)

Both are off by default. TSAI's form (power weights, the same batch) is unchanged.

| Setting | What it does | Where |
|---|---|---|
| `run.tst_weights: plain` | A plain average of the bag's targets (1/s each) instead of the power weights | `harness/week2/tst.py`: `bag_weights`, `set_weights`; `tst_loss(..., weights=)` |
| `run.tst_more_rows: true` | In the TST phase, each step reads `tst_bag` batches and joins them row-wise (`tst.step_batch`). With bags of 4: 32 rows of 2,048 give 32 &times; 511 = **16,352 bag positions**, against the control's 8 &times; 2,048 = 16,384 token positions, so about the same compute per step on 4&times; the text | `harness/train_week2.py` (the step's batch), `harness/week2/config.py` (both need `run.tst`) |
| Screen arms | `configs/arms/tst_paper/control.yaml` (dry run 2 with 6 routed experts, 8 unpacked rows) and `paper_tst.yaml` (bags of 4, plain, 30%, 4&times; rows): TST on steps 1 to 366, normal from 367 | `configs/arms/tst_paper/` |

**Tests** (`tests/test_tst_paper_form.py`, 5 passed; TSAI-form tests unchanged and passing):

- **Plain weights:** they are 1/s, and the plain loss matches a slow hand-written reference.
- **More rows:** in the TST phase a step joins 4 batches in stream order; after the phase, and with the setting off, it reads one batch.
- **Config:** both settings need `run.tst`; wrong values are refused.
- **Through the real trainer:** a TST step reads **exactly 3&times;** the real tokens of a normal step (bags of 3 in the test), and normal steps after the phase are unchanged.

**Merging main first:** this branch was cut before #891 and #893 merged. The screen's arms use T4's settings, so main has to be merged into the branch before the run. The edits avoid the lines main changed.

## Measures

| Measure | Why |
|---|---|
| Held-out bits per byte at the end, and every 300 steps | Does TST end better at the same compute? |
| Real tokens used by each arm | TST uses about 1.9&times; the data; the trade has to be visible |
| Training loss around the switch at 30% | A short jump is expected; how long it lasts matters |
| Real tokens per second | The compute per step should match |

## What it answers, and what it does not

- **Answers (early screen, one seed):** whether the paper's form helps our model at equal compute.
- **Does not answer:**
  - whether it holds at scale (TSAI's protocol: 49M to 100M, 100M tokens, 2 seeds);
  - whether Stage 1 has the data to spare (TST trades data for compute; Data A, #959).

## If it shows a gain: next steps

1. **TSAI's protocol test:** control against the paper's TST at equal compute, recording the tokens each arm uses.
2. **The data check:** use TST only if Stage 1 has tokens to spare; otherwise the paper's output-only form needs no extra data.
3. **The main-run setup:**
   - packed rows with TST (Team 5's trainer; Team 6's option 1);
   - a first loader stage at 4&times; the tokens per step (Team 6);
   - resuming inside the TST phase (Team 7);
   - expert balance during the TST phase (#892's settings).
4. **Evaluation:** training loss in the TST phase is not comparable; gates (#951) and held-out checks apply after it ends.
5. **Settings and decision:** bags of 4, plain average, the first 30% of steps; TSAI decides.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan (draft PR) | Mon 30 Nov |
| 2 | The two trainer changes, tests, CPU check | Tue 1 Dec, done |
| 3 | The Kaggle screen (`tst_paper_screen_kaggle.ipynb`, 2 T4s, about 4 hours) | After main is merged into this branch |
| 4 | Results here; the PR marked ready | After step 3 |
