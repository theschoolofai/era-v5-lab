# TST in the paper's form: a small screen (Team 5, follow-up to #891)

**Status, 30 Nov: plan only (draft PR).** No code or runs yet. This PR holds the plan for a small test of Token Superposition Training (TST) as the paper runs it. #891 (T2) reviewed TST and recommended testing it first; this is that test, kept apart so #891 stays a plan.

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

## Trainer changes it needs

1. `run.tst_weights: plain`: a plain average of the bag's losses (today only power weights).
2. During the TST phase, 4&times; the rows per step, so each step sees 4&times; the text at the same compute.

Both off by default, with unit tests, and checked on CPU before any GPU time.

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
| 2 | The two trainer changes, tests, CPU check | After Lab 5's deadline (Wed 2 Dec) |
| 3 | The Kaggle screen | After step 2 |
| 4 | Results here; the PR marked ready | After step 3 |
