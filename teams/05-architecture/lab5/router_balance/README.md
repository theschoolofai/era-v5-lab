# Router balance (Lab 5, Team 5 design task 4): is balancing working?

**Brief (Team 5, design task 4):** "Look at expert load per layer in the dry run 2 record ... Is balancing working? Test: bias step size, warm-up, a window with probabilistic routing after growth, and a small auxiliary term. Report the evenness percentage per layer over time. A chart where one expert takes 5 times the even share is a failed router."
**Owner:** Deepjyoti Saha (@deepjyotisaha), Team 5. **PR:** #892. **Works with:** design task 3 (growth: the same sampling window after experts are added), #919 (Udit Singhania's guard), Sourav Dhar's row mask.

> **Update, 2 Dec ([#1093](https://github.com/theschoolofai/era-v5-lab/pull/1093)): A4b+A7 is now the recommended router fix, replacing A4b+A7x.** Two seeds on Kaggle, the second with A4b+A7, A4b+A7x and A4b+A8 trained side by side: A4b+A7 beats A4b+A7x on held-out bpb at both seeds (2.031 against 2.080; 2.064 against 2.126), and at seed 1235 A4b+A7x stays over 31.25% to the end while A4b+A7 is under from step 450. A8 balances worst and is not proposed. Caveats: on current code A4b+A7 does not reproduce the clean run below (over the line until step 450, 5 dead experts at seed 1235), and A7 costs more than A7x at the main-run size. Still an early screen; which arm goes forward is TSAI's call. Numbers: [`../router_adamw/README.md`](../router_adamw/README.md#results-two-seeds-early-screen). The text below is as of 30 Nov.
>
> **Status, 30 Nov.** Every run here is an **early screen**: one seed, fp32 on T4s, dry run 2's 176.4M-parameter model, about 8.4M real tokens, below TSAI's protocol (49M to 100M parameters, 100M to 500M tokens, at least 2 seeds). **Proposed solution, to be tested to TSAI's protocol: A4b+A7x** (A4b's sampling window, #919's guard and Sourav Dhar's exact router-row mask), **with A4b+A7 as the fallback**. A4b+A7 is the only arm that passed every balance condition in the screens. The team-GPU confirmation is **not requested** (TSAI's re-review, 30 Nov); the proposed protocol test is [below](#the-proposal-and-the-test-to-tsais-protocol).

---

## The answer in one screen

| Question | Answer | Evidence |
|---|---|---|
| Evenness per layer over time (TSAI's ask) | Every arm, every layer, every 5 steps: [the chart](#evenness-per-layer-over-time). Below 20% evenness (TSAI's 5x line) only in the early collapse of A0, A6 and A7; never in A4b or A4b+A7 | `results/evenness_per_layer.svg`, `results/results.md` |
| Is balancing working in dry run 2? | **No.** Two separate problems: an **early collapse** (one expert takes up to 50% of a layer's choices, above TSAI's 31.25% line until step 350) and **late idle experts** (an expert gets zero tokens for hundreds of steps near the end) | dry run 2 (#869), [`dryrun2_report.md`](dryrun2_report.md) |
| What fixes the early collapse? | **A4b only:** routing sampled from the router probabilities plus the bias, for the first 200 steps. Highest 30.9% from step 25 on. Bias step size (A2, A2b), the warm-up (A3: identical to A2 for its first 200 steps, so it fails with A2) and the balancing loss (A5, A5b) do not | 6 screens + a run to 800, test log sections 3 and 6 |
| What fixes the late idle experts? | **The guard plus Sourav's row mask (A7).** A0: one expert at zero from step 945 to the end. A6 (#919's guard alone): three experts idle for 125 to 290 steps, one coming back only at the last logged step (1,220). A7: one expert for 125 steps, then back. With A4b too (A4b+A7): none | Kaggle, 1,221 steps, test log sections 7 and 8 |
| Does it cost loss? | Not tested yet: one seed each. Held-out bits per byte at step 1,221: A4b+A7 2.031, A0 2.032, A6 2.010, A7 1.959, so **A4b+A7 is level with A0 but 0.07 above A7 alone** (2.031 against 1.959); at step 600 A4b+A7 is 0.103 lower than A0 (2.194 against 2.297). A4b+A7's training loss over the last 20 steps is slightly higher (5.515 against 5.468). Dry run 2's evaluations moved by about 0.1, so these are early screens; the proposed protocol test decides. None of these numbers comes from a resumed run (see below) | sections 6 to 8 |
| Do the two fixes work together? | **Yes.** A4b+A7 never goes above 31.25% (highest 30.9%, step 255, the same as A4b alone) and has no idle expert at all | Kaggle, test log section 8 |
| Proposal | **Proposed solution, to be tested to TSAI's protocol: A4b+A7x**, with **A4b+A7 as the fallback**. In A4b+A7x the routers behave as in A4b+A7 (checks 1 and 2); the one difference is that A7 also freezes rare units' head rows, so A4b+A7x's loss is untested. A7x fits where A7 does not (memory, speed at the main-run size). Nothing goes into the main run untested | [the proposal](#the-proposal-and-the-test-to-tsais-protocol), [A7 and A7x](#a7-and-a7x-what-carries-over) |

---

## Two problems, two fixes

```mermaid
flowchart LR
    subgraph P1["Problem 1: early collapse (steps 0 to 350)"]
        direction TB
        a1["At step 0 the router's scores are near-random;<br/>top-2 picks the same few experts for every token"] --> a2["Those experts learn fastest,<br/>so they win even more often"]
        a2 --> a3["One expert takes 50% of a layer;<br/>the bias (0.001 per step) needs ~350 steps to undo it"]
    end
    subgraph P2["Problem 2: late idle experts (step 650 on)"]
        direction TB
        b1["An expert gets no tokens<br/>for a few steps"] --> b2["Its gradient is all zeros, but Muon still moves<br/>its router row on stale momentum"]
        b2 --> b3["Its router row drifts down,<br/>so it keeps losing: idle to the end"]
    end
    F1["A4b: for steps 0 to 200, sample the 2 experts<br/>from router probabilities + bias"] -. fixes .-> a1
    F2["A6 (#919): skip all-zero gradients<br/>A7: A6 + mask router rows with no signal"] -. fixes .-> b2
```

| Arm | File (`configs/arms/router_balance/`) | Change from dry run 2 | Targets |
|---|---|---|---|
| A0 | `base.yaml` | none (control) | |
| A4b | `sample_window_bias.yaml` | `moe.route_sample_steps: 200`, `moe.route_sample_bias: true` | problem 1 |
| A6 | `zero_guard.yaml` | `optim.skip_zero_grad: true` (#919, approved for main) | problem 2 |
| A7 | `guard_row_mask.yaml` | A6 plus `optim.mask_idle_rows: true` (Sourav Dhar, bb78dd5e) | problem 2 |
| **A4b+A7** | `sample_window_bias_guard_mask.yaml` | A4b's `model.moe` and A7's `optim`, nothing else (a test checks it) | both |
| A7x (Sourav Dhar) | `guard_row_mask_exact.yaml` | A7 without its threshold: exact zero rows, routers only (`gate_over_chosen`, `mask_idle_rows: exact`) | problem 2 |
| A4b+A7x (optional, not yet trained) | `sample_window_bias_guard_mask_exact.yaml` | A4b's `model.moe` and A7x | both, at main-run cost |

A7 already contains A6's guard, so no three-way arm is needed: A6 against A7 tells whether the row mask adds anything.

---

## Problem 1: the early collapse, and the six screens

Each screen ran dry run 2's setup on a Colab T4 and stopped at the first logged step (from step 25) where any layer's busiest expert passed 31.25%.

![Early-collapse screens](results/screens.svg)

- **Bias step size does not fix it.** 10 times (A2) or 3 times (A2b) dry run 2's step: still 47% to 50% at step 25; the larger step only moves the collapse from expert to expert.
- **The balancing loss does not fix it.** At 0.001 (A5) nothing changes; at 0.01 (A5b, the Switch Transformer value) 3 of 8 layers are still above the line at step 25.
- **The warm-up (A3) does not fix it either.** A3 uses the bias step 0.01 for the first 200 steps, then dry run 2's 0.001, so for its first 200 steps it is the same run as A2 (0.01 throughout), which fails at step 25. A CPU check confirms it: run for 6 steps with the same seed and data, A2 and A3 give the same expert load in every layer at every step and the same losses (test log section 9), so A2's screen (47.3% at step 25) is A3's too.
- **Sampled routing does, once the bias can push back.** A4 (sampling alone) keeps every layer at 10% to 17% for 40 steps, then one layer drifts up to 31.4% at step 75. A4b samples from the router probabilities **plus the bias**, so the bias corrects a drifting layer during the window.

## Over the run: the busiest expert per arm

![Busiest expert share per arm](results/busiest_share.svg)

A0, A6 and A7 collapse to 50% by step 35 to 40 and stay above the line until step 280 to 385 (A6 and A7 are not meant to change this). A4b stays at 10% to 21% while sampling is on; when it stops at step 200 the share jumps, peaks at 30.9% at step 255 (0.35 points under the line), then settles at 10% to 15%. **A4b+A7 follows the same path over the full run:** 30.9% at step 255 at most, then 10% to 14% to the end, the lowest late line of all the arms.

## Problem 2: the late idle experts

![Idle experts per arm](results/idle_experts.svg)

- By step 800 (Colab) the control had none, so the 800-step runs could not judge A6 or A7.
- Over the full 1,221 steps (Kaggle) the problem appears: **in A0, layer 7, expert 10 gets no tokens from step 945 to the end**, through the whole learning-rate decay.
- **In A7, layer 8, expert 3 is idle for 125 steps and then comes back.** This is what the guard and mask are for: with no gradient, the optimizer keeps moving an idle expert's router row on stale momentum; A7 stops that, so the expert can win tokens again. (Precisely: the router is on Muon (since #736) and weight decay is 0 in dry run 2's settings, so it is Muon's momentum that moves an idle row: it shrinks by 0.95 a step, and Newton-Schulz scales a small router row back up to a sizeable step (Sourav Dhar, a7x/ evidence).)
- **A6 (#919's guard alone) over the full run: three idle experts,** for 290, 125 and 245 steps (layer 3, expert 9; layer 4, expert 6; layer 7, expert 15). All come back, but layer 7, expert 15 only at step 1,220, the last logged step, after 245 steps at zero through most of the decay. So the guard alone does not stop experts going idle; with the row mask (A7) there is one, for 125 steps.
- **A4b+A7: no idle expert at all** (no expert at zero for 50 steps in a row from step 300).

## Evenness per layer over time

TSAI asked for "the evenness percentage per layer over time". Evenness of a layer = the even share (6.25%) / its busiest expert's share: 100% is perfectly even; one expert at 5 times the even share (TSAI's fail line) is 20%.

![Evenness per layer, every arm](results/evenness_per_layer.svg)

- **A0, A6 and A7** fail (red) in every layer during the early collapse, from step 25 to between step 200 and 385, then stay above 20%.
- **A4b and A4b+A7 never fail in any layer.** The lowest layer evenness from step 25 is 20.2% (A4b, layer 5, step 255, just after sampling stops).
- Per layer: the lowest evenness, the logged steps below 20%, and the mean over the last 200 steps are in [`results/results.md`](results/results.md).

## Loss

![Held-out bits per byte](results/heldout_bpb.svg)

Not tested yet; one seed each. At step 600, A4b and A4b+A7 are about 0.1 lower than A0 (2.187 and 2.194 against 2.297). At the end, A7 is 0.073 lower (1.959 against 2.032), A6 0.022 lower (2.010), and A4b+A7 level with A0 (2.031) but **0.07 above A7 alone** (2.031 against 1.959): on this seed the mask alone ends lowest, and adding A4b's window gives that back. A4b+A7's training loss over the last 20 steps is 0.047 higher than A0's (5.515 against 5.468). One seed each, and dry run 2's held-out score moved by about 0.1 between evaluations, so these are early screens, not results, and the proposal stays to be tested.

**Which numbers come from resumed runs.** Two Colab runs to step 800 (section 6), A0 and A6, were stopped and resumed with `--resume-allow-change` across code fixes (test log section 5 checks that such a resume gives the same losses as a straight run). Their step-600 and step-800 numbers are marked in the test log. Every other run, including all four Kaggle runs to 1,221 steps behind the tables above, ran straight from step 0. Since TSAI's review (30 Nov) the switch accepts a changed code identity only; the tensors load with Team 7's strict key, shape and dtype check (`test_resume_allow_change_keeps_the_tensor_load_strict`).

**Switches off = main.** With every switch this PR adds left at its default, the trainer gives main's exact losses and final weights, bit for bit, over 4 Muon steps of the small test MoE (`tests/test_router_switches_off.py`, against main's values in `tests/data/switches_off_main.json`, made by `lab5/router_balance/switches_off_check.py` on main's harness). Turning one switch on changes the weights (the same test).

## A7 and A7x: what carries over

Sourav Dhar's A7x is A7 without the threshold: **A7** holds a row of any Muon matrix (weights and momentum unchanged) when its gradient is at most 1e-6 of its matrix's largest row; **A7x** computes the gates over the chosen experts only, so an expert no token chose gets an exactly-zero router row, and holds only those rows, in the routers only. Two checks, no new GPU run (30 Nov):

| Check | What | Result |
|---|---|---|
| 1. How often could A7's threshold act on a live router row? | Experts with 1 or 2 tokens in a step, from the Kaggle runs' expert load (`kaggle-1221/low_load_counts.py`, output `.txt`) | **A4b+A7: 7 of 31,232 logged expert-steps** (all between steps 210 and 345). A7 alone: 347 (1.1%). With A4b's window the routers almost never have a near-idle expert |
| 2. Where do the two masks differ? | Dry run 2's model on CPU (fp32, 8 rows of 256, seed 1234, 60 steps), both arms of each pair, every row each mask held at every step (`kaggle-1221/a7_a7x_shadow.py`, report `a7_a7x_shadow_report.json`) | below |

| Check 2 | A7 against A7x | **A4b+A7 against A4b+A7x** |
|---|---|---|
| Router rows of experts with no token | Both hold every one. A7 also froze 1 live row (an expert with 1 token). In A7x a live 1-token row came to 3e-06 of the largest, within 3 times of A7's line | No expert without a token in 60 steps (A4b's window): **the router masks never differ**. Closest live row: 0.019 of the largest (120 tokens) |
| The KAS head's `tok_u` (131,072 rows, one per unit) | A7 holds 17,246 rows per step (126,983 at some step); A7x none | A7 holds 16,506 rows per step; A7x none |
| Other matrices | A7 holds a few expert-matrix rows (tiny gradients) | None |
| Training loss, absolute gap | largest 0.105, mean of the last 10 steps 0.036 | largest 0.016, mean of the last 10 steps 0.007 |

**What it means.** In the proposed combination the routers behave the same with A7 or A7x, so A4b+A7's balance result is expected to carry over to A4b+A7x. The one difference is outside the router: A7 also freezes the head rows of units that are rare in a step, A7x does not. So A4b+A7x's **loss** is not shown by A4b+A7's runs; the gap here is small (about 0.01 after 60 steps), and part of it is ordinary rounding divergence between two runs, which was not measured separately. A7's lower held-out bits per byte (1.959 against A0's 2.032, one seed) may partly come from that head freezing; that is a hypothesis, not shown. Hence the protocol test runs both.

**Why A7x is the proposal:** A7 runs out of memory for one A1-like layer of experts on a 22 GiB L4 and costs about 19% more per Muon step at dry run 2's shapes (Sourav Dhar's measurements, `a7x/`); its 1e-6 line came within 2 to 3 times of a live 1-token router row (his runs and check 2), so a larger batch could freeze an expert in use. A7x costs what #919's guard costs.

## All the numbers

[`results/results.md`](results/results.md), generated with the charts. Every run's metrics are in `jobs/evidence/2026-11-29-router-balance/`, and the test log there ([`test-log.md`](../../jobs/evidence/2026-11-29-router-balance/test-log.md)) has the setup, the commit and the notebook for each.

| Section | Runs | Where |
|---|---|---|
| 1 | Sizing on a Colab T4: reproduces dry run 2's step 0 (held-out 2.1607) and its collapse | Colab |
| 3 | 6 early-collapse screens (A2, A4, A5, A2b, A4b, A5b) | Colab, `screen1/`, `screen2/` |
| 6 | A0, A4b, A6, A7 to step 800 | Colab, `colab-800/` |
| 7 | A0, A7 to 1,221 | Kaggle (two T4s), `kaggle-1221/` |
| 8 | A6, A4b+A7 to 1,221 | Kaggle (two T4s), `kaggle-1221/` |

---

## The proposal, and the test to TSAI's protocol

**The proposal:** A4b+A7x, proposed solution, to be tested to TSAI's protocol; A4b+A7 the fallback if the test shows a difference. Why A7x and what carries over from A4b+A7: [A7 and A7x](#a7-and-a7x-what-carries-over).

**Proposed test to TSAI's protocol (not requested).** A model of 49M to 100M parameters that keeps 16 routed experts, top-2 (for example dry run 2's design with fewer layers; the exact size to be worked out), 100M real tokens per run, seeds 1234 and 1235, one change at a time: **A0, A4b+A7x and A4b+A7** (6 runs). Expert load every step for the first 400 steps (TSAI's suggestion: is 30.9% at step 255 the true peak?); held-out bits per byte on the same bytes, real tokens per second and peak memory; the pass rule below. About 12 GPU hours per run on the team GPU (dry run 2's speed), so about 72 GPU hours, and each run would need chained queue requests of 60 minutes or less with resumes. No job file: TSAI does not fund runs of this size (05 Architecture, 30 Nov) and tests what matters on its own proxy runs; the setup is here for that.

**The rule written before the last run (R22), kept for the record:**

| If R22 shows | Candidate | Team-GPU confirmation then planned (since not requested) |
|---|---|---|
| A4b+A7 stays under 31.25% from step 25, and no expert stays at zero to the end | **A4b+A7** | A0 and A4b+A7, seeds 1234 and 1235: 4 runs, about 5.5 hours |
| As above, and A6 also brings its idle experts back (no expert at zero to the end) | **A4b + #919's guard** (main already has #919; the row mask adds nothing here) | the same, with A4b + A6 (one new arm file) |
| A4b+A7 crosses the line after sampling stops | A4b+A7 with a longer window (300 steps), screened first | A0 and the longer window |
| An expert stays at zero to the end in A4b+A7 | A4b for the collapse; the idle experts stay open, reported with the evidence | A0, A4b+A7, A6 |

**Applied to the result (29 Nov):** row 1 is met: A4b+A7 never crossed the line and had no idle expert. Row 2, read literally, is also met, since all three of A6's idle experts came back; but one came back only at step 1,220, the last logged step, after 245 steps at zero, which is effectively idle to the end, and A6 had three idle experts against A7's one. So the screens' candidate was **A4b+A7** (row 1). **A4b+A7x was the optional pair** (`sample_window_bias_guard_mask_exact.yaml`): after R22, Sourav Dhar showed that A7's threshold can come close to a live low-load expert at a larger batch and that A7 costs about 19% more per Muon step and memory at A1's size, and contributed A7x, the exact mask on the routers only, at the guard's cost (merged 29 Nov). A6's result already shows a mask is needed. Decided with the user, 29 Nov (D16); on 30 Nov, after TSAI's re-review and the two checks above, A4b+A7x became the proposal and A4b+A7 the fallback (D18).

**Why not straight into the main run:** every result here is an early screen (one seed, fp32 on T4s, below TSAI's protocol), and the main run trains in bf16, larger and longer. The team-GPU confirmation once planned (`jobs/2026-11-30-router-balance-confirm.md`) is **not requested**: a GPU request may be at most 60 minutes (each run is about 80), and its length is below TSAI's protocol, so it would not back the proposal either.

**Pass rule** (for the protocol test; unchanged from the plan): in every layer the busiest expert stays under 31.25% at every logged step from step 25; no expert at zero for 50+ steps in a row to the end of the run; held-out bits per byte no worse than A0 by more than the seed spread; real tokens per second within 5% of A0. (The plan's "no expert at zero after step 200" is read as "for 50 steps or more": a single logged step at zero happens in every arm and recovers.)

**After growth (TSAI's "window ... after growth"):** the same switch starts a sampling window at a growth step (`model.start_route_sampling(steps, from_step)`) and survives a resume (3f741ca6, CPU). Udit Singhania's growth study (#897) uses this window in all four of its post-growth arms ("#892 probability-plus-bias"); his earlier screen without it reached 8 times the even share with up to 14 zero-token experts. His matched protected against unprotected comparison is pending GPU time, so the window's effect after growth is not shown yet.

---

## What these runs cannot tell

- **Scale and precision.** Dry run 2's model (176.4M parameters, 16 routed experts, top-2) in fp32 on T4s, one seed, 1,221 steps (about 8.4M real tokens), one English training shard. The main run is larger, longer, in bf16 and on mixed data.
- **Why one particular expert goes idle.** The runs show which fix lets it come back, not what made it lose its tokens (R10, a CPU test of that, is low priority).
- **A4b+A7x's loss.** The routers behave as in A4b+A7, but A7x does not freeze rare units' head rows; only a run of A4b+A7x shows its loss.
- **The 31.25% line is TSAI's;** TSAI's balanced reference (router on Muon, 24 Nov) was 7.3% to 9.0%. After step 400 every arm here sits at 10% to 17%.

## Reproduce

From the repository root:

```
python teams/05-architecture/lab5/router_balance/charts.py
python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/colab-800/summarize.py
python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/summarize.py
python -m pytest -q teams/05-architecture/tests/test_router_balance_arms.py
```

Dry run 2's own figures: `python teams/05-architecture/harness/run_report.py teams/05-architecture/results/dryrun2-1234/metrics.jsonl --charts teams/05-architecture/lab5/router_balance/dryrun2_charts` (output in [`dryrun2_charts/`](dryrun2_charts/) and [`dryrun2_report.md`](dryrun2_report.md)).

<details>
<summary><b>How balancing works in the model, and the switches added</b></summary>

- **Today (`harness/week2/model.py`, `MoE`):** the router's softmax picks the top 2 of 16 experts. A per-expert `router_bias` is added to the scores **only to choose** experts; the gate values stay the unbiased softmax. After each step `bias += gamma * sign(mean_load - load)`, with gamma 0.001. Expert load counts real (non-padding) tokens only.
- **A4b's window:** for `route_sample_steps` steps the 2 experts are drawn without replacement in proportion to the router probabilities plus the bias (`route_sample_bias: true`; a negative sum gets a tiny weight); gates stay the router probabilities; the bias keeps updating from the load.
- **A6's guard:** an all-zero dense gradient is treated like a missing one, so an idle expert keeps its weights and momentum (#919; #875 found the problem).
- **A7's mask:** also rows with no gradient signal (an idle expert's router row) keep their values and momentum, so stale momentum cannot move them (weight decay is 0 in these settings).
- **A7x (Sourav Dhar, merged 29 Nov):** the same idea without A7's threshold. `model.moe.gate_over_chosen` computes the gates over the chosen experts only (the same value), so an expert no token chose gets an exactly zero router gradient; `optim.mask_idle_rows: exact` then freezes only rows that are exactly zero, and only in the routers (#919's guard covers the experts' own matrices). Why: A7 counts a row as idle below 1e-6 of the largest row, and a live expert with one token came within 2 times of that line, so a larger batch could freeze a used expert; A7 also masks every matrix, about 19% slower per Muon step than #919's guard and out of memory for one A1-like layer on a 22 GiB L4, while A7x costs the same as the guard. Evidence: `jobs/evidence/2026-11-29-router-balance/a7x/`. Not yet trained at full length.
- **All switches are off by default,** so every other arm, and main, is unchanged.

</details>

<details>
<summary><b>The original plan (28 Nov) and dry run 2's numbers</b></summary>

Dry run 2 (#869), from `run_report.py`: at step 50 one expert takes 50.0% of a layer's choices and all 8 layers have an expert at zero; the worst layer stays above 31.25% at every recorded step to 300 and first gets under it at step 350 (31.1%); at step 1,200 the busiest expert takes 8.7% to 15.5%, and layers 3 and 7 (counted from 0) each have an expert at zero (layer 7, expert 13 from step 750 to 1,200).

| Step | Worst layer's busiest share | Layers with an expert at zero |
|---:|---:|---:|
| 50 | 50.0% | 8 |
| 100 | 47.7% | 5 |
| 200 | 41.3% | 1 |
| 300 | 38.3% | 0 |
| 350 | 31.1% | 0 |
| 400 | 17.8% | 0 |
| 1,200 | 15.5% | 2 |

The plan was eight arms (A0 to A7) on the team GPU at 2 seeds (`jobs/2026-11-29-router-balance.md`). The Colab and Kaggle runs replaced that: they ruled out A1, A2, A3 and A5 cheaply, found A4b, and showed that the idle experts appear only over the full schedule. So the team-GPU request is now a short confirmation of the winner.

</details>
