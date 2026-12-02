# A8: the router on AdamW, beside A7x (Team 5, follow-up to #892)

**Status, 2 Dec: two seeds; results [below](#results-two-seeds-early-screen).** **A8 is not proposed**: it balances worst at both seeds (15 and 18 dead experts; one layer near 50% most of the time), and its bpb lead does not hold (seed 1235: 2.067 against A4b+A7's 2.064). **A4b+A7 is the best of the three arms** and is proposed as the router fix (early screen, to be tested to TSAI's protocol): side by side at seed 1235 it beats A4b+A7x on bpb (2.064 against 2.126) and on the router gate, and it leads A4b+A7x at seed 1234 too. Two caveats: on current code it does not fully pass the router gate (over 31.25% until step 450, 5 dead experts at seed 1235), and A7 costs more than A7x at the main-run size. Which arm goes forward is TSAI's call ([recommendation](#recommendation)).

TSAI's ask (05 Architecture, 30 Nov), relaxing ruling 3 (28 Nov) for one ablation:

> add arm A8, the router on AdamW (an explicit flag, default unchanged), beside A7x, with the same seed, data and steps. Report for both arms: router drift (std of logit change per step), the busiest expert share per layer, max/mean load, dead experts, early collapse (first 200 steps), and val bpb. If A8 balances better at equal bpb, propose it as the default in a PR, with the numbers.

Udit Singhania agreed that Team 5 takes it (same thread) and will review the optimizer-state and growth-resume interaction.

## The two arms

| Arm | Router optimizer | Early collapse fix | Late idle-expert fix | File (`configs/arms/router_balance/`) |
|---|---|---|---|---|
| **A4b+A7x** (#892's proposal) | Muon (today's default) | A4b: routing sampled for the first 200 steps | #919's guard + A7x's exact zero router-row mask | `sample_window_bias_guard_mask_exact.yaml` (exists, never trained) |
| **A4b+A8** | **AdamW** (the new flag) | A4b, the same | #919's guard; no A7x (see below) | `sample_window_bias_router_adamw.yaml` (new) |

**Why A8 drops A7x.** A7x masks the routers' rows inside Muon's update; with the router on AdamW, Muon never sees the router, so A7x has nothing to act on. The config already refuses the pair (`mask_idle_rows exact needs the router on Muon`). So the comparison is the two ways of keeping the router steady: Muon with A7x's mask, or AdamW. #919's guard stays in both, because it covers the experts' own matrices.

**Same seed, data and steps:** #892's setup: dry run 2's model, 1,221 steps, seed 1234, the T3 training file, fp32 on Kaggle T4s, the two arms side by side. An early screen, like #892's.

## Code changes

1. **The flag.** Today `optim.router_on_muon: false` is refused in Muon runs (ruling 3). Allow it only with an explicit `optim.router_adamw_ablation: true` (default off, so the default and the refusal stay as they are). The router matrices then join the AdamW group at AdamW's learning rate.
2. **The router-drift log.** Every logged step, per layer: the standard deviation of the change in router logits from the previous step, on that step's tokens: `std(x · (W_t − W_{t−1})ᵀ)`. It needs only the previous step's router weights (experts &times; width per layer), not a second forward pass.
3. **Optimizer state and resume** (@udisinghania's point). The router's state then lives in AdamW's group. An A8 run saves and resumes like any run. A resume that would move the router between Muon and AdamW is **refused before the restore**, with a clear message ("The checkpoint has the router on muon; this run puts it on adamw ... start a fresh run"): the trainer reads which optimizer held the router from the checkpoint manifest's keys (`optim.state.<router>.buf` for Muon, `exp_avg` for AdamW). Growth (#897) resumes from a checkpoint, so it is covered by the same check.
4. **Tests** for all three, on CPU.

## What is built (30 Nov)

| Part | Where |
|---|---|
| The flag | `optim.router_adamw_ablation` (`harness/week2/optim.py`: `router_on_adamw`, `uses_muon(..., ablation=True)`; `config.py` checks: Muon only, not with `router_on_muon: true`, not with `mask_idle_rows: exact`). The manifest's optimizer record says `router_adamw_ablation` and the grouping `all_2d_muon_except_routers_0d_1d_and_routers_adamw` |
| The arm | `configs/arms/router_balance/sample_window_bias_router_adamw.yaml`: A4b+A7x's file with the flag and without A7x's mask (a test checks those are the only differences) |
| Router drift | `--router-drift-every N`: per layer, std of x &middot; (W<sub>after</sub> &minus; W<sub>before</sub>) over up to 4,096 of the step's router inputs (`LanguageModel.start_router_drift`, `finish_router_drift`); logged as `train/router_drift` |
| Resume check | `saved_router_optimizer` (`optim.py`) and the check before Team 7's restore (`train_week2.py`) |
| Tests | `tests/test_router_adamw.py`, 7: the flag moves only the routers; the default and ruling 3 unchanged; the config checks; drift equals std(x &middot; &Delta;W) and nothing is kept unless asked; which optimizer held the routers; the state differs by optimizer. Team 5 suite: 428 passed, 12 skipped, 0 failed |
| End to end, CPU | A4b+A7x 3 steps with the drift log (8 layers each step); its checkpoint resumed as A8: refused, exit 78, with the message; a fresh A8 run trains (176.19M on Muon, 0.21M on AdamW) |
| Kaggle notebook | `a8_router_adamw_kaggle.ipynb` (builder `make_a8_kaggle.py`, in the team's working folder): both arms side by side, 1,221 steps, load and drift every 5 steps; prints TSAI's six measures |

## What is reported for both arms

| Measure (TSAI's list) | How |
|---|---|
| Router drift | The new log, per layer, over time and its mean after step 200 |
| Busiest expert share per layer | Expert load every step for the first 400 steps, then every 25 (as #892) |
| Max/mean load | From the same log |
| Dead experts | Experts at zero load for 50 or more steps in a row after step 300 (#892's rule) |
| Early collapse | Steps 1 to 200: any layer above TSAI's 31.25% line |
| Val bpb | Held-out every 300 steps and at the end, at the same window |

**Decision rule:** A8 balances better if it has no early collapse and no dead experts, a lower busiest-expert share and lower router drift, at held-out bpb within one seed's wobble of A4b+A7x. Then a PR proposing A8 as the default, with the numbers, still labelled an early screen, proposed, to be tested to TSAI's protocol. If not, the result is reported and the default stays.

## Results (two seeds, early screen)

Kaggle, GPU T4 &times;2, dry run 2's model and recipe in fp32, 1,221 steps, branch `g5-lab5-router-adamw`.

- **Seed 1234** (1 Dec, commit `0c23d914`): A4b+A7x and A4b+A8 side by side. [#892](https://github.com/theschoolofai/era-v5-lab/pull/892)'s A4b+A7 run (29 Nov, same setup and seed) is shown **for reference only: it is a separate, earlier run**.
- **Seed 1235** (2 Dec, commit `484ce503`): **A4b+A7, A4b+A7x and A4b+A8 trained side by side in one session**, after TSAI's review ("Add a second seed") and the lead's point that A4b+A7 had not been trained beside the others.

All numbers come from [`measures.py`](../../jobs/evidence/2026-12-01-router-adamw/measures.py), with the same rules for every run (evidence: [`2026-12-01-router-adamw/`](../../jobs/evidence/2026-12-01-router-adamw/), [`2026-12-02-router-adamw-seed1235/`](../../jobs/evidence/2026-12-02-router-adamw-seed1235/)). Layers 1 to 8; 16 experts, top-2, so 50% is the most one expert can take.

**Seed 1234**

| Measure | A4b+A7 (#892, separate run) | A4b+A7x | A4b+A8 |
|---|---|---|---|
| Router drift, to step 200 / after | - / - | 0.0229 / 0.0194 | 0.0563 / 0.0284 |
| Busiest share per layer after step 200, average (%) | 8.7, 9.7, 9.6, 9.9, 12.1, 11.2, 10.5, 12.2 | 8.4, 10.9, 11.7, 14.0, 15.1, 23.1, 21.3, 24.4 | 9.2, 13.2, 15.8, 19.1, 24.3, 32.0, 43.6, 49.6 |
| Busiest share per layer after step 200, highest (%) | 18.0, 17.6, 20.3, 19.3, 30.9, 24.4, 24.4, 29.6 | 14.7, 20.6, 29.2, 26.1, 36.5, 50.0, 42.9, 46.5 | 15.9, 28.2, 43.0, 50.0, 50.0, 50.0, 50.0, 50.0 |
| Max/mean load after step 200, average | 1.68 | 2.58 | 4.13 |
| Load checks after step 200 with a layer at 50% | 0 of 204 | 7 of 204 | 194 of 204 |
| Dead experts from step 300 | 0 | 9 | 15 |
| Experts at zero at the last check | 0 | 0 | 11 |
| Early collapse: checks to step 200 over 31.25% | 0 | 0 | 0 |
| Router gate: highest share from step 25 (%); last check over the line | 30.9; - | 50.0; 510 | 50.0; 1220 |
| Held-out bpb at 600 / 1,200 / 1,221 | 2.1937 / 2.0398 / 2.031 | 2.3767 / 2.0864 / 2.0799 | 2.3663 / 2.0194 / 2.0169 |
| Held-out bpb at 1,221: English / code / Indic mean | 1.78 / 3.517 / 1.906 | 1.791 / 3.518 / 1.97 | 1.782 / 3.406 / 1.901 |

**Seed 1235 (side by side)**

| Measure | A4b+A7 | A4b+A7x | A4b+A8 |
|---|---|---|---|
| Router drift, to step 200 / after | 0.0226 / 0.0194 | 0.023 / 0.0193 | 0.0569 / 0.0305 |
| Busiest share per layer after step 200, average (%) | 8.3, 9.2, 12.5, 16.4, 18.1, 15.3, 19.8, 21.5 | 8.4, 9.8, 12.1, 15.9, 16.2, 15.5, 18.6, 37.9 | 8.6, 12.6, 19.0, 25.6, 25.3, 30.9, 48.6, 42.1 |
| Busiest share per layer after step 200, highest (%) | 14.0, 20.1, 27.8, 47.6, 41.9, 36.6, 46.9, 42.1 | 12.8, 24.2, 33.8, 48.3, 24.9, 26.3, 45.1, 48.8 | 15.4, 41.4, 50.0, 50.0, 49.8, 49.5, 50.0, 49.8 |
| Max/mean load after step 200, average | 2.42 | 2.69 | 4.26 |
| Load checks after step 200 with a layer at 50% | 0 of 204 | 0 of 204 | 149 of 204 |
| Dead experts from step 300 | 5 | 4 | 18 |
| Experts at zero at the last check | 0 | 1 | 8 |
| Early collapse: checks to step 200 over 31.25% | 0 | 0 | 0 |
| Router gate: highest share from step 25 (%); last check over the line | 47.6; 450 | 48.8; 1220 | 50.0; 1220 |
| Held-out bpb at 600 / 1,200 / 1,221 | 2.3651 / 2.0672 / 2.0643 | 2.3646 / 2.1293 / 2.1259 | 2.3738 / 2.0677 / 2.0665 |
| Held-out bpb at 1,221: English / code / Indic mean | 1.783 / 3.468 / 1.957 | 1.785 / 3.483 / 2.037 | 1.791 / 3.505 / 1.953 |

### The router gate, layer by layer

How often each arm is over TSAI's 31.25% line: 240 load checks per run (every 5 steps, from step 25 to 1,221), 8 layers each. A check counts as over when any layer is over. A4b samples routes for steps 0 to 200, so no arm crosses before step 205.

---

**A4b+A7: guard + row mask (recommended)**

| Seed | Run | Checks over 31.25% (of 240) | Layer-checks over (of 1,920) | Steps 201-450 | 451-800 | 801-1,221 | Last over |
|---|---|---|---|---|---|---|---|
| 1234 | #892's 29 Nov run | 0 | 0 | 0/50 | 0/70 | 0/84 | never (peak 30.9%) |
| 1235 | side by side | **48** | 95 | 48/50 | **0/70** | **0/84** | **450** |

---

**A4b+A7x: guard + exact mask (#892's proposal)**

| Seed | Run | Checks over 31.25% (of 240) | Layer-checks over (of 1,920) | Steps 201-450 | 451-800 | 801-1,221 | Last over |
|---|---|---|---|---|---|---|---|
| 1234 | this PR, 1 Dec | 62 | 157 | 50/50 | 12/70 | 0/84 | 510 |
| 1235 | side by side | 172 | 234 | 50/50 | 65/70 | 57/84 | 1,220 |

---

**A4b+A8: router on AdamW (not proposed)**

| Seed | Run | Checks over 31.25% (of 240) | Layer-checks over (of 1,920) | Steps 201-450 | 451-800 | 801-1,221 | Last over |
|---|---|---|---|---|---|---|---|
| 1234 | this PR, 1 Dec | 204 | 601 | 50/50 | 70/70 | 84/84 | 1,220 |
| 1235 | side by side | 204 | 700 | 50/50 | 70/70 | 84/84 | 1,220 |

---

![The router gate per layer, per arm and seed: red where a layer's busiest expert is over 31.25%](results/router_gate_heatmap.svg)

**Read:** every arm spikes when A4b's sampling stops at step 200. **A4b+A7 is the only arm that comes back under the line and stays there, at both seeds**: at seed 1235 its 48 checks over are one burst from step 205 to 450 (layers 4 to 8; peak 47.6% in layer 4 at step 230), then none in the last 154 checks. A4b+A7x recovers at seed 1234 (by step 510) but not at seed 1235, where layer 8 stays over to the end. A8 is over in every check after step 200 at both seeds. Made by [`charts.py`](charts.py) from the same metrics files as `measures.py`.

### What the two seeds show

- **A8 (router on AdamW) balances worst at both seeds.** 15 and 18 dead experts; a layer at 50% in 194 and 149 of 204 load checks after step 200; router drift about 2.5&times; A4b+A7x's to step 200. Its bpb lead at seed 1234 (0.063 below A4b+A7x, 0.014 below #892's A4b+A7) **does not hold** at seed 1235, where A8 and A4b+A7 are level (2.067 and 2.064). **By the [decision rule](#what-is-reported-for-both-arms), A8 is not proposed.**
- **A4b+A7 beats A4b+A7x.** Side by side at seed 1235: bpb 2.064 against 2.126 (0.062, past the 0.03 to 0.06 one-seed spread), and A4b+A7x stays over 31.25% to the end (layer 8 averages 38% after step 200) while A4b+A7 is under the line from step 450. Dead experts are level (5 and 4). At seed 1234 the same direction (2.031 against 2.080), though that A4b+A7 run is the separate one. The known difference is the one #892 flagged as untested: A7 also freezes the head rows of units that are rare in a step; A7x does not.
- **A4b+A7 does not reproduce #892's clean run.** #892's A4b+A7 (29 Nov) never crossed the line, had 0 dead experts and reached 2.031. At seed 1235 on current code it crosses until step 450, has 5 dead experts and reaches 2.064. Every run on current code, at both seeds, is near 2.37 bpb at step 600, against 2.19 for #892's run, which points at a change in the code since 29 Nov rather than the seed alone. Not separated here; A4b+A7 at seed 1234 on current code (one GPU, about 3.3 hours) would separate it.

### Recommendation

**A4b+A7 is the best of the three arms tested, and is proposed as the router fix**: early screen, two seeds, proposed, to be tested to TSAI's protocol. Which arm goes forward is TSAI's call.

| | |
|---|---|
| Why | The only arm that is never worst on any measure: level with A8 on bpb at seed 1235 with far better balance; better than A4b+A7x on bpb at both seeds and on the router gate side by side; the fewest dead experts across both seeds (5 in all, against 13 for A4b+A7x and 33 for A8), not zero |
| Caveat 1 | On current code it **does not fully pass the router gate**: over 31.25% until step 450 (48 of 240 checks, all in one burst from step 205 to 450, then none) and 5 dead experts at seed 1235. "The best of the three", not "balance solved" |
| Caveat 2 | **Cost at the main-run size**: A7 costs about 19% more per Muon step, and more memory, at A1's size ([#892](https://github.com/theschoolofai/era-v5-lab/pull/892)), which is why #892 preferred A7x |
| Not proposed | A8 (balances worst at both seeds); A4b+A7x (worse bpb at both seeds; over the line to the end at seed 1235) |
| Changes | [#892](https://github.com/theschoolofai/era-v5-lab/pull/892)'s proposal was A4b+A7x with A4b+A7 as the fallback; this proposes A4b+A7. #892's README carries a dated note |

## What it answers, and what it does not

- **Answers (early screen, one seed):** whether the router on AdamW balances better than Muon with A7x on #892's setup, and at what loss.
- **Does not answer:** whether it holds at TSAI's protocol (49M to 100M, 100M to 500M tokens, 2 seeds), or at the main-run size. TSAI tests those on its proxy runs.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan (draft PR) | Mon 30 Nov |
| 2 | The flag, the drift log, the resume checks, tests | Tue 1 Dec |
| 3 | The two arms on Kaggle; the second seed with A4b+A7 beside them (TSAI's review) | Done: seed 1234 Tue 1 Dec, seed 1235 Wed 2 Dec (Kaggle, GPU T4 &times;2) |
| 4 | Results here; the PR ready; a default PR only if A8 wins | Done, Wed 2 Dec: both seeds above; A8 not proposed, so no default PR; A4b+A7 recommended |
