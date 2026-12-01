# A8: the router on AdamW, beside A7x (Team 5, follow-up to #892)

**Status, 1 Dec: ran on Kaggle; results [below](#results-1-dec-early-screen).** A8 is **not proposed**: it balances worse than A4b+A7x (its last two layers collapse onto one expert), although its held-out bpb is 0.063 lower. The same run trained [#892](https://github.com/theschoolofai/era-v5-lab/pull/892)'s proposal, A4b+A7x, for the first time, and it did worse than #892's A4b+A7 on the router gate, dead experts and bpb. So **the proposal moves to A4b+A7**, #892's named fallback ([what changes](#what-changes-for-892s-proposal)). One seed: an early screen.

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

## Results (1 Dec, early screen)

Kaggle, GPU T4 &times;2, one arm per GPU, seed 1234, 1,221 steps, commit `0c23d914`. [#892](https://github.com/theschoolofai/era-v5-lab/pull/892)'s A4b+A7 run (Kaggle, 29 Nov, same setup and seed) is added for reference. All measured with the same rules by [`measures.py`](../../jobs/evidence/2026-12-01-router-adamw/measures.py) (evidence: [`jobs/evidence/2026-12-01-router-adamw/`](../../jobs/evidence/2026-12-01-router-adamw/)). Layers 1 to 8; 16 experts, top-2, so 50% is the most one expert can take.

| Measure | A4b+A7 ([#892](https://github.com/theschoolofai/era-v5-lab/pull/892)) | A4b+A7x | A4b+A8 |
|---|---|---|---|
| Router drift, to step 200 / after | not logged | 0.0229 / 0.0194 | 0.0563 / 0.0284 |
| Busiest share per layer after step 200, average (%) | 8.7, 9.7, 9.6, 9.9, 12.1, 11.2, 10.5, 12.2 | 8.4, 10.9, 11.7, 14.0, 15.1, 23.1, 21.3, 24.4 | 9.2, 13.2, 15.8, 19.1, 24.3, 32.0, 43.6, 49.6 |
| Busiest share per layer after step 200, highest (%) | 18.0, 17.6, 20.3, 19.3, 30.9, 24.4, 24.4, 29.6 | 14.7, 20.6, 29.2, 26.1, 36.5, 50.0, 42.9, 46.5 | 15.9, 28.2, 43.0, 50.0, 50.0, 50.0, 50.0, 50.0 |
| Max/mean load after step 200, average | 1.68 | 2.58 | 4.13 |
| Load checks after step 200 with a layer at 50% | 0 of 204 | 7 of 204 | 194 of 204 |
| Dead experts from step 300 (zero load 50+ steps in a row) | 0 | 9 | 15 |
| Experts at zero at the last check (step 1,220) | 0 | 0 | 11 |
| Early collapse: load checks to step 200 over 31.25% | 0 | 0 | 0 |
| Router gate ([#892](https://github.com/theschoolofai/era-v5-lab/pull/892)): highest share from step 25; last check over 31.25% | 30.9%; none | 50.0%; step 510 | 50.0%; step 1,220 |
| Held-out bpb at 600 / 1,200 / 1,221 | 2.194 / 2.040 / **2.031** | 2.377 / 2.086 / 2.080 | 2.366 / 2.019 / **2.017** |
| Held-out bpb at 1,221: English / code / Indic mean | 1.780 / 3.517 / 1.906 | 1.791 / 3.518 / 1.970 | 1.782 / 3.406 / 1.901 |

**A8 against A4b+A7x (TSAI's question).** A8 is worse on every balance measure except early collapse (0 for both): its router drifts about twice as much, layers 7 and 8 collapse after step 400 (layer 8 at 50% in almost every check, 8 of its 16 experts at zero at the end), max/mean 4.1 against 2.6, 15 dead experts against 9. Its held-out bpb is 0.063 lower, in all three groups, just past the 0.03 to 0.06 one-seed spread of our screens. **By the [decision rule](#what-is-reported-for-both-arms) fixed before the results**, A8 is not proposed: it has dead experts, a higher busiest-expert share and higher drift than A4b+A7x. (It would also fail a looser rule: no worse on every balance measure and better on one.) The bpb gap is reported as a lead for a second seed: a layer collapsed onto one expert behaves like a dense block, which may explain part of it at this size and would not carry to a large MoE.

### What changes for #892's proposal

[#892](https://github.com/theschoolofai/era-v5-lab/pull/892) proposed A4b+A7x, with A4b+A7 as the fallback, from A4b+A7's run and two checks that the routers behave the same under A7 and A7x; A4b+A7x's loss was listed as untested. This is its first training run. Against A4b+A7 (same setup and seed, 29 Nov):

- **It fails the router gate** that A4b+A7 passes: over the 31.25% line until step 510 (up to 50% in layer 6), against never (highest 30.9%).
- **9 dead experts from step 300**, against 0.
- **Held-out bpb 2.080 against 2.031.**

The two runs are identical at step 1 (same loss and gradient norm) and split from step 2. The known difference is the one #892 flagged: A7 also freezes the head rows of units that are rare in a step, A7x does not. (A7x's `gate_over_chosen` gives the same gates as A7's normalised probabilities, so it is not expected to cause this.) Which part causes the gap is not shown by one seed each.

**So the proposal moves to A4b+A7** (`sample_window_bias_guard_mask.yaml`), #892's named fallback: the only arm that passed the gate with no dead experts, at the best bpb of the balanced arms. Still an early screen, proposed, to be tested to TSAI's protocol; #892's test to the protocol stays as written (A0, A4b+A7x and A4b+A7), and a side-by-side A4b+A7 / A4b+A7x run at seed 1235 would confirm it at this size. A7's costs at the main-run size, which made A7x attractive ([#892](https://github.com/theschoolofai/era-v5-lab/pull/892): about 19% more per Muon step and memory at A1's size, and a threshold that can come close to a live low-load expert at a larger batch), still apply and are reported with it.

## What it answers, and what it does not

- **Answers (early screen, one seed):** whether the router on AdamW balances better than Muon with A7x on #892's setup, and at what loss.
- **Does not answer:** whether it holds at TSAI's protocol (49M to 100M, 100M to 500M tokens, 2 seeds), or at the main-run size. TSAI tests those on its proxy runs.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan (draft PR) | Mon 30 Nov |
| 2 | The flag, the drift log, the resume checks, tests | Tue 1 Dec |
| 3 | The two arms on Kaggle | Done, Tue 1 Dec (Kaggle, GPU T4 &times;2) |
| 4 | Results here; the PR ready; a default PR only if A8 wins | Done, Tue 1 Dec: results above; A8 not proposed, so no default PR |
