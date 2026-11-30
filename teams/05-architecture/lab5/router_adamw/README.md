# A8: the router on AdamW, beside A7x (Team 5, follow-up to #892)

**Status, 30 Nov: the code is in and checked; the two arms run on Kaggle next** (`a8_router_adamw_kaggle.ipynb`). An early screen when it lands. TSAI's ask (05 Architecture, 30 Nov), relaxing ruling 3 (28 Nov) for one ablation:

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

## What it answers, and what it does not

- **Answers (early screen, one seed):** whether the router on AdamW balances better than Muon with A7x on #892's setup, and at what loss.
- **Does not answer:** whether it holds at TSAI's protocol (49M to 100M, 100M to 500M tokens, 2 seeds), or at the main-run size. TSAI tests those on its proxy runs.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan (draft PR) | Mon 30 Nov |
| 2 | The flag, the drift log, the resume checks, tests | Tue 1 Dec |
| 3 | The two arms on Kaggle | Tue 1 to Wed 2 Dec |
| 4 | Results here; the PR ready; a default PR only if A8 wins | Wed 2 to Thu 3 Dec |
