# Job request: G10 RL with a prompt pool instead of a fixed 10-update cohort

**DRAFT. NOT RUNNABLE.** Not approved by the lead, not run anywhere. This is a new request. It does not edit
`2026-11-19-g10-rl-dryrun1.md` (a preregistration): that run's rules stay as written, and `rl_job_v1.py` without
`--prompt-pool` still runs it bit for bit.

## Why

- **E1 memorisation (15 Nov, Qwen2.5-Coder-7B).** The whole held-out gain was there by step 10; the next 50 steps only fitted
  the 56 cohort prompts. The 19 Nov request therefore capped RL at 10 updates and named the next lever: more prompts, not
  more steps. The cap is a symptom of the small fixed cohort, not a property of RL.
- **Dry run 2 (2 Dec, `dryrun2-1234`).** The screen found 0 of 64 problems mixed and 0 of 512 rollouts passed, so no update
  ran. A screen of the first 64 prompts cannot tell "the base has no signal" from "these 64 have none".
- **Literature.** Long RL runs keep a fixed number of mixed groups per step by oversampling and refilling (DAPO dynamic
  sampling), retire prompts the policy always solves (ScaleRL, Polaris), and draw from large pools with few repeats (Qwen3:
  3,995 prompts over 170 steps). RL stays inside the base's pass@k support (Yue et al.), so a base with no signal needs a cold
  start first, not RL. Larger k pays only on hard prompts (Knapsack RL). Sources: `post_training/pt1_sota_research.md`.

## What changes (only with `--prompt-pool`)

`capstone/rl_job_v1.py --prompt-pool` writes `train.prompt_sampler` for `rl-loop/train.py` (module `rl-loop/prompt_pool.py`):

- **Pool.** Every prompt of the trained pool (3,199 ids at a 2,048 context; more at the model's real `block_size`, which
  `--max-tokens` follows with `--prompt-pool`; without it the default stays 2,048), not a screened subset. 64 of them,
  picked by a seeded sha256 order, are set aside as the stop split (below) and never drawn.
- **Start gate.** Scan 512 prompts (a seeded sample of the pool) at k = 8. Start only if at least 5% of the groups are mixed
  and at most 90% of samples are cut off at `max_new`. Otherwise stop with `NO_GO_COLD_START` (or `NO_GO_TRUNCATED`) and
  `scan_survey.json`: pass rate with a 95% interval, histogram, failure mix. A cold start is then a separate decision.
- **Each step.** Draw about 2 x 16 prompts (the factor follows the recent mixed share, at most 4x), least-visited first,
  sample 8 each, train on the first 16 mixed groups; extra mixed groups are dropped (the update stays on-policy). No refill
  rounds by default.
- **Retire and park.** Pass rate >= 0.9 over the last 3 visits: retired. No pass in 2 visits: parked, unless most fails
  were cut off (a budget problem, not a hard prompt). Every 50 steps up to 16 parked prompts are re-checked with 32 samples;
  any pass makes them active again. Re-check samples are logged, never trained on.
- **Length.** A prompt is drawn at most 4 times. At most 100 steps (`--max-steps`); the job deadline pauses a longer run and
  the same command resumes it. Held-out every 10 steps.
- **Audit.** A prompt that passes all 8 samples on its first visit is logged as `first_visit_all_pass` (a possible free
  reward, read against the 66 excluded ids).

## Stop rule (fixed before any run)

Checked after every held-out evaluation, on its own stop split: 64 train-pool prompts (`--stop-split-n`) set aside before
the start gate, never scanned, drawn or trained, evaluated at the held-out cadence and k (`evals.jsonl` name `stop_split`).
The reported held-out set (64 problems x 4 samples, unfiltered, as in the 19 Nov request) never decides when the run stops,
so the reported number is not selected on itself. Stop when:

1. the stop-split pass@1 has not risen above its best so far by more than 0.0 for 3 evaluations in a row, or
2. the stop-split pass@1 is lower than 3 evaluations ago while the mean train reward of the last interval is higher than that
   of the first interval in that window (the E1 memorisation signature), or
3. no prompt can be drawn, or 3 steps in a row had no mixed group.

`summary.json` `prompt_pool.ended_by` records which. The decision rule of the 19 Nov request (paired 95% interval above 0,
wrong answers not up, literal-print share not up) is applied unchanged to step 0 against the last evaluation.

## What does not change

Pools and exclusions (66 free-reward and 55 effort ids), held-out set, verifier and guard, objective (`objective_v1`,
AdamW lr 1e-5, tr_epsilon 0.2, k 8, max_new 1,536), router freeze, log-prob gate, literal-sample detector, decision rule.
Without `--prompt-pool` the screen, `MAX_UPDATES = 10` and every default are as before.

## Command (template)

```
G10_STDIO_RUNNER=docker G10_STDIO_SECRET_PATHS=<POOL>/out/v1/cc.jsonl python teams/10-post-training/capstone/rl_job_v1.py \
  <the 19 Nov arguments> --prompt-pool --sampler g5_batch --time-sync --device cuda --out out/
```

Optional: `--pool-mixed-groups`, `--pool-oversample`, `--pool-max-oversample`, `--pool-scan-n`, `--pool-min-mixed-share`,
`--pool-max-visits`, `--pool-refill-rounds` (refused with sampler quant + route replay until route replay records more than one sample call per step), `--max-steps`,
`--eval-every-steps`, `--stop-patience`, `--stop-min-delta`, `--stop-split-n`, `--no-stop-rule`. A paid launch also needs
`--exposure-budget FILE.json --paid-launch` (Team 2's campaign budget).

## Frontier options (each off unless its flag is given)

| Flag | Method | What it does | Source |
|---|---|---|---|
| `--pool-selection learnability`, `--pool-priors FILE` | ThinkPrior | Beta posterior per prompt, optionally seeded by an anchor model's pass rates (kappa 4); draws the prompts most likely to give a mixed group first | arXiv 2609.09075 |
| `--pool-prefilter` | GRESO | skips a prompt before sampling with probability 1 - p^z after z tied visits; p per class (all-pass, all-fail) adapts toward a 25% tie share | arXiv 2506.02177 |
| `--pool-budget-max N` | Knapsack RL | splits each draw's rollouts (same total) by value; hard prompts get up to N samples, all-pass prompts 2; needs N > k | arXiv 2509.25849 |

Hint-scaffolded rollouts (QuestA, POPE) are not in this change: a partial solution in the prompt needs a TSAI ruling under
the 6 Nov answer rule first.

Batch size: published runs train on 48 or more prompts per step (ScaleRL; DAPO and GRESO use far more). The default
`--pool-mixed-groups 16` is sized for the dry-run budget; set it from the GPU budget for the main run.

## Before it is runnable

- CPU tests green (`rl-loop/test_prompt_pool.py`, `rl-loop/test_prompt_pool_trainer.py`, `capstone/test_rl_job_v1_prompt_pool.py`
  and the existing suites).
- A surrogate A/B on a public model with real signal (pool vs fixed cohort, matched rollout budget, 2 seeds), approved and
  costed before it runs.
- Per-row memory at the real context re-measured (the `--micro-rows 1` note was measured at 2,048).
- Lead approval.
