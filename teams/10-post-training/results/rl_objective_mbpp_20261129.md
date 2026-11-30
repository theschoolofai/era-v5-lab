# RL objective: trust-region form and updates per rollout batch (Qwen2.5-Coder-0.5B, MBPP, 29 Nov 2026)

> **Scope:** Public-model method study (`Qwen2.5-Coder-0.5B` on MBPP), with no claim about the capstone model; no MBPP item enters any lab data pool, chat template, or SFT/RL training set for our model. Splits: the RL pool used MBPP's train **and validation** splits; the 256 held-out problems are from the test split. The RL pool therefore goes outside the train split. The study ran before TSAI's 30 November ruling, whose condition (a) allows training on MBPP's train split only and scoring on its test split only. Recorded in `teams/09-evaluation/firewall/access_list.md` (Section 4).

**Question.** With `objective_v1`, does the form of the trust region (symmetric band, asymmetric upper bound, PPO
clip) or the number of updates per rollout batch change held-out pass@1, and is a larger learning rate the same as
more updates?

**Answer.** Keep `objective_v1` as written: symmetric band `[0.8, 1.2]`, `ppo_epochs: 1`, lr 1e-5. The mask form does
not separate. Four updates per batch gave +2.7 points over one, short of the preregistered 3-point line and inside the
2.9-point redraw noise. A 4x learning rate bought the same pass@1 as four updates while cutting token entropy by 61%.
Every gain was "the program now runs", not "fewer wrong answers".

Evidence level: dense 0.5B model, attention weights only, 8 steps, two seeds. Every pass@1 number and every "no
difference" must be re-measured on the real model.

## Setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-Coder-0.5B-Instruct` @ `ea3f2471`, Apache-2.0, bf16, fp32 master weights, `trainable: ['\.self_attn\.']` |
| Trainer | `rl-loop/train.py` `train()` from a pinned export of `96ce3a36`; only the values in the arm table differ |
| Data | RL pool: MBPP train + validation (CC-BY-4.0, human-written) after model-independent exclusions. Held-out: 256 MBPP test problems, first 256 in SHA-256 order of task id, unfiltered |
| Reward | 1 when asserts 1 and 2 pass. Assert 3 never enters a training sandbox; held-out "strict" pass needs all three |
| Settings | 8 steps, 16 prompts x 8 samples, temperature 1.0, `max_new` 256, `kl_coef` 0, `grad_clip` 1.0, sampler `hf_batch` with generation defaults neutralised, `eval_k` 4 |
| Seeds | 1234 and 4242; within a seed every arm has the same step-0 evaluation and the same step-1 rollouts, row for row |
| Hardware | one L4 GPU, 69.0 minutes for all 10 runs, $1.32 |

| Arm | `algo` | Updates per batch | Trust region | lr |
|---|---|---:|---|---|
| C1 | objective_v1 | 1 | band [0.8, 1.2] (production default) | 1e-5 |
| V4 | objective_v1 | 4 | band [0.8, 1.2] | 1e-5 |
| A4 | objective_v1 | 4 | band [0.8, 1.28] | 1e-5 |
| D4 | dr_grpo | 4 | PPO clip 0.2 | 1e-5 |
| L1 | objective_v1 | 1 | band [0.8, 1.2] | 4e-5 |

Two preregistered arms did not run (time rule): N4 (no mask) and G4 (GSPO).

## Results

Held-out strict pass@1, 256 problems x 4 samples, step 8 (base = step-0 draw of each seed):

| Arm | Seed 1234 | Seed 4242 | Mean | Gain over base (95% interval) | Entropy change (mean of seeds) |
|---|---:|---:|---:|---|---:|
| base | 0.2656 | 0.2383 | 0.2520 | | |
| C1 | 0.2891 | 0.3027 | 0.2959 | +0.0439 (0.024 to 0.064) | −35.2% |
| V4 | 0.3232 | 0.3232 | 0.3232 | +0.0713 (0.051 to 0.093) | −36.6% |
| A4 | 0.3213 | 0.3105 | 0.3159 | +0.0640 (0.041 to 0.088) | −29.7% |
| D4 | 0.3242 | 0.2939 | 0.3091 | +0.0571 (0.036 to 0.079) | −31.1% |
| L1 | 0.3320 | 0.3018 | 0.3169 | +0.0649 (0.040 to 0.090) | −60.8% |

Redraw floor (base 4242 minus base 1234, same model, new samples): −0.0273, 95% interval −0.0557 to +0.0020.

Contrasts (paired bootstrap over 256 problems, 10,000 resamples). "Separates" needs all four: interval excludes 0,
both seeds the same sign, |difference| ≥ 0.03, and above the floor half-width 0.0288.

| Contrast | Difference | Interval | Seed 1234 / 4242 | Verdict |
|---|---:|---|---|---|
| V4 − C1 (98.33%) | +0.0273 | +0.0049 to +0.0508 | +0.0342 / +0.0205 | does not separate (below 0.03 and the floor) |
| A4 − V4 (98.33%) | −0.0073 | −0.0296 to +0.0151 | −0.0020 / −0.0127 | does not separate |
| D4 − V4 (98.33%) | −0.0142 | −0.0356 to +0.0068 | +0.0010 / −0.0293 | does not separate |
| L1 − C1 (95%) | +0.0210 | −0.0010 to +0.0430 | +0.0430 / −0.0010 | does not separate |
| V4 − L1 (95%) | +0.0063 | −0.0161 to +0.0278 | −0.0088 / +0.0215 | does not separate |

What the gain is made of (step 0 to step 8, two-seed mean):

| Arm | Wrong answers | Runtime + syntax + no-code + timeout | Reward-only passes at step 8 |
|---|---:|---:|---:|
| C1 | +4.3 pts | −8.7 pts | 29 of 635 (4.6%) |
| V4 | +2.8 | −10.0 | 25 of 687 (3.6%) |
| A4 | +3.3 | −9.7 | 27 of 674 (4.0%) |
| D4 | +4.9 | −10.6 | 30 of 663 (4.5%) |
| L1 | +2.6 | −9.1 | 30 of 679 (4.4%) |

Base: wrong answers 48.0%, runtime errors 18.9%, no-code 5.4%, reward-only passes 27 of 543 (4.97%). The share of
completions that pass the two reward asserts and fail the hidden third did not rise in any arm.

Trust-region activity: at one update per batch the band masks nothing (0 of 326,300 tokens outside at the epoch-1
forward, all 10 runs). Under four updates, 7.1% and 8.5% of tokens are outside by the fourth forward, 6.1% and 7.2%
of them moved the favourable way, and 65% to 69% of tokens sampled under probability 0.1 are outside against 0.01%
of tokens above 0.9.

Completion length drifts per run in either direction and pass@1 does not show it. In C1 seed 4242 (the production
default) the median held-out completion doubled from 56 to 112 tokens, training rollouts went from 63 to 130 tokens
per completion, and the share at the 256-token cap rose from 1.6% to 6.3%. C1 seed 1234 went the other way (median 57
to 36). Passing completions were not the longer ones.

## Sampler finding

The HF samplers pass temperature, `top_k` and `top_p` to `generate()` but not `repetition_penalty`, so `generate()`
takes it from the checkpoint's `generation_config.json` (1.05 for this model). In the L4 job container, the processed
scores differed from the model's own log-probabilities by up to 1.714 over 64 generated steps; with
`repetition_penalty=1.0` the gap was 0.0. PR [#196](https://github.com/saitej123/era-v5-lab/pull/196) neutralises
these defaults in both HF samplers. It was merged into `g10-week5-post-training` and then moved to a separate PR by
commit `68905fde`, so it is not in this branch at `0a5e4dc8`.

## What follows for G10

1. Leave the objective alone: `objective_v1`, symmetric band, `ppo_epochs: 1`, lr 1e-5.
2. Do not raise the learning rate to go faster: same pass@1 as four updates, about twice the entropy loss, 1.7 to 3
   times the per-step drift.
3. Guard the HF sampler path before the next HF-sampled run, and check the real checkpoint's `generation_config.json`.
4. Log token entropy and mean completion tokens (with the share at the cap) at every evaluation of the real RL canary,
   next to the failure-reason split. Pass@1 rose in every run here while entropy fell a third.
5. Before any mask A/B on the real model, measure the outside-band share at the epoch-1 forward (numerics and sampler
   floor) by probability bucket and advantage sign.

## Not measured

- N4 (no mask) and G4 (GSPO): did not run. Whether the mask protects anything is open.
- Any MoE: the mask verdict says nothing about a model where the band is left at the first update from numerics alone.
- Seed variance beyond two seeds: L1 − C1 is +4.3 in one seed and −0.1 in the other; the bootstrap does not contain
  this variance.

## Does not transfer

- Dense 0.5B, attention weights only, MBPP with three asserts and possible pre-training exposure, completions around
  60 tokens, 8 steps from a fresh AdamW.
- With vLLM the ratio denominator is the rollout log-prob, not the trainer's own; that masking is not directional.
- Step-time cost: here four updates added 6.2 s per step (+33%); on a step where reward and update dominate, about
  +110%.

## Reproduce

Study harness code is not part of this repository. SHA-256 of the records:

| File | SHA-256 |
|---|---|
| aggregate (`RESULTS_RL_OBJ.json`) | `92de91c4e2f2e260a5726801a00b3e378b8e853aa0677a8ea8c8eb175730014f` |
| preregistration | `c6010663d3a2bb5493852bddd169d28aa9dd03a61ab7cb2499cabf06bdfcee2a` |

An independent recomputation from the raw per-run rows (held-out outcomes, telemetry, entropy, metrics) matched all 22
contrasts (max point difference 4.8e-05), found every arm of a seed identical at step 0 and step 1, and found the
study's ratio telemetry equal to the trainer's own `masked_frac` on all 160 epoch forwards (max difference 5.0e-07).
That recomputation was rerun on 30 Nov 2026 and its output file was byte-identical.
