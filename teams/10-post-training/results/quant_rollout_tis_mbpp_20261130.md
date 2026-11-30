# Quantized rollouts and the mismatch correction: live GRPO (Qwen2.5-Coder-0.5B, MBPP, 30 Nov 2026)

> **Scope:** Public-model method study (`Qwen2.5-Coder-0.5B` on MBPP), with no claim about the capstone model; no MBPP item enters any lab data pool, chat template, or SFT/RL training set for our model. Splits: MBPP `full`; the 439-problem RL pool is from its train **and validation** splits, and the 256 held-out problems are from the test split only (confirmed by the study's author from the run's split file). The RL pool therefore goes outside the train split. The study ran before TSAI's 30 November ruling, whose condition (a) allows training on MBPP's train split only and scoring on its test split only. Recorded in `teams/09-evaluation/firewall/access_list.md` (Section 4).

Lab 5, Design Task 4.

**Question.** If the rollouts come from a 4-bit-class copy of the policy and the learner trains in bf16, do we lose
the RL gain? Does `grpo.tis_weights` (`tis_clip: 2.0`) recover it? And does `objective_v1` stay safe on those
rollouts, given that its hard mask is applied to the sampler ratio?

**Answer.** `dr_grpo` on quantized rollouts learned, with or without TIS. `objective_v1` on the same rollouts lost
the whole RL gain: Vq − Vb = −4.39 points of held-out strict pass@1 (98.33% interval −6.74 to −2.15; each seed's own
interval excludes 0). The mask causes this. It drops 84 to 85% of the tokens the sampler gave under probability 0.1
and under 1% of the tokens it gave 0.9 or more. Those rare tokens are where the rounded copy goes wrong, so the
learner never gets the gradient it needs to fix them. Two things the data do **not** show: that Vq ends below the
base model (Vq − base = −1.61, 95% interval −3.71 to +0.39), and that quantized rollouts beat bf16 rollouts
(Qn − B = +2.39 fails the separation rule). TIS had no measurable effect (Qt − Qn = −1.17, interval −3.56 to +1.17).

Evidence level: dense 0.5B model, attention weights only, 8 steps, two seeds, simulated 4-bit rounding (not a real
quantized kernel). Every size in this report must be re-measured on the real model. The mechanism numbers (which
tokens the mask drops, how few TIS weights reach the clip) are properties of the method and should carry over.

## Setup

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-Coder-0.5B-Instruct` @ `ea3f2471`, Apache-2.0, bf16, fp32 master weights, `trainable: ['\.self_attn\.']` |
| Trainer | `rl-loop/train.py` `train()` from an unedited `git archive` of `0a5e4dc8`; the study wraps it by call-through. Rollout copy from `rl-loop/quant_rollout.py` (`train.sampler: quant`) in every arm, so plumbing and random streams are shared |
| Data | MBPP `full` @ `4bb6404f` (CC-BY-4.0, human-written). RL pool: 439 problems. Held-out: 256 MBPP problems, unfiltered, 4 samples each |
| Reward | 1 when the two visible asserts pass. Assert 3 never enters a prompt or a training sandbox; held-out "strict" pass needs all three |
| Settings | 8 steps, 16 prompts x 8 samples, temperature 1.0, `max_new` 256, `ppo_epochs` 1, AdamW lr 1e-5, `grad_clip` 1.0, no KL term, `max_k3` unset (a stop would hide the effect we are measuring), generation defaults neutralised on the learner before any sampler is built |
| Seeds | 1234 and 4242. Within a seed, all five arms share the same step-0 evaluation and the same step-1 rollouts (Qn, Qt and Vq share one set; B and Vb share the other), row for row |
| Hardware | Modal L4, 3,749 function-seconds in total (Stage 0, the rate benchmark and all 10 runs), **$1.09 metered** ($1.08893035 from the billing report, equal to the spend ledger) |

| Arm | `algo` | Rollout copy | `tis_clip` | What it is |
|---|---|---|---|---|
| B | `dr_grpo` | exact copy (bf16) | unset | baseline |
| Qn | `dr_grpo` | HIGH (4-bit class) | unset | quantized rollouts, no correction |
| Qt | `dr_grpo` | HIGH | 2.0 | quantized rollouts + `grpo.tis_weights`; `quant.guard: true`, so it also scores the copy itself |
| Vq | `objective_v1` | HIGH | refused by `train.py:860` | production objective on quantized rollouts (hard mask on the sampler ratio) |
| Vb | `objective_v1` | exact copy | unset | production objective on bf16 rollouts |

The sixth preregistered arm, Xn (`dr_grpo` at an EXTREME dose), did not run because no scheme qualified as EXTREME
(see Stage 0).

## Stage 0: dose ladder (base model, 24 RL-pool prompts x 8 samples, no update)

k3 is the token-weighted k3 estimate of KL(learner ‖ sampler). "Outside" is the share of sampled tokens whose ratio
learner/sampler falls outside `[0.8, 1.2]`. Every scheme below bf16 is simulated: weights are rounded and stored in
bf16, and the same PyTorch kernels run for sampler and learner.

| Scheme | k3 | Outside band | Reward rate | Mixed groups | Sampler entropy |
|---|---:|---:|---:|---:|---:|
| `copy` | 0.00031 | 0.08% | 0.240 (46/192) | 0.458 (11/24) | 0.454 |
| `w8a16` | 0.00088 | 0.81% | 0.214 (41/192) | 0.333 (8/24) | 0.457 |
| `w8a8_sim` | 0.00591 | 6.23% | 0.208 (40/192) | 0.333 (8/24) | 0.443 |
| `w6_g128` | 0.00477 | 5.65% | 0.193 (37/192) | 0.333 (8/24) | 0.453 |
| `w5_g128` | 0.01919 | 12.76% | 0.219 (42/192) | 0.333 (8/24) | 0.478 |
| `w4_g128_nh` | 0.10857 | 26.95% | 0.130 (25/192) | 0.250 (6/24) | 0.690 |
| `w4a16_sim` | 0.12532 | 28.61% | 0.099 (19/192) | 0.167 (4/24) | 0.677 |
| `w3_g128` | 1.79666 | 82.18% | 0.000 (0/192) | 0.000 (0/24) | 3.708 |

**Selection (rule fixed before any data).** HIGH is the first scheme, in the order `w4a16_sim`, `w4_g128_nh`,
`w5_g128`, `w6_g128`, whose k3 is in [0.02, 0.25], whose outside share is in [10%, 60%], and whose reward rate and
mixed-group share are each at least half of `copy`'s. **HIGH = `w4_g128_nh`** (4 bits, group 128, head and
embedding kept exact). `w4a16_sim` was inside the band but did not have enough reward signal (19 passes against
23 needed, 4 mixed groups against 5.5). **EXTREME = null**: only `w3_g128` has twice HIGH's k3, and it never
passes. HIGH cleared the reward-signal test by a thin margin (25 passes against 23, 6 mixed groups against 5.5). At step 0
the copy is roughly half the coder the bf16 learner is (strict 0.152 / 0.156 against 0.266 / 0.238).

**Sampler hazard (gate G2).** With the checkpoint's own `generation_config.json`, `generate()` applies
`repetition_penalty=1.05`. The log-probs are then recorded after the penalty, so even the **exact** copy shows k3
0.0170 and **12.2%** of tokens outside the band, and the max logit difference over 64 steps is 1.571. With the
generation defaults neutralised: max difference 0.0, k3 0.00031, 0.079% outside. Without the fix, the mask in
`objective_v1` fires on penalty noise alone. The fix (PR #196, `neutral_generate_kwargs`) is not in this branch at
`0a5e4dc8` (`grep -rn neutral_generate_kwargs teams/10-post-training` is empty); this study neutralised the
defaults in its own wrapper.

## Results

Held-out strict pass@1, 256 problems x 4 samples, learner at step 8 (base = the shared step-0 draw of each seed):

| Arm | Seed 1234 | Seed 4242 | Mean | Reward pass@1 (mean) |
|---|---:|---:|---:|---:|
| base | 0.2656 | 0.2383 | 0.2520 | 0.2651 |
| B (`dr_grpo`, bf16 rollouts) | 0.2773 | 0.2930 | 0.2852 | 0.2979 |
| Qn (`dr_grpo`, quantized) | 0.3066 | 0.3115 | 0.3091 | 0.3257 |
| Qt (`dr_grpo`, quantized, TIS 2.0) | 0.2910 | 0.3037 | 0.2974 | 0.3110 |
| Vq (`objective_v1`, quantized) | 0.2402 | 0.2314 | 0.2358 | 0.2471 |
| Vb (`objective_v1`, bf16 rollouts) | 0.2773 | 0.2822 | 0.2798 | 0.2935 |

Redraw floor: the same base model drawn under the two seeds differs by 2.73 points; half-width 2.88 points.

Contrasts, strict pass@1 in points (paired bootstrap over 256 problems, 10,000 resamples). P1 to P3 are the
preregistered primaries at 98.33%; the rest are secondary at 95%. "Separates" needs all four of: interval excludes 0,
both seeds the same sign, |difference| ≥ 3.00 points, and above the 2.88-point floor.

| | Contrast | Difference | Interval | Seed 1234 / 4242 | Verdict |
|---|---|---:|---|---|---|
| P1 | Qn − B | +2.39 | +0.15 to +4.69 | +2.93 / +1.86 | does not separate (under 3 points and under the floor) |
| P2 | Qt − Qn | −1.17 | −3.56 to +1.17 | −1.56 / −0.78 | does not separate |
| P3 | **Vq − Vb** | **−4.39** | **−6.74 to −2.15** | **−3.71 / −5.08** | **separates, negative** |
| | Vq − Qt | −6.15 | −8.35 to −4.10 | −5.08 / −7.23 | separates, negative |
| | Vq − Qn | −7.32 | −9.72 to −4.98 | −6.64 / −8.01 | separates, negative |
| | (Vq − Vb) − (Qt − B) | −5.62 | −7.96 to −3.42 | −5.08 / −6.15 | separates, negative |
| | Qt − B | +1.22 | −0.39 to +2.78 | +1.37 / +1.07 | does not separate |
| | Vb − B | −0.54 | −1.66 to +0.59 | 0.00 / −1.07 | does not separate |
| | B − base | +3.32 | +1.42 to +5.27 | +1.17 / +5.47 | separates, positive |
| | Qn − base | +5.71 | +3.42 to +8.11 | +4.10 / +7.32 | separates, positive |
| | Qt − base | +4.54 | +2.59 to +6.54 | +2.54 / +6.54 | separates, positive |
| | Vb − base | +2.78 | +0.78 to +4.83 | +1.17 / +4.39 | does not separate (under 3 points) |
| | Vq − base | −1.61 | −3.71 to +0.39 | −2.54 / −0.68 | does not separate |

What the table does and does not say:

- **P3 is the result.** It holds in each seed on its own (seed 1234: −6.35 to −1.17; seed 4242: −8.11 to −2.05) and
  it is spread over problems: Vq is below Vb on 81 problems and above on 37, and no single problem carries more than
  6% of the sum. The interaction row shows that the cost of quantized rollouts under `objective_v1` is 5.6 points
  larger than under `dr_grpo` + TIS.
- **"Below base" is not established.** Vq − base includes zero. What is established is that Vq kept none of the gain
  that the other four arms made. It is not established that Vq damaged the base model.
- **Qn ≥ B is not established either.** P1 is under 3 points and under the redraw floor. A second bootstrap stream
  puts its lower end at +0.00. The seeds also disagree on where the gain comes from: in seed 1234 Qn has 40 fewer wrong
  answers than B; in seed 4242 it has 36 fewer no-code samples and 22 more wrong answers. Nothing here is claimed for
  quantization noise helping exploration.
- Reward pass@1 gives the same verdict on every row.

## Why Vq failed

**The mask acts on probability, not on advantage sign.** Share of Vq tokens that get no gradient, by the sampler's
probability for that token:

| Sampler probability | Seed 1234 | Seed 4242 | Positive / negative advantage (seed 1234) |
|---|---:|---:|---|
| under 0.1 | 84.4% | 85.1% | 80.7% / 85.2% |
| 0.1 to 0.5 | 75.1% | 75.7% | 74.0% / 75.4% |
| 0.5 to 0.9 | 31.8% | 32.7% | 32.3% / 31.6% |
| 0.9 and over | 0.66% | 0.76% | 0.53% / 0.73% |
| all tokens | 26.1% | 22.3% | 19.8% / 28.6% |

Within each bucket the two signs are masked at the same rate. In raw totals more negative-advantage tokens are
masked, but that is a composition effect: failing rollouts hold more low-probability tokens. 72 to 77% of the tokens
that still carry gradient are tokens the sampler gave 0.9 or more, where the score function is near zero. In Vb
the mask touched only 0.08% and 0.07% of tokens.

**The masked tokens are where the copy's own failure lives.** At step 1 the rounded copy writes rollouts with no code
block (23 and 28 of 128, against 3 and 13 from bf16). All five arms of a seed see the same 16 training prompts at
each step, so these counts are paired:

| Rollouts with no code block (of 128), steps 1 to 8 | Seed 1234 | Seed 4242 | Steps 2 to 8 (of 896) |
|---|---|---|---:|
| Qn | 23 5 4 1 1 3 2 4 | 28 7 10 11 5 6 2 0 | **20 and 41** |
| Qt | 23 15 4 3 3 5 6 9 | 28 15 9 7 13 6 17 9 | 45 and 76 |
| Vq | 23 38 23 24 29 21 26 24 | 28 34 26 22 15 23 21 15 | **185 and 156** |
| B (bf16 rollouts) | 3 6 3 6 2 3 1 1 | 13 8 3 5 8 3 4 3 | 22 and 34 |

Under `dr_grpo` a single update cuts the copy's failure by about three quarters. Under `objective_v1` the count does
not come down over the eight steps. The tokens where the copy departs from the learner are, by construction, the
tokens outside the band. They cause those failures, and they are the tokens the mask zeroes. The learner cannot push
down a token whose gradient it never sees, so the copy rebuilt from it keeps failing the same way. Training reward
over steps 2 to 8 stays at 0.170 and 0.180 in Vq, against 0.261 and 0.262 in Qn.

**The learner after 8 steps.** Probe entropy change from step 0:

| Run | Seed 1234 | Seed 4242 |
|---|---:|---:|
| B | −28.5% | −40.3% |
| Vb | −26.9% | −37.8% |
| Qn | −34.5% | −36.8% |
| Qt | −17.0% | −27.9% |
| Vq | **+28.7%** | **0.0%** |

Every run except Vq sharpened (−17% to −40%). Held-out syntax errors rose by 21 and 9 (of 1,024) in Vq and fell in
every other run. Seed 1234 fits a reading in which the surviving gradient, now restricted to confident tokens, pushes
probability toward the masked alternatives. Seed 4242 alone fits plain starvation (no sharpening, nothing learned).
Telling these apart needs the step-1 gradient, which was not saved. Either way the decision below is the same.

**Not starved of rollouts.** Qn, Qt and Vq drew from the same copy, had identical step-1 rollouts and a similar
number of mixed groups (55 to 62, against 62 to 70 for bf16). Qn and Qt learned. The loss is in how
`objective_v1` uses the rollouts, not in the rollouts.

**TIS and the copy (Qt, `guard: true`).** TIS weights were well behaved: 1.77% and 1.76% of tokens at the clip,
mean weight 0.976 and 0.978, relative effective sample size 0.921 in both seeds. The copy tracked the learner. Copy
strict pass@1 went from 0.152 / 0.156 at step 0 to 0.229 / 0.229 at step 8, a gain of **+7.42 points** (95%
interval 5.32 to 9.57), which is more than its learner's +4.54. The copy-to-learner gap narrowed by 2.88 points
(+0.54 to +5.22). One visible cost of TIS: it down-weights the tokens the sampler over-picks, which are the
corrective ones, so the no-code failure faded more slowly in Qt than in Qn (45 and 76 against 20 and 41).

## Mismatch and rollout rate during training

| Run | k3 (token-weighted, 8 steps pooled) | Outside band | Trainer k3 > 0.05 |
|---|---:|---:|---:|
| B, Vb (4 runs) | 0.0003 | 0.07 to 0.08% | 0 of 8 steps |
| Qn s1234 / s4242 | 0.0890 / 0.0940 | 21.7% / 21.5% | 8 of 8 |
| Qt s1234 / s4242 | 0.0857 / 0.0892 | 22.0% / 22.1% | 8 of 8 |
| Vq s1234 / s4242 | 0.1002 / 0.0858 | 26.1% / 22.3% | 8 of 8 |

Rollout rate. These numbers are not a speed-up: every scheme below bf16 is simulated. On a matched benchmark (128
rows x 128 forced tokens, 3 repeats): `copy` 3,099 tokens/s; `w4_g128_nh` 2,992 with the per-call refresh (0.965x)
and 3,120 without it; `w8a8_sim` 1,968 (0.635x). The synchronised refresh costs 0.23 to 0.25 s per call, 1.7 to
1.9% of rollout time. During training all ten runs decode 2,496 to 2,527 positions/s. Raw tokens/s ranges from 487
to 1,405 because completion length varies, so it is not a fair way to compare arms. Peak memory is 10.9 GiB in every
arm (12.2 GiB with the guard): the simulated copy saves no memory.

## What follows for G10

1. **Do not run `objective_v1` as written on quantized rollouts with a meaningful outside-band share.** Measured:
   broken at 22 to 26% of tokens outside, fine at 0.08%.
2. **For quantized rollouts, use `algo: dr_grpo` with `tis_clip: 2.0`.** It is already in the pinned code: same
   advantage as `objective_v1`, same on-policy direction, no new code. If the team prefers to keep a single objective,
   the equivalent contract change is to **decouple**: apply the mask to the learner's own new/old ratio (where it is
   a real trust region) and handle the sampler with a clipped importance weight. A sampler-ratio weight *inside*
   the band would not help: there it is 0.8 to 1.2, and the loss comes from tokens outside the band.
3. **Keep `max_k3 <= 0.05` as a hard stop wherever `objective_v1` is the objective.** For `dr_grpo` with or without
   TIS no loss was seen at k3 near 0.09, so the stop is conservative for that family only.
4. **Add a first-update alarm on `masked_frac`** whenever `ratio_source` is `rollout_lp`. The number is already
   logged, and it is the quantity that breaks the objective; k3 is not. A provisional 2% line (not measured here)
   would pass a W8A16-class copy (0.81% here) and stop `w8a8_sim` (6.2% here).
5. **Make sure the #196 sampler fix (`neutral_generate_kwargs`) is on any branch that runs `objective_v1` with
   `sampler: quant`.** Without it, the exact copy alone puts 12.2% of tokens outside the band.
6. The 4-bit class can be reopened for a capstone canary under `dr_grpo` only, not from this result alone. Before
   30B, refresh only the trainable tensors in place (today every `sample()` deep-copies the whole model).

For the lab's three asks: rollout tokens per second, no speed-up measured (simulated schemes cost 3.5% to 36%);
policy quality, see the results table and the copy section; mismatch against bf16 rollouts, see the mismatch table
and the mask table above.

## Not measured

- **`objective_v1` with an 8-bit-class copy, live.** This is the plan of record and it was not tested. Vb (0.08%
  masked) is fine and Vq (22 to 26%) is broken; nothing in between was run. Vq at `w8a8_sim` or `w6_g128` (about 6%
  outside) and at `w5_g128` (12.8%), two seeds, against the Vb already on disk would take about 4 runs x 270 s,
  roughly 25 minutes of L4. It would decide whether the locked 8-bit class is safe under the production objective
  and where the alarm line belongs.
  *Update, 30 Nov 2026:* this item was then run live as Study 6B (`w8a16` and `w8a8_sim`, two seeds); see the
  Addendum at the end of this file. Its verdict is **inconclusive**, `masked_frac` grew after the first update, and both
  8-bit arms used the simulated copy as it was before `saitej123/era-v5-lab#208` (copy quantized from the fp32 master
  instead of the learner's bf16 read), so the question above is still open. A rerun with `#208` has not been done. The
  text of this section is kept as Study 6 recorded it.
- **Any real quantized speed-up or memory saving.** Every in-repo scheme below bf16 is simulated. The real-kernel
  probe (gate G7) was skipped (`optional_dependencies_omitted`). Real-engine rollout speed belongs to Team 12.
- **Xn (EXTREME dose):** no scheme qualified.
- The bf16 control at a temperature matched to the copy's entropy, the shuffled-weight TIS control, `ppo_epochs`
  above 1 with TIS, and a stale copy: none were run.
- The step-1 gradient for Qn and Vq on their identical batch, which would separate "wrong-token drift" from
  starvation in Vq.

## Does not transfer

- Dense 0.5B, attention weights only, MBPP, completions of 45 to 140 tokens, 8 steps from a fresh AdamW. The size of
  every difference, including "no loss" for Qn and Qt, must be re-measured.
- Round-to-nearest 4-bit, group 128, uncalibrated. A calibrated quantizer (GPTQ, AWQ, FP8, GGUF K-quants) at the same
  k3 places its error differently and may not have the cheap no-code failure that one update fixed here.
- No serving engine, no MoE routing flips, no stale copy. A copy refreshed every N steps adds mismatch that is not
  present here.
- AdamW takes a full-size step on a starved gradient (relative weight change 0.00032 to 0.00035 in all ten runs).
  Muon also normalises its update; not measured.

## Reproduce

Study harness code and per-run archives are not part of this repository. SHA-256 of the records:

| File | SHA-256 |
|---|---|
| aggregate (`RESULTS_QUANT_RL.json`) | `ceaa2e403ee1a688d2b4086501250c8f68e0031e3626409407a2236e03ed81d0` |
| preregistration (`PREREG_QUANT_RL.md`, no amendments) | `e59ff4592f059165441668087bf12984693c18aa990e132365c5389c41324d2c` |
| independent recomputation (`verify_out.json`) | `da0de39cf70fb210e66c25c6293447f12326e52fa33a7e59f9f1c7ac46d40542` |
| Study 6B preregistration (`PREREG_8BIT.md`, no amendments) | `2efc6cdc9dd5c40ae38bc456a1d1513eaaf368538319a2518f62194a0849b502` |
| Study 6B aggregate (`RESULTS_8BIT.json`) | `f9e46cb4e2a5ffadca6122f0af797d38da9f7da95bbebf5313c7c9b32ab0c7fa` |
| Study 6B independent recomputation (`verify_8bit_out.json`) | `2e9472223c8da5be302e3292b29d123c0a0c5da543a7254d05b23e2ad9b278f3` |

## Addendum: Study 6B (live 8-bit rollouts under `objective_v1`, 30 Nov 2026)

Modal L4, $0.59, same pins as Study 6, 8 steps, seeds 1234 and 4242, preregistration sha256
`2efc6cdc9dd5c40ae38bc456a1d1513eaaf368538319a2518f62194a0849b502`. Live 8-bit rollout copies under `objective_v1`.
Against the same-session exact-copy arm, strict held-out pass@1 was -1.22 points for `w8a8_sim` (97.5% interval
-3.08 to +0.68) and -1.61 for `w8a16` (-3.27 to +0.05). Neither separates. By the preregistered rule both are
**inconclusive**: a loss of 3 points is not excluded. An identical rerun of the exact-copy arm differed from Study
6's by +1.03 points, so run-to-run noise is as large as these differences, and two seeds cannot bound it. No 8-bit
run showed the 4-bit failure signature: probe entropy fell in all four and held-out syntax and runtime errors fell.
Against Study 6's 4-bit arm (a cross-session comparison) `w8a8_sim` is 4.20 points higher (95%: 2.34 to 6.10).

Masked share of tokens: `w8a8_sim` 6.2 to 6.5% pooled. `w8a16` 0.5 to 0.7% at the first update and 1.6 to 5.2% on
steps 2 to 8 (1.9 to 3.2% pooled), so a first-update check understates it; `masked_frac` has to be read at every
step. Trainer k3 stayed below 0.009 and flagged nothing. This supersedes Study 6's proposal of a first-update alarm
at 2%: 2% is a warning to look, not a stop, and no stop line is established.

An independent audit traced the growth to how the simulated copy is built, not to 8-bit rounding: the copy is
quantized from the fp32 master weights while the learner's forward reads their bf16 cast, and after the first
optimizer step those differ. In a local probe a copy quantized from the bf16-cast weights held at 0.2 to 0.4%
through four updates. That probe is one seed on a laptop with a stand-in reward; it has not been repeated on the L4.
Both 8-bit arms carried this extra mismatch, so the differences above cannot be assigned to 8-bit rounding.

**Not shown:** that 8-bit rollouts are safe under `objective_v1`; that they are unsafe; where a stop line belongs
between 6.5% and 22%; anything about the capstone MoE, a real INT8 or FP8 engine, runs longer than 8 steps, Muon,
or speed (every scheme here is simulated).

The independent recomputation uses the standard library only and does not import the study's analysis code. It
reads only the transferred per-run archives and their receipts, and ends with `PROBLEMS FOUND: 0`. It found every
archive hash equal to its receipt, all five arms of a seed identical at step 0 and step 1, the trainer's own
`masked_frac` equal to the study's mask telemetry on all 32 `objective_v1` steps, and the executor's 16 contrasts
matched (point gap 0.0, interval ends within 0.05 points, no verdict disagreement). Rerun on 30 Nov 2026: printed
report byte-identical, still `PROBLEMS FOUND: 0`; the JSON differs from the stored copy only in the 16th to 17th
significant digit of a few floats (summation order), and no reported number changes.
