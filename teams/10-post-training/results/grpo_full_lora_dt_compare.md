# GRPO on one GPU: full fine-tuning, LoRA and Deletion Tuning side by side (Qwen2.5-0.5B, 29 Nov 2026)

**Author:** Sourav Dhar (GitHub `sourav-dhar`), Team 1 (Data A), contributing to Team 10.

**Evidence level: surrogate, one seed, 40 steps.** A 0.5B dense base model on our own math pool, not the capstone
model or data. It is the GPU follow-up that `lab5_grpo_dt_vs_fft.md` §2 item 4 says its CPU stand-in cannot give:
real reward, bf16 GPU time and memory. It is not a quality claim for any method, and each arm runs at its own
learning rate (§1), so it is not a matched comparison of the methods either. **The LoRA arm is a near-frozen
control**: at its lr, 1e-5, its update barely moved the policy (§2, with the bf16 rounding point found in review by
`f20201351h-maker`).

Every number from this run is printed by `../rl-loop/pilots/grpo_dt_compare_20261129/report.py` from
`grpo_full_lora_dt_compare_evidence/` (its output: `report_output.txt`). The paper's numbers come from
`dt_paper_size_threshold.md` and `../dt/paper_size_table.py`.

## 1. What was run

Three arms, each on its own NVIDIA L4 (Modal), started together on 29 Nov 18:00 IST and run to completion (40 of 40
steps, no resume). Everything not listed per arm is the same in all three.

| | all arms |
|---|---|
| model | `Qwen/Qwen2.5-0.5B` (base) at `060db6499f32`, bf16, dense |
| loop | `rl-loop/train.py`, `objective_v1`, AdamW, vLLM 0.32.0 sampler in the same process, weight sync every step |
| per step | 64 prompts x 8 samples, temperature 1.0, max 1,024 new tokens, one update, grad clip 1.0, no KL term |
| seed | 1234: every arm gets the same prompts in the same order with the same sampling seeds |
| held-out | 256 problems x 2 samples, every 10 steps |
| prompt | the problem, then the Qwen2.5-Math / SimpleRL-Zoo line `Please reason step by step, and put your final answer within \boxed{}.` (chosen by Sourav Dhar, 29 Nov; `instruction_source.txt`) |

| arm | what trains | lr | where the setting comes from |
|---|---|---|---|
| full FT | all 494,032,768 weights | 1e-6 | the higher of the two rates in the paper's full fine-tuning sweep (Table 15: 5e-7 and 1e-6, run at Llama 8B and Qwen 7B only, as recorded in `../dt/paper_size_table.py`), so not a 0.5B setting. G10's main GRPO configs (`rl-loop/config/modal_c1_grpo.yaml` to `modal_c4_*`, `modal_e2_*`) use 5e-6, so full FT may be under-tuned here too |
| LoRA | r 4, alpha 8 on q/k/v/o/gate/up/down (2,199,552 values) | 1e-5 | my choice, **not tuned**; too low (§2: near-frozen control) |
| DT | mask logits over all 104,595,456 `gate_proj` weights | 3e-4 | the paper's GRPO values (eta 1/2048, Wanda prior 3.0, lambda 1e-5, alpha 1e3 to 1e4). The paper ramps alpha over 150 steps of 2,048 rollouts (`dt_paper_size_threshold.md`), here over 40 steps of 512 |

Data: Team 1's RL math pool v1 (`rl_math_pool_v1.parquet`, sha256 `56394b30...`), its 41,180 exact-number rows,
split by `build_tasks.py`: the 256 rows with the smallest sha256(doc_id) are held out. The base model tried the first
4,096 training problems 4 times each. It solved 3.3% of tries, and 27.2% of answers hit the 1,024-token limit.
The 439 problems it solved 1 to 3 times are the training set for all arms (`train_ids_screened.txt`).

Licences:
- The model is apache-2.0 (Hub tag of `Qwen/Qwen2.5-0.5B`).
- The pool is CC BY 4.0, from `nvidia/Nemotron-RL-math-OpenMathReasoning` @219bf017 (AoPS forum problems, refined and
  answers extracted with Qwen2.5-32B-Instruct, Apache-2.0). Team 1's #914 reply records this and notes that the
  pool still needs its row in `licences/licence_table.md`.
- G5 held-out v1 (`teams/05-architecture/heldout_v1`, sha256 `21c6e4b2...`), used for the forgetting check: its
  sources are under ODC-By 1.0 (text) or MIT (The Vault, code). The code rows also keep their repositories'
  permissive licences (Apache-2.0, BSD, Unlicense, CC0, ISC), and the README asks users to follow the Common Crawl
  terms of use. Only bits-per-byte numbers are committed.
- Only problem ids and numbers are committed here, no problem text.

## 2. Results

**Held-out reward did not move measurably in any arm.** The number is the sampled mean reward: 2 samples per
problem at temperature 1, averaged (not pass@1 under greedy decoding).

| arm | step 0 | 10 | 20 | 30 | 40 | change, bootstrap 95% interval over problems |
|---|---|---|---|---|---|---|
| full FT | 2.9% | 3.1% | 2.7% | 3.7% | 3.9% | +1.0 pt (−1.2 to +3.1) |
| LoRA | 2.9% | 2.0% | 2.5% | 2.9% | 3.1% | +0.2 pt (−2.0 to +2.3) |
| DT | 2.9% | 3.3% | 3.7% | 1.6% | 3.9% | +1.0 pt (−1.2 to +2.9) |

This test is weak:
- Only 49 to 51 of the 256 held-out problems are solved at least once across the five checkpoints.
- The standard error of a change is about 1.1 points.
  - A change has to exceed about 2.2 points to be told from zero. That is most of the starting 2.9%.
  - A true change would be caught 80% of the time only from about 3.1 points.
- DT's step 0 is not quite the base model: its mask starts with 192,130 gate weights deleted. Its step-0 score
  matching the others is a coincidence (28.7% of its answers were cut off, against 25.4%).

**On the training problems, full FT gains the most, then DT. LoRA barely moves.** Every arm gets the same prompts at
each step. At step 1, before any update, the three were level: 13.9%, 13.9% and 14.1%. Full FT and LoRA produced
identical step-1 rollouts, as they should from the same base. (The same 439 problems scored 31.0% in the screen,
545 of 1,756 tries. They were chosen on those draws, so a fresh draw regresses toward the 3.3% base rate.)

| arm | train reward, steps 1–10 / 11–20 / 21–30 / 31–40 | 31–40 minus step 1 | 31–40 minus 1–10 | drift from start, step 40 |
|---|---|---|---|---|
| full FT | 12.5% / 14.8% / 15.7% / 20.1% | +6.3 pt | +7.6 pt | 0.0070 |
| LoRA | 12.0% / 13.1% / 12.7% / 14.5% | +0.6 pt | +2.4 pt | 0.0009 |
| DT | 14.0% / 15.9% / 16.7% / 18.8% | +4.7 pt | +4.8 pt | 0.0036 |

- Each step draws different problems, so a single arm's numbers mix learning with which problems came up.
  - LoRA, which moved least, still shows +2.4 points from steps 1–10 to 31–40, but only +0.6 over step 1.
  - The differences between arms at the same step are the cleaner comparison.
- DT pulled ahead within its first updates. By step 10 its drift was 0.0021, against 0.0008 for the others, and over
  steps 1–10 it averaged 2.0 points above LoRA and 1.5 above full FT. So DT's steps 1–10 average already includes
  learning, and its block-to-block climb understates it.
- The gaps to LoRA by 10-step block: full FT +0.5 / +1.6 / +3.0 / +5.7 points, still widening; DT +2.0 / +2.8 /
  +4.0 / +4.3 points, flattening as its mask stops changing (see the DT mask below).
- How much each gap grew from steps 1–10 to 31–40, on the same prompts:
  - full FT − LoRA: +5.2 points (+3.4 to +7.0);
  - DT − LoRA: +2.4 points (+1.2 to +3.6);
  - full FT − DT: +2.8 points (+0.9 to +4.8).
  
  These intervals bootstrap over the steps within this one run. They say nothing about run-to-run spread.
- Drift is the trainer against its own start weights (k3 on held-out completions).
  - LoRA's drift reached 0.0008 by step 10, the same as full FT's, then stayed flat: 0.0009 at step 40.
  - Full FT kept moving (0.0070), and DT reached 0.0036.
  - At lr 1e-5 LoRA moved little. The LoRA row shows LoRA at this lr, not what LoRA can do.
- The training set is 439 problems, each seen 5.8 times on average, so these gains are partly fitting those problems.
- The share of held-out answers cut off at 1,024 tokens fell from 25.4% to 19.7% for full FT and from 28.7% to
  25.0% for DT (LoRA: 25.4% to 26.2%). Part of any gain may be answers that now finish inside the limit, rather than
  better reasoning.

**Why LoRA barely moved: a small update, and bf16 rounding** (raised in review by `f20201351h-maker`, who also
opened saitej123#202 with the same measure as a standalone guard and a streaming merge).
- The vLLM sampler gets W + (alpha / r) B A cast to bf16. W is already on the bf16 grid, so an update far below W's
  rounding step rounds back to W.
- With the step-40 adapters (|ΔW| / |W| median 2.7e-4), only 6.5% of the merged entries differ from W, and the merge
  keeps 21% of the update (retained = <got, ΔW> / |ΔW|²; 18% at step 30). `lora_bf16_retention.py` prints this from
  the saved states (`lora_bf16_retention.txt`). The review's estimate, 28%, is the same measure on a random B at an
  upper bound of its size; the trained B is smaller.
- This rounding is not special to the merge.
  - LoRA's trainer keeps A and B in fp32, so the update itself is kept. But its forward runs under bf16 autocast:
    the adapter's output is added to the bf16 W x and rounded, which rounds a small update away in a similar way.
  - Full FT keeps fp32 master weights. Its matmuls and its sampler both use the bf16 cast of its linear weights,
    which at step 40 keeps 24% of their change (10.2% of entries differ from W; 23% over all weights; same script).
    The exception is the embedding lookup and the norm weights, which the trainer uses in fp32; the sampler's bf16
    norms keep none of their change.
  - So in bf16 a small update shows only in part, for LoRA and full FT alike.
- What sets LoRA apart is how little its update moved the policy. Its update was 0.7x full FT's in size (|ΔW| 0.10
  against 0.14, on the same linear weights), but it moved the policy about 8x less (drift from the start 0.0009
  against 0.0070). The LoRA row is a near-frozen control at its lr, 1e-5.
  - A rerun at 1e-4 or more makes the update larger. It would not show whether rank is why an update of similar
    size moved the policy less (`f20201351h-maker`'s point on saitej123#209).
  - Sampling with the adapter unmerged (vLLM's LoRA support) would make the sampler round like the trainer, not keep
    more of the update.
- The LoRA sync now uses saitej123#202's streaming merge (`lora_sync_guard.iter_merged_lora_weights`). It sends the
  same bf16 bytes, merged one layer at a time, without the eager merge's fp32 copy of every merged weight (1.43 GB at
  0.5B in #202's measurement), and measures the share in the same pass. The startup sync check uses it too.
  - `train.py` logs that share as `lora_sync_retained` at each step's sync and warns once below `lora.min_retained`
    (default 0.5). It does not stop the run.
  - It is also right for an fp32 base, which is off the bf16 grid. The first version rounded W to bf16 before adding
    the update and read far too low there (0.19 where the engine held the whole update, in `f20201351h-maker`'s
    check). The run's base is bf16, so none of its numbers change.
  - CPU tests drive the loop with a bf16 engine. They check that the logged share equals what the engine's weights
    hold, that the warning fires at lr 1e-7, and that the share stays above 0.9 at lr 1e-2. A separate test checks
    the fp32-base case against an independent formula.

**No forgetting by the bits-per-byte half of the lab's rule at step 40.** Bits per byte on G5 held-out v1 (1,059
documents, 1.58M tokens), from `sft/bench/evaluate.py --metrics forget` in fp32 on CPU. The step-40 weights were rebuilt
from the saved states by `forgetting_models.py`; the reports are `forget_<arm>.json`. Their `model` field is a neutral
label, and `model_safetensors_sha256` identifies the scored folder (checked against `forgetting_models.txt`).

| arm | bits per byte | change | English / code / Indic mean |
|---|---|---|---|
| base | 0.9154 | | |
| full FT | 0.9154 | +0.0000 | +0.0006 / +0.0003 / −0.0002 |
| LoRA | 0.9154 | +0.0000 | +0.0001 / −0.0000 / +0.0000 |
| DT | 0.9173 | +0.0019 (+0.21%) | +0.0008 / +0.0004 / +0.0024 |

- All three are far inside the limit of `sft/tests/forgetting.py`, a rise of 0.05. That script also needs the eval-mini
  benchmark rows, which run only on Kaggle (eval firewall), so `report.py` applies its bits-per-byte rule.
- DT is the only arm that moves. It is up on all 15 slices, from +0.0004 (code) to +0.0071 (Odia), so deleting 0.19%
  of the gate weights costs a little on every kind of text. 192,130 of its 195,237 deletions were already in the
  starting mask, so this is mostly that mask's cost (the step-0 mask was not scored).
- Full FT's weights moved by at most 3.7e-5 in 40 steps (`forgetting_models.txt`). Its slices move both ways, from
  −0.0018 (Kannada) to +0.0012 (math), and cancel. For full FT and LoRA this says little about a longer run.
- Full FT is scored with its fp32 master weights and LoRA with W + 2·B·A in fp32. Neither is exactly the bf16 policy
  that ran, which held only part of these changes, so if anything this overstates how far they moved.
- The absolute values depend on the evaluator's settings (2048-token windows), so only the changes against the base
  mean anything here.

**Time and memory per step on one L4 (times are medians over 40 steps; peak memory is the maximum)**

| arm | step | rollout | answer check | old log-probs | update | peak torch memory | what the method stores |
|---|---|---|---|---|---|---|---|
| full FT | 115.2 s | 32.5 s | 7.2 s | 17.4 s | 56.4 s | 16.2 GB | all weights: 988 MB in bf16 |
| LoRA | 100.8 s | 31.9 s | 10.6 s | 16.6 s | 41.3 s | 8.5 GB | adapter: 4.4 MB in bf16 (8.8 MB in fp32), computed from the count |
| DT | 107.4 s | 36.1 s | 11.3 s | 16.6 s | 42.6 s | 10.3 GB | mask: 13.1 MB as a packed bitmap, 0.78 MB as int32 indices of the 195,237 deleted weights |

- **Read the times with two confounds.**
  - Full FT keeps fp32 master copies of all 494M weights, LoRA of its 2.2M adapter values, and DT none. So part of
    full FT's extra time is that setting, not the method. A full-FT timing with `fp32_master: false` would separate them.
  - Each arm ran in its own container. At step 1, full FT and LoRA (same weights, same rollouts) sampled at 10,750
    and 10,678 tok/s; DT at 9,416, 12% lower, but with different weights and outputs. On L4s, the #848 rerun saw
    one setting move from 4% to 12% slower between two runs, so cross-container differences of several percent
    are normal.
  - So the per-token differences below cannot be credited to DT or LoRA alone.
- **Gradient coverage** (lab rule 6, next to speed claims). The loop's `grad_nonzero_share` is the share of probed
  entries (up to 512 fixed positions per trained tensor) with a nonzero gradient:
  - full FT: 100% at every step;
  - LoRA: 50% at step 1, when B = 0 gives A no gradient, then 100%;
  - DT: 8.81% at step 1, falling to 0.21% at step 40.
- **The method's own work.** Old log-probs and the update run only on the completions of groups with mixed rewards.
  Their size differed by arm: a median of 211.5k tokens per step for full FT, 198.5k for LoRA and 225.4k for DT.
  - Per kept token, against full FT: old log-probs, update and sync together take 13.9% less time for LoRA and 23.7%
    less for DT.
  - The update alone takes 19.7% and 27.7% less.
  - LoRA's old log-probs take 4.6% more, and DT's 9.8% less.
  - In raw time per step, the update takes 26.8% less for LoRA and 24.5% less for DT. Whole steps are 12.5% and 6.7%
    shorter.
  - Rollout and answer-check times depend on what each policy wrote, not on the method. DT wrote 363k tokens a step,
    against 354k for full FT. Answer checking runs single-threaded, because math-verify's timeout uses
    `signal.alarm`, which does not work in threads.
- **Memory.** Peak torch memory is for the whole process, and the vLLM engine runs inside it. The screen, which ran
  the same layout with no training, peaked at 7.2 GB.
  - Against full FT, LoRA uses 47.6% less peak memory and DT 36.2% less.
  - The settings were chosen so that full FT fits in 22 GB: one rollout per forward/backward pass, accumulated into
    one update per step (`micro_rows: 1`), and vLLM at 22% of the GPU. With 2 rows and 30%, full FT ran out of memory
    in step 2 (`pilot4_full_oom.json`).
- **Storage.** For comparison, the paper's released 0.5B GRPO mask file is 0.457 MB (`dt_paper_size_threshold.md`
  §3).
- Weight sync took at most 0.041 s per step in every arm.

**The DT mask.**
- It started with 192,130 of 104,595,456 gate weights deleted (0.1837%) and ended with 195,237 (0.1867%). That is
  0.0395% of all weights.
- Summed over the 40 steps, 45,649 per-step flips went to deleted and 42,542 back (a weight can flip more than once),
  a net change of +3,107. 9.0% of mask logits changed.
- The mask is nearly frozen by about step 30. By 10-step block the flips are 59,829 / 20,125 / 6,586 / 1,651 (68% in
  steps 1–10), and by step 40 only 0.21% of the probed mask logits get a gradient. The alpha ramp the paper spreads over
  150 steps is squeezed into 40 here, so a longer rerun should scale `alpha_steps` with its length.
- The paper's Table 7 gives 0.0393% (earliest saved) to 0.0405% (final) for its 0.5B GRPO run
  (`dt_paper_size_threshold.md` §3). Our starting share, 0.0389%, comes from eta and the prior, so a match after 40
  steps says little about what DT learns.

**Weight sync check (all pass).** Each arm changes the trainer's weights, then measures the sampler/trainer gap (k3)
before the change, without a sync, and after a sync.

| arm | before | unsynced | synced | unsynced / synced | synced / before |
|---|---|---|---|---|---|
| full FT | 0.0009 | 2.40 | 0.0007 | 3,249x | 0.8x |
| LoRA | 0.0007 | 14.5 | 0.0079 | 1,829x | 11.4x |
| DT | 0.0008 | 7.37 | 0.0038 | 1,917x | 5.0x |

- For LoRA and DT, the synced gap stays above the "before" gap. It is inside the check's tolerance (10 x before +
  0.05), but the check alone does not show a perfect sync.
  - LoRA's check uses a deliberately large random B, so the bf16 rounding of W + ΔW is a likely cause. The training
    run shows the opposite problem at the small ΔW of a real update (see the retained share above).
- In the training run, LoRA's sampler/trainer mismatch stayed flat (10-step means 0.00076, 0.00076, 0.00074,
  0.00073). At this update size that does not show whether the sync worked; the sync check above and the fake-engine
  tests check the wiring.
  - It sits a little above full FT's (mean 0.00075 against 0.00056) from step 1 on, when B = 0 and the merged weights
    equal the base. So that gap comes from the trainer's numerics, not from the sync.
- On CPU, `test_lora_rl.py` checks the wiring with a fake engine: the merged weights under Hugging Face names after
  every step and after a resume, and the check failing when the engine ignores a sync. Those tests' fake engine
  holds fp32 weights, which is why they could not see the bf16 loss; the new retained-share test uses a bf16 engine.

## 3. What this shows and what it does not

It shows:
- All three methods run in G10's loop on one L4 with the vLLM sampler, and the sampler gets the weights the
  trainer sends. For LoRA those are the merged weights. In bf16 a small update shows only in part: the merge keeps
  21% of LoRA's (now logged), and the trainer's bf16 forward rounds the adapter's output too.
- Peak memory, vLLM included, is 36% lower for DT and 48% lower for LoRA than for full FT.
- Per kept token, DT's and LoRA's own work per step (old log-probs, update, sync) took 23.7% and 13.9% less time
  than full FT's. That gap mixes the method with full FT's fp32 master copies and with differences between
  containers, so it is not a clean speed result.
- On the training problems, full FT gains most (+6.3 points from step 1 to steps 31–40), then DT (+4.7), and LoRA
  barely moves (+0.6). In 40 steps none of it shows up in held-out reward.
- No measurable held-out gain, and no forgetting by the bits-per-byte half of the lab's rule on G5 held-out v1, at
  step 40. DT's bits per byte rose 0.21%, and full FT's and LoRA's moved by less than 0.0001.

It does not show:
- That any method improves held-out reward. That needs more steps and a stronger held-out test: more problems, more
  samples per problem, or held-out problems screened to the same difficulty band.
- Which method is better. Each arm runs at its own lr, full FT's and LoRA's are probably low, and there is one seed.
  The next runs would be LoRA at 1e-4 or more and full FT at 5e-6, on the pool after #914.
  - The rerun should also scale DT's `alpha_steps` with its length, repeat the forgetting check at its end, screen
    the held-out set to the same difficulty band, and add a second seed if the budget allows.
- Anything at capstone scale. The paper's own 0.5B result puts DT 1.37 points below full FT (Table 1). This run
  cannot resolve a gap that small.
- That no method forgets over a real run. Forgetting is measured now (§2), but after 40 small steps. Of design task 2's
  other columns, token entropy and a split of failure reasons (the math checker records none) are still open.

Team 10's k5 GRPO run (SmolLM2-360M on GSM8K, saitej123#195) found the same: full FT at lr 1e-6 gave no measurable
held-out change in 100 steps. That note was later moved out of this branch (commit `68905fde`).

## 4. Data caveat

The run used pool v1. That is from before Team 1's #914 update, which leaves out the hits from Team 9's v3 check
(#909: 608 docs, 584 MATH test and 24 MMLU-Pro test).
- Of our problems, 2 of the 439 training and 2 of the 256 held-out are among those 608. All four match MATH test
  items.
- `report.py --v3-drop-list` prints this, given #914's `rl_math_pool_v1_v3_drop_list.json` (sha256 `d164efa2...`).
- The trained states are kept locally (not in the repo). They were scored only for bits per byte on G5 held-out v1
  (§2), not on any benchmark.
- A rerun should use the pool after #914 (108,638 rows, sha256 `43a7fc0e...`).

## 5. Reproduce

```bash
cd teams/10-post-training/rl-loop/pilots/grpo_dt_compare_20261129
python build_tasks.py rl_math_pool_v1.parquet DATA      # sha256 of the outputs must match data_sha256.json
cp ../../../results/grpo_full_lora_dt_compare_evidence/instruction.txt DATA/
export G10_GRPO_DATA=$PWD/DATA G10_GRPO_HOME=$PWD/local G10_GRPO_CAP_USD=8
modal run modal_app.py::weights
modal run modal_app.py::screen --run-id screen1        # writes DATA/train_ids_screened.txt
modal deploy modal_app.py
python launch.py spawn main3 --steps 40 --eval-every 10 --eval-k 2 --budget-h 1.65
python launch.py collect main3
python report.py
```

The forgetting check needs the step-40 states from the Modal volume (`runs/main3/<arm>/state/`):
`python forgetting_models.py --base <Qwen2.5-0.5B folder> --run <main3 folder> --out <dir>` builds the four model
folders and prints `forgetting_models.txt`. Its docstring has the `evaluate.py` command that writes each
`forget_<arm>.json`.

After the run, `launch.py` was changed in two ways:
- It now writes its spend reservation before the first arm starts.
- Each arm's Modal timeout is now its budget plus 15 minutes, so the reservation covers the worst case of
  in-container time. Container start-up is billed on top (§6).

main3 itself ran with a 3-hour timeout per arm. All three arms finished their 40 steps inside the 1.65-hour budget.

Tests, from `teams/10-post-training`:
`python -m pytest rl-loop/test_lora_rl.py rl-loop/pilots/grpo_dt_compare_20261129/test_compare.py -q` (20 passed),
and #202's `rl-loop/test_lora_sync_guard.py` (20 passed).

## 6. Cost

About $6.19 on Modal: in-container time at list price (L4 + 4 CPU + 16 GiB, $1.12/h).
- The three main arms cost $4.62: full FT $1.62, LoRA $1.45, DT $1.55.
- The rest went on pilots, a memory test, the screen and two stopped launches.
- $0.47 of the total is estimated, for runs stopped before they reported.
- Container start-up and the weights download are not counted (`spend.jsonl`).
