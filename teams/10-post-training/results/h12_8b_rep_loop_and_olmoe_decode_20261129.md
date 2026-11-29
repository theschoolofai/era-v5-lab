# H12 repetition loops in 8B SFT truncations, and OLMoE rollout decode on H200 (29 Nov 2026)

Two measurements from saved outputs and one stopped GPU study. Counts only; no completion text is quoted.

## Part 1. Are DT's budget-hit generations long reasoning or repetition loops? (Qwen3-8B surrogate SFT)

**Question.** The DT + markers arm (`dtm`) produces fewer valid replies than tuned full fine-tuning (`full_lo`), and
every invalid reply in both arms hit the token budget. The earlier reading was "longer reasoning". Is it?

**Answer.** No. 34 of 76 invalid `dtm` generations (44.7%) end in a repetition loop, against 4 of 58 (6.9%) for
`full_lo`. A double-budget decode is not expected to close the gap.

Data: saved generations of the 25 Nov Qwen3-8B surrogate SFT runs on H200 (`dtl-h200-main` = seed 1,
`dtl-h200-seed2` = seed 2), 110 held-out test prompts per arm, per-row generation budget 1,538 to 1,824 new tokens.
Every invalid row in `dtm` and `full_lo` has `hit_budget` true.

Loop rule, applied to every invalid generation: take the last 200 whitespace-separated words; `loop` if any 6-word
n-gram repeats 4 or more times, or fewer than half of the 6-grams are unique.

| Run | Arm | Valid / 110 | Invalid | Loops among invalid | Median tail 6-gram uniqueness |
|---|---|---:|---:|---:|---:|
| seed 1 | base | 0 | 110 | 10 (9.1%) | 0.995 |
| seed 1 | DT (no markers) | 0 | 110 | 85 (77.3%) | 0.056 |
| seed 1 | DT + markers | 73 | 37 | 15 (40.5%) | 0.733 |
| seed 1 | full, lr 1e-4 | 71 | 39 | 8 (20.5%) | 0.928 |
| seed 1 | full, lr 1e-5 | 83 | 27 | 3 (11.1%) | 0.959 |
| seed 2 | DT + markers | 71 | 39 | 19 (48.7%) | 0.744 |
| seed 2 | full, lr 1e-5 | 79 | 31 | 1 (3.2%) | 0.964 |
| **both seeds** | **DT + markers** | **144 / 220** | **76** | **34 (44.7%)** | |
| **both seeds** | **full, lr 1e-5** | **162 / 220** | **58** | **4 (6.9%)** | |

What follows:

1. The format gap between `dtm` and `full_lo` is not mainly "reasoning that needed more tokens". Doubling the budget
   would likely widen `full_lo`'s lead: 93.1% of its truncations are not loops, against 55.3% for `dtm`.
2. A budget-hit rate alone cannot tell loops from long reasoning. PR
   [#196](https://github.com/saitej123/era-v5-lab/pull/196) adds a tail repetition-loop flag next to `hit_budget` in
   the generation evaluators (moved out of this branch by commit `68905fde`, see the RL objective report).

Not measured: whether the loops start inside or after the thinking block; a second loop rule (the thresholds are one
choice; the base arm's 9.1% is the false-positive reference); the LoRA arm (the seed-1 run folder holds no generation file for it); the median uniqueness column was not recomputed.
Does not transfer: dense 8B surrogate, not the capstone MoE. Re-check on the real SFT generations before calling this a
property of DT.

## Part 2. OLMoE rollout decode for RL on one H200 (stopped before training)

**Question.** Run `objective_v1` symmetric, asymmetric and GSPO on a real 64-expert bf16 MoE. **Outcome.** No training
step ran. The step-0 regime gate stopped the study twice: 102 of 256 held-out completions (39.8%) hit the 192-token
limit before closing the code block (limit 20%). The arm comparison is as open as before. What was measured is how
rollouts behave on this stack.

Setup: `allenai/OLMoE-1B-7B-0125-Instruct` @ `b89a7c4b` (Apache-2.0, 64 experts, top-8, 16 layers), bf16,
transformers 5.22.1, `hf_batch` sampler, MBPP held-out, 256 rows per process, 192 new tokens, one H200 per call. Four
calls, $0.42 billed.

### 2.1 `generate()` switches the experts to `batched_mm` and runs out of memory

Three processes of 256 rows each all failed in `batched_mm_experts_forward` on an 8.00 GiB request with 44.21 GiB
allocated per process (135 to 138 GiB of 139.81 GiB in use). The decode path copies the expert weights once per (row,
selected expert): 256 rows x top-8 = 2,048 pairs. Pinning decode to `grouped_mm` removed the failure; every later
forward inside `generate()` logged `grouped_mm`. Not tested at small batches, where `batched_mm` may be the faster path.

### 2.2 OLMoE ships `use_cache: false`

As found, `config.use_cache` is false and the generation config does not set it. Forced on, the decode forward input
lengths read 93, 1, 1, … (prompt, then one token per step). The GPU slowdown without the cache was not measured.

### 2.3 Two 128-row decode calls instead of one 256-row call

| Two processes, step-0 evaluation | one 256-row call | two 128-row calls |
|---|---:|---:|
| polled GPU peak | 121.20 GB | 66.83 GB |
| `max_memory_reserved` per process | 55.738 GiB | 30.406 GiB |
| `max_memory_allocated` per process | 40.951 GiB | 27.532 GiB |
| evaluation time | 23.5 s | 32.2 s (+37%) |

Peak memory fell by 45% for 37% more decode time. No backward pass or optimizer state is in these numbers.

### 2.4 Same seed, same process, different samples on the GPU

Repeating the same 64 rows (8 prompts x 8, 96 new tokens) in one process from the same RNG state gave 54 of 64
identical rows in one process and 48 of 64 in the other; first differing token at index 40 or later. On CPU: 64 of 64.
Across two processes with the same seed and weights, 251 / 237 / 202 / 125 of 256 rows were equal at 16 / 48 / 96 /
192 tokens, and no row re-converged; the score vectors still agreed on 252 of 256 problems. The cause (bf16, routing,
grouped GEMM, attention kernels or sampling) is not isolated: there was no fp32 or dense control. Consequence: arms
with the same seed share prompts, not completions, so their step-0 scores understate redraw noise.

### 2.5 GSPO clip in the G10 config

`rl-loop/grpo.py` defaults `clip_eps` to 0.2 and applies it to GSPO's length-normalised sequence ratio. The GSPO paper
(arXiv 2507.18071) clips that quantity at 3e-4 and 4e-4, so 0.2 is 500 times the upper bound. With one update per
batch the ratio is 1 by construction and no clip binds either way. How often either value binds at several updates per
batch was not measured; the paper's values come from a larger model and longer responses.

### 2.6 Why the gate tripped

Only 48 of 256 step-0 rows reached a task assert. 102 were cut at the limit and 99 failed in the model's own top-level
code (80 of them an `AssertionError` from a test the model wrote for itself). Of the 102 cut rows, 62 already held a
complete function before the cut. At step 0 the reward mostly measured "did the model stop after the function"; RL on
it would have been paid first for dropping self-tests.

What follows for the real MoE RL job: check at start-up that generation uses the KV cache and that decode stays on
`grouped_mm`; keep chunked rollout decoding as a memory lever; calibrate the GSPO clip from logged sequence-ratio
quantiles before enabling GSPO; extract only the function (or drop model-written top-level code) before scoring on
MBPP-style prompts.

## Reproduce

Analysis code is not part of this repository.

| Record | SHA-256 |
|---|---|
| OLMoE study aggregate (`RESULTS_MOE_RL.json`) | `861403ce3169eba9b82cfa996955732cda7f4f8bc7232e44cfdf8a1fb5eaff7b` |
| OLMoE preregistration | `3e958f91b9e7973c7815e8b65d8a11c634e3632d3e6194883d34d8a66725815c` |
| seed 1 generations, `dtm` / `full_lo` (`test.gens.jsonl`, first 12 hex) | `afebfe5a9d0a` / `6e3f5d6b51be` |
| seed 2 generations, `dtm` / `full_lo` | `9e71091d2678` / `c44d571380a2` |

On 30 Nov 2026 the loop counts in Part 1 were recomputed from the saved generations with the rule above and matched
every row of the table, and the OLMoE analysis was rerun from the saved per-run files with byte-identical output.
