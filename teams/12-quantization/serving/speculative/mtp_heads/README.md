# MTP draft heads on a frozen Llama-3.2-1B: a t+2 head of Team 5's design against a DeepSeek-style module

Sourav Dhar (@sourav-dhar), Team 12 rotation. A follow-up to [`../README.md`](../README.md) ("What an MTP test on our
model would need", item 2: a first test in PyTorch of how often an MTP head's guess is the model's own greedy token,
which bounds the speed-up before any runtime work), for G12 lead item 8 and Team 6's lead item 7.

**Proxy results, not a production claim.** Our model has no checkpoint with an MTP head (dry run 2: `mtp: false`), so
this runs the test on a public model of about our size, Llama-3.2-1B (base), frozen, with draft heads trained after the
fact on the same data and token budget. It trains no model, only draft heads on a frozen one, so it is not an
architecture result under TSAI's protocol (49M to 100M parameters, 100M to 500M tokens, 2 seeds) and does not answer
the prediction-block arms of Team 5's design task 6 or Team 4's design task 4. What it can say is how these heads
compare on this model and machine, and what acceptance a draft needs to pay for itself here; how that carries over to
our model depends on what a draft costs there (section 2).

- **A, a head of Team 5's design** (`teams/05-architecture/harness/week2/model.py`, `mtp_head`): one
  `Linear(n_embd, vocab)` on the last hidden state h_t, for token t+2. Here it is started from the base output head
  and trained on a frozen model, so it is not Team 5's head (theirs starts from PyTorch's default init and trains with
  the model only when `mtp_weight > 0`, an open choice that is 0 in `configs/runtime.yaml`). Medusa's heads
  (arXiv 2401.10774, section 2.1.1) are the closest published kind: the same output matrix started from the model's
  head, plus a residual SiLU layer.
- **B, DeepSeek-style, simplified:** h_t and the embedding of token t+1, each RMS-normed, concatenated and projected
  back to width d, then a block and the model's own output head, as in DeepSeek-V3's MTP module (its technical
  report, section 2.2). Differences: B's block is a SwiGLU MLP of width 2d where DeepSeek-V3 has a transformer block,
  W_p starts as [I, 0], and B is trained on a frozen model, so no t+2 gradient reaches the trunk.
  Without attention, B is also not the "nextn" layout that llama.cpp's `draft-mtp` reads.
- **Bh, an ablation:** B without the next token (its embedding input is zero, so that half of W_p stays at zero).

**In one minute** (Apple M6 32 GB, PyTorch on Metal, greedy, batch 1, one draft token per step, 32 held-out prompts of
128 tokens, 128 new tokens each)

- **With every head at the same learning rate (1e-3, seed 1234), the head that also sees the next token is accepted
  most often:** A 23.4% of drafts, Bh 28.0%, B 39.7% (B's second seed: 41.0%). In this run the next token adds 11.8
  points, and B's module without it, in place of A's own matrix, adds 4.5. These are one seed each and untuned
  learning rates.
- **A's learning rate matters about as much (12.1 points):** at 1e-4 (2 seeds) A's drafts are accepted 11.3% and
  11.4% of the time, half of its 23.4% at 1e-3. So B against A at 1e-4 (3.5 times) overstates the design gap; at
  one shared rate it is 1.7 times. A's best rate was not searched for (Medusa's appendix B.3 uses 2e-3 for its heads,
  with 5e-4 for a backbone trained alongside).
- **Only B makes decoding faster here: 1.06× and 1.08×** (95% bootstrap over prompts: 1.03 to 1.09 and 1.05 to
  1.12). Bh gives 0.97× (0.95 to 1.00); A gives 0.86× at 1e-3 and 0.78× and 0.80× at 1e-4.
- **On this machine a one-token draft that costs what B's does, or A's in bf16, needs about 26 to 31% acceptance to
  break even.** One checking step (the draft, then the base model on [x_{t+1}, draft]) costs 1.30 to 1.31 plain
  steps with B, so speed ≈ (1 + acceptance) / 1.31. A's step costs 1.40 to 1.43 because its matrix runs in fp32
  here; with the same matrix in bf16 it costs 1.26 (and A's speed at 1e-4 rises to 0.88×), so fp32 accounts for all
  of A's extra cost.
- **The speculative text is plain greedy's except where one path has an exact tie:** in bf16 on Metal it differs
  on 17 of 32 prompts, the same 17 at the same positions for all eight evaluations; at every first difference at
  least one of the two paths has its top two logits exactly equal. In fp32 on the CPU, none of the 32 prompts
  differ (section 3).
- **What it suggests for a test on our model (proxy, not a decision):**
  - Heads added after training need no `mtp: true` run, so A, Bh and B could be tried on dry run 2's checkpoint once
    its weights are available here. `mtp_heads.py` would need an adapter first: it loads a Hugging Face Llama and uses
    its KV cache, and Team 5's model is its own class (KAS input and head) with no KV cache.
  - The draft costs will differ there. Dry run 2 uses the KAS head (`configs/arms/dryrun2.yaml`: `head_mode:
    kas_v2`; about 9.6M weights: `W_out` 512 × 2,048, `tok_u` 131,072 × 64 and a unigram bias). Team 5's `mtp_head`,
    though, is a dense `Linear(512, 131,072)` whatever the head mode: 67.1M weights, more than the about 34M active
    trunk weights a decode step reads (T2 shape: 8 layers, 2 of 16 experts plus 1 shared, expert width 768). So on
    weights read, design A as it stands would cost more than a plain step there. B and Bh reuse the model's own (KAS)
    head, whose share of a step is not measured.
  - For scale: DeepSeek-V3, trained with its module from the start, reports 85 to 90% acceptance of the second token
    and 1.8 times the tokens per second (section 5.4.3). B's 40% comes from a head added to a frozen 1B model with
    2.9M training tokens.

## Setup

- **Base model:** `unsloth/Llama-3.2-1B` @ 9535bd9b (`model.safetensors` sha256 68a2e4be..., the same as the Hub's
  file), bf16, frozen. It has a tied embedding and output head, vocabulary 128,256, width 2,048, 973M trunk and 263M
  head weights. Llama 3.2 community license; no weights redistributed.
- **Data.**
  - Training: the first 3,000,000 tokens (2,456 documents) of `en-dclm_Part_1/part-00000.parquet` from Team 1's F2
    run B7 (DCLM-baseline-1.0 after benchmark decontamination; `teams/01-data-a/pipeline/f2_full_scale_v1.md`).
  - Held-out: the first 400,000 tokens (313 documents, all from `en-dclm`) of the English lane of Team 1's KE2
    round-2 held-out text (#972).
  - `data-check`: none of the 313 held-out documents is in the training file, counting all 46,211 of its documents
    (sha256 of the whitespace-normalised, lower-cased text).
  - Documents are joined with EOS and no BOS (`add_special_tokens=False`).
  - The text and token ids stay on the machine; `results/` hold the sha256 of both source files and token arrays.
- **Heads.**
  - A: one 128,256 × 2,048 matrix (262.7M), fp32, started from the base output head.
  - B: W_p (2d → d, started as [I, 0], so z = norm(h_t)), a SwiGLU MLP of width 2d whose last matrix starts at zero,
    and 4 RMSNorms (33.6M); embedding and output head frozen and shared.
  - Bh: B's module with a zero embedding input (33.6M counted; 29.4M take part).
  - All three start by drafting the base model's own next token again.
- **Training:**
  - 700 steps of 4 rows × 1,024 tokens: 2,867,200 tokens, about one pass.
  - Cross-entropy on token t+2, with the true token t+1 given to B.
  - AdamW (0.9, 0.95), no weight decay, cosine schedule with 5% warm-up, gradient clip 1.0.
  - Learning rate 1e-4 (A) and 1e-3 (B, Bh, and A in the ablation), not tuned.
  - Seeds 1234 and 1235 for A and B at their own rates; seed 1234 only for Bh and A at 1e-3.
  - Time: B 943 and 979 s, Bh 948 s, A 1,347 to 1,358 s (and 3,063 s for A seed 1235, which shared the Mac with
    another job; that changes its time, not its result).
- **Decoding.**
  - Prompts: the first 128 tokens of the first 32 of the 97 4,096-token slices of the held-out tokens, which start
    mid-document; the last slice is an untimed warm-up of both paths.
  - Plain greedy runs one forward per token.
  - Speculative runs one checking forward per step on [x_{t+1}, draft]. If the draft is the base model's greedy
    token after x_{t+1}, it keeps the draft and the base model's next token after it. Otherwise it keeps the base
    model's own token and drops the draft from the KV cache.
  - The two paths alternate which goes first, prompt by prompt.
- **Measures:**
  - acceptance = accepted drafts / drafts;
  - tokens per forward = tokens after the first / checking forwards;
  - speed = all tokens / all wall time, prompt passes included, with a 95% bootstrap over the 32 prompts;
  - checking step / plain step = (speculative time / checking forwards) / (plain time / plain forwards).
  - Teacher-forced (48 held-out rows of 1,024 tokens, 49,056 t+2 positions; every head given the true t+1): the
    draft against the true t+2 token, and against the base model's own greedy choice for t+2 after the true t+1.
- PyTorch 2.15.0, transformers 5.23.0, Metal (`mps`). The eight evaluations, the divergence checks and the data check
  ran with the committed `mtp_heads.py` (its sha256 checked before and after). The heads A and B were trained by an
  earlier copy whose training code is the same: 26 steps of `train --stop-after 26` with this file's training code
  give both seed-1234 runs' logged losses to the fourth decimal (A 10.0772, B 5.8551 at step 25; that check ran before
  the Bh and bf16 additions, which do not touch A's or B's training path). Bh and A at 1e-3 were trained with this
  file.

## 1 · Results

`python mtp_heads.py report results/*.json`:

| head | seed | trainable | t+2 top-1 (true / base greedy) | acceptance | tokens per forward | plain tok/s | speculative tok/s | speed-up (95% bootstrap) | checking step / plain step | prompts with other text |
|:--|--:|--:|--:|--:|--:|--:|--:|:--|--:|--:|
| A (untrained) |  | 262.7M | 2.0% / 3.6% | 0.1% | 1.001 | 51.9 | 36.2 | 0.697× (0.68 to 0.71) | 1.436 | 17/32 |
| A (bf16 draft) | 1234 | 262.7M | 7.6% / 12.7% | 11.3% | 1.113 | 51.8 | 45.8 | 0.884× (0.87 to 0.90) | 1.258 | 17/32 |
| A | 1234 | 262.7M | 7.6% / 12.6% | 11.3% | 1.113 | 52.0 | 40.6 | 0.781× (0.77 to 0.80) | 1.424 | 17/32 |
| A | 1235 | 262.7M | 7.7% / 12.6% | 11.4% | 1.114 | 50.0 | 39.8 | 0.796× (0.78 to 0.81) | 1.400 | 17/32 |
| A (lr 0.001) | 1234 | 262.7M | 12.4% / 19.7% | 23.4% | 1.232 | 52.1 | 45.0 | 0.864× (0.84 to 0.89) | 1.426 | 17/32 |
| B | 1234 | 33.6M | 22.1% / 36.9% | 39.7% | 1.394 | 52.6 | 55.8 | 1.062× (1.03 to 1.09) | 1.313 | 17/32 |
| B | 1235 | 33.6M | 22.1% / 36.8% | 41.0% | 1.408 | 52.1 | 56.5 | 1.083× (1.05 to 1.12) | 1.300 | 17/32 |
| Bh | 1234 | 33.6M | 13.9% / 22.5% | 28.0% | 1.278 | 51.8 | 50.5 | 0.974× (0.95 to 1.00) | 1.312 | 17/32 |

The base model's own t+1 top-1 on the same rows: 42.6%.

- **Seeds agree** where there are two: acceptance within 1.3 points for B and 0.2 for A, teacher-forced top-1 within
  0.1. The two ablations (A at 1e-3, Bh) have one seed each.
- **Acceptance follows the teacher-forced agreement with the base model's own t+2 choice** (B 36.8 to 36.9% against
  39.7 to 41.0%; A 12.6% against 11.3 to 11.4%) more closely than the top-1 against the real text (22.1%, 7.6%). They
  are not equal: decoding runs on the model's own greedy text, not on held-out text.
- **A in bf16** (the same trained matrix cast to bf16 for decoding) accepts the same 11.3% and costs 1.26 plain steps
  instead of 1.42.
- **Plain speed moves between runs** (50.0 to 52.6 tok/s over the eight), so each speed-up is a ratio within one
  run, with the order alternating per prompt.
- **The Mac went into idle sleep on battery at 10:51 during the first evaluation** (A untrained) and woke at 12:15
  (`pmset -g log`). On macOS `time.perf_counter` does not count sleep, so no prompt's time shows the pause, but prompts
  19 to 23 around it are slower (plain up to 3.4 s against a median of 2.4, speculative up to 4.9 s against 3.4);
  without them that row gives 0.701× instead of 0.697×. The evaluations up to A in bf16 ran on battery, the rest on
  mains power.
- **The untrained A drafts the next token again** (its matrix is the output head), which is accepted only when a
  token repeats. Its row is the cost of drafting with nothing gained: 0.70×.

## 2 · What a draft needs to pay for itself

With one draft per step, speed ≈ (1 + acceptance) / (checking step / plain step); the table gives speed-up =
tokens per forward / checking step to rounding.

- **On this Mac:**
  - B's checking step costs 1.30 to 1.31 plain steps, so it breaks even at 30 to 31% acceptance and is at 40 to 41%.
  - Bh at 28% is 3 points under its line (its step costs 1.31).
  - A in bf16 (1.26) would break even at 26%. A at 1e-3 is at 23.4%, so in bf16 it would be near even (about 0.98×,
    from 1.232 / 1.258; not run).
- **On our model** the costs differ: a dense t+2 matrix like Team 5's `mtp_head` (67.1M weights) is larger than the
  active trunk a decode step reads (about 34M), so A as designed would cost more than a plain step; B and Bh reuse the
  KAS head, whose share of a step is not measured (see "What it suggests" above).
- A faster checking forward (a GPU, a fused runtime) lowers the line for every head; that is not measured here either.

## 3 · Why the speculative text differs from plain greedy on some prompts

Both paths are greedy on the same model, so speculative decoding should return plain greedy's text.
`python mtp_heads.py diverge` decodes each prompt both ways with B (seed 1234) and records the base model's top-2 logit
gap at each first difference:

- **bf16 on Metal** (`results/B-1234.diverge.json`): 17 of 32 prompts differ. At every first difference at least
  one path has its top two logits exactly equal (gap 0.0 in plain greedy on 8 prompts, in speculative on 11, in both
  on 2), and where only one path ties, the other's gap is 0.125. Each prompt's median gap in plain greedy is 0.88 to
  6.4 (median over prompts 2.7).
- **fp32 on the CPU** (`results/B-1234-fp32-cpu.diverge.json`): no prompt differs.
- **The same 17 prompts at the same first positions for all eight evaluations** (2, 2, 5, 5, 8, 13, 17, 21, 25, 28,
  28, 32, 35, 36, 52, 58 and 86 tokens in), from the untrained head (0.1% of drafts accepted) to B (41%). So the
  difference does not depend on what is drafted.
- So on Metal the one-token and two-token forwards give bf16 logits that differ by up to one bf16 step, and at an
  exact tie in one path the argmax goes the other way; it is not a checking error. In 2 cases both paths have an
  exact tie and still pick different tokens, so the argmax's tie-breaking may also differ between the two kernels.
  The fp32 run changes both precision and device, so it does not separate bf16 as such from Metal's bf16 kernels.
- After the first difference the two texts go separate ways, so later positions are not compared.

## What this does not show

- **Our model.** No checkpoint of ours is used, and Llama-3.2-1B with heads added after training is a stand-in. A
  head trained with the model (Team 5's, with `mtp_weight > 0`) may do better than A here; by how much is not known.
- **A tuned comparison.** No learning rate was searched. The ablations have one seed. A at 1e-3 may not be its best
  rate, and B's rate was not tuned either. Every head saw 2.9M training tokens, where A has 8 times B's trainable
  weights.
- **Whether MTP helps training.** Team 5 logs the t+2 loss next to the next-token loss (`configs/config_v1.yaml`);
  this measures drafting only.
- **Other decoding settings:** more than one draft token, draft trees, sampling above temperature 0, batches above 1,
  prompts other than English web text, contexts beyond 256 tokens.
- **Other hardware.** One Mac, PyTorch eager on Metal, one run per head and seed. A GPU or llama.cpp changes the
  step costs, and with them the break-even line.

## Files and rerun

| file | what |
|:--|:--|
| [`mtp_heads.py`](mtp_heads.py) | `prepare` (token arrays and sha256s), `data-check` (held-out documents in the training file), `train` (one head, one seed), `eval` (teacher-forced top-1, timed plain and speculative decoding; `--draft-dtype bf16` for A), `diverge` (top-2 gaps at each first difference; `--dtype fp32 --cpu`), `report` (the table above) |
| [`test_mtp_heads.py`](test_mtp_heads.py) | 31 CPU tests on a tiny random Llama (float64, and float32/bf16 for `train`): speculative decoding returns plain greedy's tokens with always-right, always-wrong and random drafts; counting, the reported totals and the speed ratios on a fake clock; a rejected draft leaves the cache; plain greedy against a no-cache argmax; the teacher-forced targets; B uses the next token and Bh does not; the heads' starting point; checkpoint contents and loading; two real `train` steps |
| [`mutants.py`](mutants.py), [`mutants.txt`](mutants.txt) | 19 planted bugs in the decoding loop, the metrics, the heads, loading and training, each run against the tests: each one is caught. Not covered: the warm-up, the alternating order, the learning-rate schedule and anything that depends on bf16 |
| [`run_all.sh`](run_all.sh) | every run behind `results/` |
| `results/*.eval.json` | per head and seed: training settings, teacher-forced top-1s, decoding totals and `per_prompt` (times, checking forwards, accepted drafts, first difference from plain greedy), versions and data sha256s |
| `results/*.diverge.json` | per prompt: first difference, the top-2 gap there in each path, the median gap in plain greedy |
| `results/data_check.json` | the overlap check |

The checkpoints (1.05 GB for each A, 134 MB for each B) are not committed. `run_all.sh` rebuilds them and every
result in about 2.5 hours on this Mac:

```bash
MODEL=<local dir of unsloth/Llama-3.2-1B @ 9535bd9b> TRAIN=<training parquet> HELDOUT=<held-out parquet> ./run_all.sh
python -m pytest test_mtp_heads.py      # 31 tests, CPU, a few seconds
python mutants.py .                     # writes mutants.txt
```
