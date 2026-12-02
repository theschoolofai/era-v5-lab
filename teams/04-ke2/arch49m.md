# Design task 4: architecture discovery at 49M (free-GPU screen)

Four architecture changes on the 49M KE2 model, screened one change at a time against the same base at two seeds: an
n-gram memory on the input side (n = 2, 3, 4), attention across earlier layers' outputs, a shared multi-token-prediction
block, and vocabulary dropout rates.

**Measured.** The **shared MTP block** is the only arm below base at both seeds (-0.029 and -0.040 bits per byte at 30M
tokens), at 0.61x and 0.64x of base's tokens/s and with 1.1 GB more peak memory; the speed and memory cost is part of
that result, and whether the bits-per-byte drop is worth it is for TSAI to decide. The n-gram memory (n = 2, 3, 4) and
attention across earlier layers are above base at both seeds; of the vocabulary dropout rates, today's 5% is lowest.

**What these arms are.** Team 4's own implementations in `teams/04-ke2/src/arch49m/`, patched into Team 5's
`train_week2.py` per process; they are not #1196's stage-0 config switches, and these numbers do not score #1196's
configs. The differences: the n-gram table here has 65,536 rows (#1196: 16,384); attention across earlier layers here
is a softmax over depth with one learned query per layer (#1196: DenseFormer-style learned weights); the shared MTP
block here runs 2 depths, t+2 and t+3 (#1196: 1 depth, t+2).

## Setup

| | |
|---|---|
| Model | #1098's u49m (`teams/05-architecture/configs/arms/ke2_arch49m/base.yaml` -> `ke2_units/u49m_screen.yaml`): 6 layers, width 384, 8 routed + 1 shared experts top-2, KAS v2 input and head, p1536 (131,072 ids), Muon 0.006 on 2D / AdamW 0.001 on 1D, WSD, fp32, batch 8 x 1,024; base 60,275,617 parameters |
| Head | Team 4's fold head (#1069/#1070: exact, same `state_dict` as `KASHead`) for every run; on the cloud GPU it measured 2.35 s/step against 3.00 for the gather head |
| Budget | the #1098 screen settings for this model: 30M tokens (3,663 steps), held-out bits per byte at 10M / 20M / 30M, a run stops at 20M if it is more than 0.004 bpb behind base at the same seed (`killed_20M`, a negative result). Base and the dropout arms are exempt and keep their checkpoints |
| Text | Team 3's public stand-in (the #1098 screen's text), 200 MB, 29,382 documents, sha256 `557d6a1f988c038fa7bd572dec1048402b8b7c369e1f8dec1321cd5287813c81`, the same file in every session; held-out: heldout_v1 (1,059 documents) |
| Seeds | 1234 and 1235, the same data order per seed in every arm |
| Where | seed 1234: a Kaggle session with two cloud GPUs (`results/arch49m/kaggle_seed1234`); seed 1235: a second Kaggle session, two cloud GPUs (`kaggle_seed1235`); `ngram4` both seeds: one laptop GPU (`local_laptop_gpu`), because each Kaggle session's 12-hour limit left no room for it (both sessions logged "not starting it") |
| Config path | the runs used `configs/arms/ke2_arch/base.yaml`; it moved, unchanged, to `ke2_arch49m/base.yaml` because #1196 (merged 2 Dec) uses `ke2_arch/` for its own arms. The recorded paths in `results/` and the smoke log are the original ones |
| Code | `teams/04-ke2/src/arch49m/` (arms, runner, n-gram / depth-attention / shared-MTP modules, screen driver); Team 5's `train_week2.py` runs unchanged, patched per process |

Arms, each one change from base: `drop00`, `drop10`, `drop20` (vocabulary dropout on `tok_u` 0 / 10 / 20%; base is
KASHead's 5%); `ngram2`, `ngram3`, `ngram4` (hashed n-gram table 65,536 x 64 and a zero-initialised projection added
to the input embedding, +4.2M parameters); `layerattn` (every block reads a softmax mix of all earlier residual states,
one learned query per layer, +2,688 parameters); `mtp` (one shared dense block reused at 2 depths, predicting t+2 and
t+3 through the main KAS head, loss weight 0.3, +1.57M parameters).

## Results

Bits per byte on heldout_v1 (lower is better); delta = arm minus base at the same seed.

| Arm | Seed | Status | bpb 10M | bpb 20M | bpb 30M | delta 20M | delta 30M | tokens/s vs base | peak GB | optimizer share |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 1234 | complete | 1.4666 | 1.3672 | **1.2181** | | | 1.00 | 3.66 | 0.083 |
| base | 1235 | complete | 1.4653 | 1.3779 | **1.2484** | | | 1.00 | 3.66 | 0.085 |
| drop00 (0%) | 1234 | complete | 1.4672 | 1.3827 | 1.2304 | +0.0155 | +0.0123 | 0.92* | 3.62 | 0.084 |
| drop00 (0%) | 1235 | complete | 1.4639 | 1.3825 | 1.2505 | +0.0046 | +0.0021 | 0.91* | 3.63 | 0.086 |
| drop10 (10%) | 1234 | complete | 1.4724 | 1.3812 | 1.2316 | +0.0140 | +0.0135 | 1.00 | 3.66 | 0.080 |
| drop10 (10%) | 1235 | complete | 1.4694 | 1.3776 | 1.2528 | -0.0004 | +0.0044 | 1.00 | 3.66 | 0.082 |
| drop20 (20%) | 1234 | complete | 1.4816 | 1.4000 | 1.2925 | +0.0328 | +0.0744 | 0.92* | 3.66 | 0.083 |
| drop20 (20%) | 1235 | complete | 1.4786 | 1.3894 | 1.2737 | +0.0114 | +0.0253 | 0.91* | 3.66 | 0.082 |
| ngram2 | 1234 | killed_20M | 1.4820 | 1.3902 | | +0.0230 | | 0.92* | 3.71 | 0.088 |
| ngram2 | 1235 | killed_20M | 1.4820 | 1.4002 | | +0.0223 | | 0.90* | 3.71 | 0.090 |
| ngram3 | 1234 | killed_20M | 1.4810 | 1.3906 | | +0.0233 | | 0.98 | 3.71 | 0.090 |
| ngram3 | 1235 | killed_20M | 1.4851 | 1.3978 | | +0.0198 | | 0.99 | 3.71 | 0.088 |
| ngram4 | 1234 | complete (laptop GPU) | 1.4745 | 1.3787 | 1.2298 | +0.0115 | +0.0116 | n/a | 3.71 | 0.046 |
| ngram4 | 1235 | complete (laptop GPU) | 1.4838 | 1.3934 | 1.2619 | +0.0155 | +0.0135 | n/a | 3.71 | 0.045 |
| layerattn | 1234 | killed_20M | 1.4598 | 1.3715 | | +0.0043 | | 0.90* | 3.78 | 0.087 |
| layerattn | 1235 | complete | 1.4667 | 1.3761 | 1.2599 | -0.0018 | +0.0115 | 0.88* | 3.78 | 0.084 |
| **mtp** | 1234 | complete | 1.4491 | 1.3173 | **1.1887** | **-0.0499** | **-0.0294** | 0.61 | 4.80 | 0.054 |
| **mtp** | 1235 | complete | 1.4542 | 1.3562 | **1.2080** | **-0.0217** | **-0.0404** | 0.64 | 4.80 | 0.055 |

\* Ran on each session's second GPU, which was about 8% slower than the first for every arm (`drop10` on GPU 0: 1.00x
base; `drop00` and `drop20`, identical in cost, on GPU 1: 0.91x to 0.92x). Speed ratios marked * are mostly that GPU;
the arms' own cost is in the parameter counts and, for `layerattn`, 2 to 3% after that correction.
`ngram4` ran on another GPU, so only its bits per byte is comparable (same text, data order, config, seed, fp32).

Three-group breakdown at 30M, MTP against base (seed 1234 / 1235): English 1.7221 / 1.7341 against 1.7397 / 1.7554;
code 2.9962 / 3.1039 against 3.1062 / 3.2635; Indic mean 0.8431 / 0.8521 against 0.8650 / 0.8811. MTP is better in every
group at both seeds; the largest gain is on code.

## Reading, per method

* **Shared MTP block: below base at a fixed token budget, at a speed cost.** -0.029 and -0.040 bpb at 30M, below base at
  10M and 20M too,
  in every group, at both seeds. Both deltas are larger than the change between the two base seeds' 20M points (0.011)
  but the base seeds differ by 0.030 at 30M, so the paired per-seed deltas are the evidence, not the absolute numbers.
  Cost: 0.61x to 0.64x of base's tokens/s (three vocabulary-wide heads per step, 36 to 39% slower) and +1.1 GB peak
  memory. At equal tokens it is lower; at equal compute it is not measured: base would see about 1.6x the tokens in the
  same time. Whether the drop is worth the cost is TSAI's call.
* **Vocabulary dropout: 5% (base) is lowest.** 0% is worse at both seeds (+0.012, +0.002), 10% worse (+0.014, +0.004), 20% clearly
  worse (+0.074, +0.025), getting worse with more dropout. Bits per byte does not measure what dropout is for (new and
  rare units); the new-unit tests on these checkpoints answer that.
* **n-gram memory on the input side (n = 2, 3, 4): above base at this scale.** Worse than base at both seeds and every
  order: n = 2 and 3 stopped at 20M (+0.020 to +0.023), n = 4 ran to 30M and stayed +0.012 / +0.014 behind, with 4.2M
  more parameters. Larger n hurt less, but none reached base.
* **Attention across earlier layers: above base at this scale.** +0.0043 at 20M at seed 1234 (just past the 0.004 kill
  line) and +0.0115 at 30M at seed 1235. Its zero-initialised queries start as a plain mean of the earlier states,
  unlike base's residual stream; a residual-preserving initialisation is the variant worth trying next.

## What this screen cannot tell

* 30M tokens against the protocol's 100M to 500M; a gain at 30M can shrink or grow later.
* Two seeds; the two base runs differ by 0.030 bpb at 30M (data order is seeded), so only paired per-seed deltas mean
  much; no confidence interval.
* fp32 on the cloud GPUs, not the main run's bf16; one size (49M) and depth (6 layers); one mixture (the public stand-in, not
  the staged training bundle).
* The fold head is used throughout, so base here is not bit-identical with #1098's gather-head A0.
* Killed runs have no 30M number: the kill rule saves compute, and `ngram2`, `ngram3` and `layerattn` at seed 1234 end
  at 20M.
* MTP's speed cost is measured on the cloud GPU with today's fold head; a fused head kernel or a shared fold per step for all
  depths would change it.

## Files

* `results/arch49m/kaggle_seed1234/`, `kaggle_seed1235/`: each session's `screen.json` (every run's status, bpb and
  groups at each point, s/step, tokens/s, bytes/s, peak GB, optimizer share, final model sha256, input sha256s),
  `screen.md`, `kaggle_screen.log`, per run `metrics.jsonl`, `summary.json` (complete runs), `manifest.json`,
  `arch_arm.json`, `optim_time.jsonl`, and the runner's log (`ngram4-*.log` shows the time decline).
* `results/arch49m/local_laptop_gpu/`: the two `ngram4` runs (see its README).
* Checkpoints of base and the dropout arms (8, about 0.5 GB each) are kept privately, outside the repo; sha256:
  `base-1234.pt` `cb380a5f600afc0bbe3a539c00985e61785e148f6340f6e19284bc8b93b7a6b2`
  `drop00-1234.pt` `7911a4bbbefae62333338211ddea8c57115d5cf41b666aa0b75bc4ce76eabc7d`
  `drop10-1234.pt` `0d4bfa958b7ca6fe6697742264024b0de45411a982e98563c70630dbf6b35ffc`
  `drop20-1234.pt` `84e28c5da82240c72279320d916be682f15fb8bd843eb219b69df3629df9b9cc`
  `base-1235.pt` `ca8ee0c25a2baf8c689707033c7b7df768cd7eccef1e691c1c9b05fcd8aa9832`
  `drop00-1235.pt` `4270e2e1c887ae881222abd19bdd4eb36603c11943a33b446273336071ce63a6`
  `drop10-1235.pt` `e4e8b940df8a85b26acd137e16180e7b688c3be48de9b7e5459efa543cf60cf9`
  `drop20-1235.pt` `531be7a4d80bbbc81f16e133092cc86aa6467375937b95a1044c6a9e98162c6b`
* CPU smoke of every arm through the runner: `jobs/evidence/2026-12-01-arch49m/smoke.log`.
