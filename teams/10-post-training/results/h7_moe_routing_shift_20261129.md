# H7: MoE routing shift under full fine-tuning, LoRA and DT (stand-in, 29 Nov 2026)

**Question.** Does SFT move the top-2 expert choice of a Team 5 MoE when the router weights are frozen, and does the
method (full fine-tuning, LoRA, DT) change how much?

**Answer.** Freezing the router does not hold routing still. After 120 SFT steps every frozen-router arm changed the
top-2 expert set on 14.6% to 19.8% of (token, layer) pairs. Training the router adds only 8% to 9% of the shift. Most
of the shift is shared across methods: DT and LoRA reroute the same tokens to the same new experts. DT moves routing
least at equal fit, by 1.5 to 2.9 points of about 16.

Evidence level: one 24.7M stand-in, two seeds per arm, CPU fp32. No magnitude here is an estimate for the real model.

## Setup

| Item | Value |
|---|---|
| Model | Team 5 `b_small` stand-in: 24.7M parameters, 4 layers, d128, 16 routed + 1 shared experts, top-2, `bias_gamma` 0, loop dispatch |
| Training | `capstone/sft_g5.py` loop, 120 optimizer steps x 16 Dolly rows, micro-tokens 4096, warmup 10, cosine to 0.1, AdamW (0.9, 0.95), clip 1.0, fp32 |
| Arms | `full_rt` (code as shipped, router trains, lr 3e-4); `full_fr` (same, router frozen); `lora` (rank 16, q/k/v/o and expert gate/up/down, lr 1e-3); `dt` (`g5_mlp` masks, `--dt-unseen official`, lr 1e-3) |
| Seeds | 1 and 2 (batch order identical across arms within a seed) |
| Probes | PD: 64 Dolly eval rows, 7,599 tokens. PH: 59 pre-training documents, 14,203 tokens |
| Metric P1 | share of (token, layer) pairs whose top-2 expert set differs from the base model (final deployable weights: LoRA merged, DT baked) |
| Intervals | paired row bootstrap, 1,000 resamples |
| Revision | Team 10 code at `96ce3a36`; Team 5 model code pinned at `ae4c03d` |

## Results

Router frozen or trained (full fine-tuning, PD, final state):

| | seed 1 | seed 2 |
|---|---:|---:|
| P1, router trained (`full_rt`) | 0.2072 | 0.2139 |
| P1, router frozen (`full_fr`) | 0.1879 | 0.1978 |
| difference, paired 95% interval | 0.0193 [0.0155, 0.0229] | 0.0161 [0.0133, 0.0186] |
| P1 with only the trained router swapped into the base | 0.0624 | 0.0581 |
| fit gained by training the router (nats) | 0.0017 | 0.0008 |

Training the router accounts for 0.0161 to 0.0193 of a 0.207 to 0.214 shift (8% to 9%). The rest arrives through the
hidden state that feeds a frozen router.

All frozen-router arms (P1, final state):

| Arm | PD seed 1 / 2 | PH seed 1 / 2 | Layer 3 set flip, PD seed 1 / 2 |
|---|---|---|---|
| full, router frozen | 0.188 / 0.198 | 0.174 / 0.205 | 0.328 / 0.348 |
| LoRA | 0.167 / 0.170 | 0.155 / 0.166 | 0.327 / 0.348 |
| DT | 0.146 / 0.146 | 0.127 / 0.140 | 0.324 / 0.320 |

Method difference at equal fit (f* = DT's final fit; PD; paired 95% interval):

| Pair | seed 1 | seed 2 | Reading |
|---|---|---|---|
| full (frozen) − LoRA | 0.0109 [0.0075, 0.0139] | 0.0034 [0.0002, 0.0065] | not separated (seed 2 difference is below full's seed gap) |
| full (frozen) − DT | 0.0289 [0.0256, 0.0319] | 0.0184 [0.0147, 0.0222] | DT lower |
| LoRA − DT | 0.0180 [0.0151, 0.0212] | 0.0150 [0.0119, 0.0180] | DT lower |

DT's layer 0 is bit-identical to the base at every checkpoint: DT changes only expert weights, so nothing upstream of
the first router moves. Most of DT's advantage is that one layer.

Shared shift (exploratory, found after the preregistered endpoints; layer 3, PD, final state):

| | seed 1 | seed 2 |
|---|---:|---:|
| DT layer-3 set flips | 2,464 | 2,428 |
| share of DT flips that LoRA also flips | 88.84% | 91.68% |
| where both flip, same new expert pair | 96.35% | 96.50% |
| DT and LoRA agree on the final layer-3 set | 91.39% | 90.84% |

A random weight change of the same norm gives 11% to 13% of the learned flips for full and LoRA. The direction of
learning moves routing; the method changes it at the margin.

Instrument checks (all 8 runs pass): the same weights routed twice agree exactly; the MoE output rebuilt from the
captured picks matches the module to 1.9e-6; step-0 routing equals the base for full and LoRA; a save and strict
reload reproduces routing exactly. Six of the eight runs were rerun: LoRA and DT bit-identical, full fine-tuning
within 0.0003 of P1.

## What follows for G10

1. The full arm of `sft_g5.py` trained the routers while the recipe says "frozen router". PR
   [#197](https://github.com/saitej123/era-v5-lab/pull/197) adds the freeze, a router checksum and a `--log-routing`
   probe. It was merged into `g10-week5-post-training` and then moved to a separate PR by commit `68905fde`, so it is
   not in this branch at `0a5e4dc8`.
2. Routing before and after each SFT arm should be a required output of the real SFT job, and RL should take its
   reference routing from the post-SFT weights, not the base.
3. Do not write "method X is safer for routing". What the data supports: on the stand-in DT moved routing least at
   equal fit, by 1.5 to 2.9 points of about 16, and no method kept routing fixed.

## Not measured

- Any quality effect of the rerouting; whether it helps or hurts.
- A DT arm under `--dt-unseen keep`; any learning-rate or step-count variation.
- The output-rebuild check on trained states (base state only, one batch of 34 rows).
- Sampling noise of the fit (128 rows) inside the f* intervals.

## Does not transfer

- Scale and depth: 4 layers. The shift grew with depth here (about 10% in layer 0 to 33% in layer 3 for full), so a
  deeper model can be worse in its late layers.
- Distance of the SFT data from the base: the stand-in scores 6.92 nats per token on Dolly against 3.53 on its own
  pre-training data. The real model's SFT data is likely closer to what it knows.
- The base router: immature and unbalanced (1 to 2 dead experts per layer, one expert with 45% of picks).
- Precision and engine: fp32 CPU loop dispatch against bf16 GPU batched experts. Near-tie flips grow in bf16.
- `bias_gamma` is 0 here. With a load-bias buffer, routing also depends on that buffer and its config value.

What transfers: the code fact about the full arm, the structural fact that only parameters upstream of a router can
move it, and the list of what the SFT job must log.

## Reproduce

Analysis code is not part of this repository. SHA-256 of the files that produced these numbers:

| File | SHA-256 |
|---|---|
| routing instrument (`h7_routing.py`) | `4216bdf73ca5fe14acbe0f6ef14dd48cea80c759d5e5049d170dad547a5436ab` |
| tables (`h7_analyze.py`) | `313606cfb848d2f19b59b26ee1233b2e803905ca18b7712a0b66f385a16f0e2a` |
| aggregate (`RESULTS_H7.json`) | `dd574dbbb8e5edd567d3f2d06b9684795c154688a42346c8a8fd865881710220` |
| preregistration | `21612fd369fb0857816778f3f1b2711d36111693ef4407087b92d67ff7bf85bb` |

Per arm and seed: `python h7_routing.py --arm {full_rt,full_fr,lora,dt} --seed {1,2} --steps 120 --batch 16 --threads 2 --out runs/<arm>_s<seed>`.
The layer-3 overlap table was recomputed from the saved `picks_final.npz` probability arrays (top-2 set per token,
layer 3, PD) on 30 Nov 2026 and matched to the second decimal. Compute: about 17 CPU minutes in total, no paid spend.
