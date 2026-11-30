# Lab 5 1(b): V4 body + KAS v2 head (bring-up, not final)

**Status: bring-up, not the official 1(b) number.** The shape is reduced to fit a 16 GB card, and the ids are synthetic. The official run needs a lab GPU job at V4's 2B shape, with p1536 data and bpb on `heldout_v1`.

- Model: `models/v4_kas.py`. V4 is [`The-School-of-AI/LLM` @ `2c18402e`](https://github.com/The-School-of-AI/LLM/tree/2c18402e6394de37b7d6b1a1655c7ca878ad377f), unpatched; fetch it with `jobs/fetch_v4.sh`.
  - `Model1B` is the class the 2B run builds (`configs/train_2b.yaml` sets no `model_name`, so `scripts/save_init_model.py` uses `"1b"`).
  - The KAS head replaces V4's `lm_head`. The loss is V4's own: NTP + 0.3 × MTP + aux, with the head shared by NTP and MTP.
- Runner: `jobs/run_v4_baseline_1b.py`, config `configs/v4_baseline_1b.yaml`. The rates are #888's (`perfkit.bench.throughput_rates`).
- Precision is V4's DeepSpeed bf16 mode: bf16 body weights, fp32 master weights, AdamW (0.9, 0.99, eps 1e-10), clip 1.0.

## Bring-up numbers

Setup: RTX 5070 Ti 16 GB; torch 2.14.1+cu130, triton 3.8.0, flash-linear-attention at V4's pin `d792da6`.

Shape:
- hidden 1024, 8 layers (DDDGDDDG), 4 mHC streams, MTP on;
- B = 2, T = 2048, so 4,096 positions = 4,096 scored tokens per step;
- the same synthetic batch every step;
- median of 30 steps after 5 warmup steps;
- run at commit `695389ea`, clean tree (`git_sha`, `git_dirty: false` in each JSON).

| Head | Seed | Step ms | Scored tokens/s | Positions/s | Bytes/s | Peak GiB | Loss first → last |
|---|---|---|---|---|---|---|---|
| kas_v2 | 1234 | 628.8 | 6,514 | 6,514 | 50,895 | 6.75 | 19.42 → 2.93 |
| kas_v2 | 4321 | 628.0 | 6,522 | 6,522 | 51,650 | 6.75 | 19.48 → 3.24 |
| dense (V4 lm_head) | 1234 | 346.8 | 11,811 | 11,811 | 92,281 | 8.25 | 15.59 → 0.73 |
| dense (V4 lm_head) | 4321 | 346.9 | 11,809 | 11,809 | 93,515 | 8.25 | 15.58 → 0.80 |

- **Speed:** the KAS head makes the V4 step 1.8× slower than V4's dense head at this shape. That is the same ratio as on the teams/06 GPT (#967), so the target for 1(c) is the same.
- **Loss:** it falls because the batch repeats, so it shows memorisation, not quality. KAS starts above ln V (19.4 vs 11.8) because the p1536 prior does not match uniform ids.
- **Memory:** KAS uses less peak memory than dense: 6.75 vs 8.25 GiB, from 10.7M vs 134M head parameters.

## Pin run (30 Nov 2026)

The 1(b) pin for Team 4's head checks on #856. The code and config are pinned at commit `4c65fc06`. The four outputs were run there on a clean tree (`git_sha`, `git_dirty: false` in each JSON) and added in the next commit, with no code change.

- Config: `configs/v4_baseline_1b.yaml`, sha256 `d3e97dc2cb8da93a618a0239d9b98072594999c6d0597941f34983fa7530984a`.
- V4 model file `lightninglm/models/recurrence_model_1b_non_rev.py` @ `2c18402e`, sha256 `cfc4d841b01a356f75059ab8f5309a9ee13ea63b512c8bbe743a626549ed5581`.
- Same setup and shape as the bring-up above.

| Head | Seed | Step ms | Scored tokens/s | Positions/s | Bytes/s | Peak GiB | Loss first → last | File |
|---|---|---|---|---|---|---|---|---|
| kas_v2 | 1234 | 627.9 | 6,523 | 6,523 | 50,969 | 6.75 | 19.42 → 2.93 | `pin_kas_v2_s1234.json` |
| kas_v2 | 4321 | 627.7 | 6,526 | 6,526 | 51,677 | 6.75 | 19.48 → 3.24 | `pin_kas_v2_s4321.json` |
| dense (V4 lm_head) | 1234 | 345.7 | 11,849 | 11,849 | 92,580 | 8.25 | 15.59 → 0.73 | `pin_dense_s1234.json` |
| dense (V4 lm_head) | 4321 | 345.6 | 11,853 | 11,853 | 93,868 | 8.25 | 15.58 → 0.80 | `pin_dense_s4321.json` |

- KAS v2 is 1.82× slower per step than the dense head, as in the bring-up. Step times are within 0.3% of the bring-up, and the losses are the same.
- Lab rule 6: the same 41 uncovered parameters with either head, all explained (`passed: true`, nothing unexplained).
- The JSONs include timings and the run path, so a rerun gives other file hashes. Compare the values.

## Lab rule 6: gradient coverage

After one forward and backward pass, 41 trainable V4 parameters have no gradient, with either head. The two lists match. Every one of them is explained in `models/v4_kas.py:V4_NO_GRAD`, and the run fails on any parameter outside that list.

| Parameters | Why there is no gradient |
|---|---|
| `lambda_r_raw`, `memory_ln.*`, `memory_gate_proj.*` | The memory injection runs only with `prev_memory_stream`, and V4's `train.py` passes `None`. |
| **DeltaNet `b_proj.*`, `gk_proj.*` (beta and decay gate), all 6 DeltaNet layers** | **V4 finding.** On CUDA, V4 computes them with `fused_beta_gk_proj_triton` (`lightninglm/kernels/triton_fused_proj.py`). That is a forward-only Triton kernel with no autograd backward, so these projections never train in V4 as it is. With the kernel switched off (V4's torch path), they get gradients. |
| GSA indexer `W_Iq`, `W_Ik`, `W_Iw`, `gate_bias` (2 GSA layers + MTP block) | These only pick the top-k keys (`fused_indexer_topk`). The selection is not differentiable, and V4 has no indexer loss. |

1(b) keeps all three, because V4 stays unpatched. The DeltaNet one goes to TSAI through the Team 6 lead (Raj H), as the TSAI review on #995 asked, since it affects the main run.

## Reproduce

```
bash jobs/fetch_v4.sh
pip install --no-deps "flash-linear-attention @ git+https://github.com/fla-org/flash-linear-attention@d792da6dd544d28980205817b20535500c3f243e" einops transformers
cd teams/06-performance
PYTHONPATH=. python jobs/run_v4_baseline_1b.py --seed 1234 --head kas_v2 --out results/v4_1b/bringup_kas_v2_s1234.json
```

## Not done yet

- p1536 mixture loader data (PR-A).
- bpb on `teams/05-architecture/heldout_v1/`.
- V4's 2B shape on a lab GPU (#967 open question 3).
- V4's staged LR schedule.
- Kronecker embedding vs Team 5's KASInput (held for Raj).
