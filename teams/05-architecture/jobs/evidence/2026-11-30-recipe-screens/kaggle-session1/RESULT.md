# T4 (#893) session 1: z-loss against the control, and checkpoint averaging (Kaggle, two T4s, fp32, 30 Nov)

Early screen, not TSAI's protocol. T4's test model (82.0M), 3 packed rows of 2,048 per step (about 6,130 real tokens),
1,221 steps (about 7.4M real tokens), seed 1234, dry run 2's recipe. The two arms ran side by side, one per GPU.
Held-out bits per byte every 300 steps and at the end. Commit in `commit.txt`.

| Arm | Train loss, steps 1,172 to 1,221 | Held-out bpb at 300 / 600 / 900 / 1,200 / 1,221 | Mean z, last 50 steps | Clipped steps | Largest gradient norm after step 200 |
|---|---|---|---|---|---|
| Control | 5.561 | 2.387 / 2.341 / 2.299 / 2.127 / **2.128** | 18.4 | 1,221 of 1,221 | 14.7 |
| z-loss 1e-4 | 5.573 | 2.366 / 2.320 / 2.199 / 2.063 / **2.063** | 16.4 | 1,221 of 1,221 | 32.1 |

Checkpoint averaging (weight-only snapshots, scored on held-out bpb through the trainer's own evaluation):

| Arm | Final weights (step 1,221) | Average over the decay (steps 1,101 to 1,221) | Average over the late flat phase (1,001 to 1,081) |
|---|---|---|---|
| Control | 2.127 | **2.117** (0.010 better) | 2.207 (0.080 worse) |
| z-loss | 2.063 | 2.065 (0.003 worse) | 2.135 (0.072 worse) |

What it shows, on one seed:
- **z-loss lowers the output scale** (mean z 16.4 against 18.4) and **does not change the training loss** (5.573 against 5.561).
  Held-out bpb is 0.065 lower at the end and lower at every evaluation, but one seed's gap is inside the evaluation
  wobble (0.15 to 0.34 between evaluations): session 3 (seed 1235) decides whether it holds.
- **z-loss does not reduce clipping** here: both arms clip at 1.0 on every step. With 3 packed rows the gradient norm
  stays above 1 throughout (median about 2.1 in the last quarter), unlike dry run 2 and T3's runs (8 unpadded rows,
  median about 0.8 after step 200). So at this batch, clip 1.0 is always active, a point for the recipe: the threshold
  should be set from the gradient norms of the main run's own batch.
- **Checkpoint averaging adds little**: averaging over the decay gains 0.010 for the control and nothing for z-loss;
  averaging the flat phase is clearly worse (its weights are not yet decayed). Not worth adding to the recipe on this
  evidence.
