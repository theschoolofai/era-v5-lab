# T4 (#893) session 3: z-loss against the control at the second seed (Kaggle, two T4s, fp32, 30 Nov)

Early screen, not TSAI's protocol. Session 1's two arms at seed 1235: T4's test model (82.0M), 3 packed rows of 2,048 per
step, 1,221 steps (about 7.4M real tokens), dry run 2's recipe; one arm per GPU. Commit in `commit.txt`.

| Arm | Training loss, last 50 steps | Held-out bpb at 300 / 600 / 900 / 1,200 / 1,221 | Mean z, last 50 steps | Clipped steps | Largest gradient norm after step 200 |
|---|---|---|---|---|---|
| Control | 5.544 | 2.410 / 2.355 / 2.242 / 2.071 / **2.068** | 18.2 | 1,221 of 1,221 | 12.8 |
| z-loss 1e-4 | 5.552 | 2.414 / 2.340 / 2.271 / 2.150 / **2.149** | 16.2 | 1,221 of 1,221 | 28.2 |

With session 1 (seed 1234):

| | Seed 1234 | Seed 1235 |
|---|---|---|
| Held-out bpb, z-loss minus control | -0.065 | **+0.080** |
| Mean z, z-loss / control | 16.4 / 18.4 | 16.2 / 18.2 |
| Training loss, z-loss minus control | +0.012 | +0.008 |
| Largest gradient norm after step 200, z-loss / control | 32.1 / 14.7 | 28.2 / 12.8 |

- **z-loss lowers the output scale on both seeds** (mean z about 2 lower), as it is meant to.
- **It does not help held-out text:** better on one seed, worse on the other; the gaps are the size of the
  control's own seed spread (2.128 against 2.068, 0.06).
- **Training loss is a little higher with it** on both seeds (by about 0.01).
- **Its largest late gradient norms are about twice the control's** on both seeds; clipping (on every step in both
  arms) caps them.
