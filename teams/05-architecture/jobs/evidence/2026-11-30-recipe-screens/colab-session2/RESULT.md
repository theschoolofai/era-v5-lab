# T4 (#893) session 2: batch size at equal tokens (Colab T4, fp32, 30 Nov)

Early screen, not TSAI's protocol. T4's test model (dry run 2's design with 6 routed experts, 82.0M), packed rows,
seed 1234, the same training file and order, recipe unchanged (Muon 0.006, AdamW 0.001, WSD, clip 1.0); only the rows
per step change. Every arm sees about 7.4M real tokens. Commit 72215a6b. The 16-row arm was interrupted once and
resumed from its step-45 checkpoint (2 attempts).

**The control is session 1's control** (`../kaggle-session1/control/`, Kaggle T4, the same model, seed, data and
recipe at 3 packed rows). Corrected 30 Nov, 22:30: the first version of this note used T3's A0 run (#892) as the
control, but A0 trains 8 unpacked rows (about 7,340 real tokens in 16,384 positions per step), not 3 packed rows. The
direction holds; the gaps are smaller.

| Rows per step | Steps | Train loss, 3.0 to 3.5M tokens | Train loss, 6.5 to 7.3M tokens | Held-out bpb at the end | Clipped steps |
|---|---|---|---|---|---|
| **3 (control, session 1)** | 1,221 | 6.19 | **5.66** | **2.128** | 1,221 of 1,221 |
| 8 | 458 | 6.48 | 5.82 | 2.295 | 446 of 458 |
| 16 | 229 | 6.90 | 6.14 | 2.356 | 224 of 229 |

- At equal tokens, fewer rows per step is better: 0.16 and 0.49 nats lower training loss by the end, 0.17 and 0.23
  lower held-out bpb (one seed; the held-out score moves by 0.15 to 0.34 between evaluations, so the training loss,
  averaged over many steps, is the firmer reading).
- No speed gain from bigger batches here: each step runs one row at a time.
- The learning rate was not raised for the bigger batches, so this says "at this recipe", not "bigger batches can
  never win". Larger batches usually pay off later in training, at lower loss.
