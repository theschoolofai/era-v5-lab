# T4 (#893) session 2: batch size at equal tokens (Colab T4, fp32, 30 Nov)

Early screen, not TSAI's protocol. Dry run 2's model, packed rows, seed 1234, the same training file and order,
recipe unchanged (Muon 0.006, AdamW 0.001, WSD, clip 1.0); only the rows per step change. Every arm sees about 7.5M tokens.
The 3-row control is T3's A0 Kaggle run (#892 evidence `kaggle-1221/A0`), same model, seed, data and recipe.
Commit 72215a6b. The 16-row arm was interrupted once and resumed from its step-45 checkpoint (2 attempts).

| Rows per step | Steps | Train loss, 3.0-3.5M tokens | Train loss, 6.5-7.5M tokens | Held-out bpb at the end | Median real tokens/s |
|---|---|---|---|---|---|
| 3 (control, A0) | 1221 | 6.09 | **5.50** | **2.03** | 1,647 |
| 8 | 458 | 6.48 | 5.83 | 2.29 | 1,591 |
| 16 | 229 | 6.91 | 6.15 | 2.36 | 1,642 |

- At equal tokens, fewer rows per step is clearly better: 0.33 and 0.65 nats lower training loss by the end.
- No speed gain from bigger batches here: each step runs one row at a time, so tokens/s stays the same.
- The learning rate was not raised for the bigger batches, so this says "at this recipe", not "bigger batches can never win".
  Larger batches usually pay off later in training, at lower loss; TSAI's protocol run is where that can show.
- Gradient clipping at 1.0 fires on almost every step at 8 and 16 rows (446/459, 224/230): with fewer steps the model is
  earlier in training at each step and its gradients are larger (median 1.3 to 1.7 in the last quarter, against 0.76 at 3 rows).
