# T4 (#893), X18: clipping, spikes and held-out wobble in the runs we already have (30 Nov)

No training. Dry run 2 (#869) and T3's router-balance runs (#892, metrics in #892's `jobs/evidence/2026-11-29-router-balance/`) all use the recipe T4 proposes to keep (Muon 0.006, AdamW 0.001, WSD 5% / flat / 10% decay, clip 1.0) on dry run 2's model; only router settings differ. The T3 runs are fp32 on T4s, seed 1234, the same training file and order; dry run 2 is bf16 on the team GPU with its own data order. Made by `lab5/recipe_and_gates/recipe_evidence.py` (command at the end).

| Run | Steps | Clipped (by 200 / after) | Last clipped step | Largest grad norm (after 200) | Median grad norm after 200 | Loss spikes (> 0.5 over the last 20) | Held-out evaluations | Largest change between evaluations after step 100 |
|---|---|---|---|---|---|---|---|---|
| dry run 2 (#869) | 1221 | 222 (154 / 68) | 1184 | 26.9 (1.80) | 0.79 | 7 [650, 735, 775, 818, 910] | 26 | 0.294 |
| A0, Kaggle | 1221 | 191 (141 / 50) | 1120 | 27.8 (2.15) | 0.79 | 5 [528, 532, 975, 1072, 1148] | 4 | 0.275 |
| A6, Kaggle | 1221 | 193 (142 / 51) | 1120 | 27.8 (2.15) | 0.79 | 5 [528, 532, 975, 1072, 1148] | 4 | 0.313 |
| A7, Kaggle | 1221 | 196 (144 / 52) | 1172 | 27.8 (2.08) | 0.79 | 4 [528, 532, 975, 1148] | 4 | 0.336 |
| A4b+A7, Kaggle | 1221 | 175 (137 / 38) | 1120 | 27.4 (2.10) | 0.78 | 4 [528, 532, 975, 1148] | 4 | 0.154 |
| A0, Colab to 800 | 800 | 186 (141 / 45) | 758 | 27.8 (2.15) | 0.81 | 2 [528, 532] | 2 | nan |
| A4b, Colab to 800 | 800 | 172 (137 / 35) | 763 | 27.4 (2.17) | 0.81 | 2 [528, 532] | 2 | nan |
| A6, Colab to 800 | 800 | 185 (142 / 43) | 758 | 27.8 (2.15) | 0.82 | 2 [528, 532] | 2 | nan |
| A7, Colab to 630 | 630 | 180 (144 / 36) | 630 | 27.8 (2.08) | 0.82 | 2 [528, 532] | 2 | nan |

**Caveat (30 Nov):** these runs train 8 unpadded rows per step. The recipe screens (3 packed rows, 6 experts; `jobs/evidence/2026-11-30-recipe-screens/`) clip on every step, with a median gradient norm of about 2 late in the run, so "clipping is mostly early" holds for these runs only (README, section 4).

**Command** (from the repository root, on #892's branch for the T3 metrics; dry run 2's file is `teams/05-architecture/results/dryrun2-1234/metrics.jsonl` on main):

```
python teams/05-architecture/lab5/recipe_and_gates/recipe_evidence.py "dry run 2 (#869)=teams/05-architecture/results/dryrun2-1234/metrics.jsonl" "A0, Kaggle=teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/A0/metrics.jsonl" ...
```
