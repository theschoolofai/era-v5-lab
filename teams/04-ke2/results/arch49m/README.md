# Design task 4 results (free-GPU screen at 49M)

The write-up, table and recommendation are in `teams/04-ke2/arch49m.md`.

| Folder | Runs | Where |
|---|---|---|
| `kaggle_seed1234/` | every arm at seed 1234 except `ngram4` (declined: not enough of the 12-hour session left) | Kaggle, 2 x T4, fp32 |
| `kaggle_seed1235/` | every arm at seed 1235 except `ngram4` (declined, same reason) | a second Kaggle session, 2 x T4, fp32 |
| `local_rtx4060/` | `ngram4` at seeds 1234 and 1235 | local RTX 4060 Laptop, fp32 |

Every session trained on the same text (`train_public.sha256` in each folder: `557d6a1f…`). Each folder's `screen.json`
is the driver's record of every run; per run: `metrics.jsonl`, `summary.json` (complete runs), `manifest.json`,
`arch_arm.json`, `optim_time.jsonl`. No checkpoints are committed: the 8 final checkpoints of base and the dropout arms are in the private Kaggle
dataset `dattatreyamanjunath/ke2-task4-arch49m-checkpoints`.
