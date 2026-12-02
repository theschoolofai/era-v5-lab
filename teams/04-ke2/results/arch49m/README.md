# Design task 4 results (free-GPU screen at 49M)

The write-up and table are in `teams/04-ke2/arch49m.md`.

| Folder | Runs | Where |
|---|---|---|
| `kaggle_seed1234/` | every arm at seed 1234 except `ngram4` (declined: not enough of the 12-hour session left) | a Kaggle session, two cloud GPUs, fp32 |
| `kaggle_seed1235/` | every arm at seed 1235 except `ngram4` (declined, same reason) | a second Kaggle session, two cloud GPUs, fp32 |
| `local_laptop_gpu/` | `ngram4` at seeds 1234 and 1235 | one laptop GPU, fp32 |

Every session trained on the same text (`train_public.sha256` in each folder: `557d6a1f…`). Each folder's `screen.json`
is the driver's record of every run; per run: `metrics.jsonl`, `summary.json` (complete runs), `manifest.json`,
`arch_arm.json`, `optim_time.jsonl`. No checkpoints are committed: the 8 final checkpoints of base and the dropout arms are kept privately (their
sha256 are in `teams/04-ke2/arch49m.md`). In every `manifest.json` the `"gpu"` value is generic ("one cloud GPU", "one
laptop GPU"); each folder's `original_sha256.txt` holds the hashes of the files as the runs wrote them.
