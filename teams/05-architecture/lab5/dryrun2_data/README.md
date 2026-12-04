# T11: dry run 2's training data, per language (TSAI's data request)

TSAI (G5, 3 Dec 20:50) asked for the per-language counts of dry run 2's 25,287 training documents (documents, tokens and bytes per language and per lane), with the command and the sha256 of the train file. `train.jsonl` has not been shared with Team 5, so this is the answer from the run's own records in this repo. The per-language table counted from the file itself follows in this PR once the file is shared.

## What the records say

| | Value | Source |
|---|---|---|
| Train file sha256 | `7742a1fc6dba78a4137f68b41f75920a9f5edfa2c4529143aab1581826175dbe` | `results/dryrun2-1234/manifest.json` (`train_sha256`) |
| Training documents | 25,287 | manifest (`train_documents`) |
| Language | English: "one English web shard of 25M tokens, not the sample-v0 mix" | `results/dryrun2-1234/README.md` |
| Indic | 0 documents, 0 tokens, 0 bytes, by the README line above only; not yet counted from the file | the README line above |
| Steps × rows × length | 1,221 × 8 × 2,048 | `metrics.jsonl`, manifest |
| Token positions fed | 20,004,864 | `metrics.jsonl` (`train/input_positions`, summed) |
| Real (scored) tokens | 8,365,665; the other 58.2% of positions were padding | `metrics.jsonl` (`train/scored_tokens`) |
| UTF-8 bytes | 39,818,093 | `metrics.jsonl` (`train/utf8_bytes`) |

So by its records (the README's description, not a count) the run trained on English only, about 8.4M real tokens: about a third of the 25M-token shard.

**Why #1296's Indic lane may have got worse (1.6271 → 1.9719):** if the training text was English only, as the README says, the model never saw Indic text and its Indic loss drifted up as it fit English. The count from the file will confirm or correct this.

## Command

```
python teams/05-architecture/lab5/dryrun2_data/from_records.py
```

prints every number above from the three files. With `--train <train.jsonl>` it also checks the file's sha256 against the manifest (exit 1 if it differs).

## Not yet

The per-language and per-lane table counted from `train.jsonl` itself. If TSAI shares the file, or where it is, the next commit checks its sha256 against the manifest and adds the table and its command here.
