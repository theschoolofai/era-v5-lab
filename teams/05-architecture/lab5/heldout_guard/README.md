# Held-out guard on the file the run scores (Team 5, follow-up to #1006)

**Status, 30 Nov: plan (draft PR).** TSAI's review of #1006 (approved, 30 Nov):

> the leak check compares the train shards with Data A's validation shards, but the run scores on `--heldout-data` (heldout_v1), which is a different set. Please make the guard cover the file the run actually scores on.

## What #1006 does today

With `--mixture-config`, the trainer needs `--leak-check`: Data A's `leak_summary.json`. That summary must have passed with 0 leaks and must cover every shard the loader reads. It compares the train shards with **Data A's validation shards**, not with the held-out file the run scores on (`heldout_v1.jsonl`).

## The change

1. **A leak check of the scored file.** `lab5/heldout_guard/heldout_leak_check.py` runs Data A's leak keys (`shards/leak_check.py`: document id, tokens, normalized text) over:
   - the loader's train shards, and
   - the held-out JSONL file, tokenized with the same frozen tokenizer.

   It writes a summary in Data A's format, plus a `heldout_sets` entry with the file's sha256 and document count.
2. **The trainer binds it.** With `--mixture-config`, the trainer refuses to start unless the leak summary lists **the sha256 of the `--heldout-data` file** among its checked sets, with 0 leaks, alongside today's shard checks. This is TSAI's first option. The manifest records it next to `batch_source.leak_check`.
3. **Tests:**
   - a summary without the scored file is refused;
   - a summary for another held-out file is refused;
   - a leak planted in the held-out file is found;
   - the trainer runs with a covering summary.

## With Data A

Data A's `leak_check.py` reads validation **shards**, while the held-out file is JSONL. The script reuses Data A's key functions so all three levels match. Data A (@TEJASKUMAR-REDDY-J) is asked whether they would rather add a JSONL held-out input to their own tool; then the trainer reads their summary unchanged.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan | Mon 30 Nov |
| 2 | The script, the trainer check, tests | Wed 2 Dec |
| 3 | Run on the synthetic shards with a planted leak; PR ready | Thu 3 Dec |
