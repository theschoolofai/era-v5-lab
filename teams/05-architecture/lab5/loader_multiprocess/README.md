# The mixture loader on several processes (Team 5, follow-up to #1006)

**Status, 30 Nov: plan (draft PR).** TSAI's review of #1006 (next step toward production):

> multi-process support, with a 2-process CPU test and a 2 -> 1 resume.

## Today

The G5 trainer builds Team 6's `MixtureLoader` for data-parallel rank 0 of 1, and refuses `WORLD_SIZE` above 1. On N processes, every rank would read the whole global batch.

## The change

1. **Rank and world into the loader.**
   - The trainer reads `RANK` and `WORLD_SIZE` (torchrun's variables) and passes them to `MixtureLoader(config, dp_rank, dp_world)` (#991 supports both).
   - Each rank gets its own rows of the global batch.
   - `run.batch_size` stays the global row count and must divide by the world size.
2. **Checkpoint:**
   - the loader's state is the same on every rank (#1002: `loader_global`), so rank 0's copy is saved;
   - on resume, each rank rebuilds its loader for its own rank and world;
   - Team 7's restore already handles a change in world size.
3. **Tests (CPU, gloo, 2 processes):**
   - the two ranks' rows are disjoint and together make up the 1-process global batch;
   - a 2-process run stopped at step 3 and resumed on **1 process** continues with the same global batches, and gives the same losses as a straight 1-process run;
   - a batch size that does not divide by the world size is refused.

## Limits

The G5 trainer's training step itself is single-process today. This PR makes the **data** correct on N processes and tests it; gradient all-reduce is Team 7's and Team 6's (the production trainer).

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan | Mon 30 Nov |
| 2 | Rank and world through the trainer and the adapter; the 2-process tests | Thu 3 Dec |
| 3 | The 2 -> 1 resume test; PR ready | Fri 4 Dec |
