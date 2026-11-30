# Head chunking: dropout, bf16, and the chunk from the memory budget (Team 5, follow-up to #891)

**Status, 30 Nov: plan (draft PR).** TSAI's review of #891 (approved, 30 Nov):

> extend the head-chunk test to show that loss and gradients match the unchunked path with head dropout on and in bf16, and set the chunk size from the memory budget instead of by hand.

## Today

`run.head_chunk` (#891, 85d9b5bd) scores the KAS v2 head over at most N positions at a time and recomputes each piece in the backward pass. `tests/test_head_chunk.py` checks loss and gradients against one piece, in fp32, with head dropout off. The chunk size is set by hand (1,024 in the screens).

## The change

1. **Dropout.**
   - **The problem:** with head dropout on, a chunked run and an unchunked run must use the same dropout mask. Recomputing a chunk in the backward pass would otherwise draw a new mask.
   - **The fix:** draw the mask once per forward and pass it into the head (the change @udisinghania agreed for Team 6's copy of the KAS head, 30 Nov), then slice it per chunk.
   - **Test:** loss and gradients match the unchunked path with dropout on.
2. **bf16:**
   - **Test:** loss and gradients match under autocast bf16, within bf16's tolerance. On CPU, and on CUDA when available.
3. **The chunk from the memory budget:**
   - `run.head_chunk: auto` picks the largest chunk whose scores fit a byte budget (`run.head_chunk_budget_mb`): `chunk = budget ÷ (head width × bytes per element)`, rounded down to a multiple of 64.
   - The trainer logs the value it chose.
   - **Test:** the chunk is computed from the budget, and a budget too small for one position is refused.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan | Mon 30 Nov |
| 2 | Dropout mask once per forward, the bf16 and dropout tests | Wed 2 Dec |
| 3 | `head_chunk: auto` from the budget, its test; PR ready | Thu 3 Dec |
