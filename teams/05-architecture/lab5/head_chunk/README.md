# Head chunking: dropout, bf16, and the chunk from the memory budget (Team 5, follow-up to #891)

**Status, 30 Nov: built and tested; ready for review.** TSAI's review of #891 (approved, 30 Nov):

> extend the head-chunk test to show that loss and gradients match the unchunked path with head dropout on and in bf16, and set the chunk size from the memory budget instead of by hand.

## In short

- **Before:** `run.head_chunk` (#891) scored the KAS v2 head over at most N positions at a time. It was tested only in fp32 with dropout off, and N was set by hand (1,024).
- **The dropout problem:** the KAS head's dropout drops rows of its token correction (`tok_u`, 5%). The head drew a new mask on **every call**, so a chunked forward used one mask per chunk while the unchunked path used one per row. Losses differ: 65.42 vs 65.36 in the test's fixture with dropout at 0.3.
- **Now:**
  - the mask is drawn **once per forward** and passed to every chunk, so chunked and unchunked runs match;
  - bf16 is tested;
  - `run.head_chunk: auto` takes the chunk from a memory budget.

## What is built

| Piece | What it does |
|---|---|
| `harness/week2/kas_v2.py` | `KASHead.dropped_correction()` draws the row mask (as before: one `[V, 1]` mask, inverted dropout, none in eval). `forward(hidden, correction=None)` uses a given correction, else draws one, so every other caller is unchanged. |
| `harness/train_week2.py`, `scored_ntp_loss` | With chunks: draws the correction once, before the chunks, and passes it into each checkpointed chunk. That is the same draw, from the same RNG state, as the one-piece path, and the backward recompute draws none. A dense (`nn.Linear`) head is unchanged. |
| `harness/train_week2.py`, `head_chunk_size` | `run.head_chunk: auto` with `run.head_chunk_budget_mb`. **chunk = budget ÷ (vocabulary × 4 bytes × copies)**, rounded down to a multiple of 64; the KAS head scores in fp32 whatever the autocast. `copies` counts the `[positions, V]` fp32 tensors one chunk holds at its peak (#2050). It is the head's `CHUNK_COPIES`: 8 for the KAS head, 4 for a dense head. Before #2050 it was 1, the scores alone. The trainer prints the chosen value and records it in the manifest (`head_chunk`). A budget below 64 positions is refused. |
| `harness/week2/config.py` | Accepts `head_chunk: auto` only with a budget > 0, and refuses a budget without `auto`. |

Example for p1536 (131,072 units, 512 KiB of scores per position), with the KAS head's 8 copies (4 MiB per position at the peak):

| `head_chunk_budget_mb` | Chunk |
|---|---|
| 4,096 | 1,024 (the screens' hand-set value) |
| 2,048 | 512 |
| 512 | 128 |
| 255 | refused (fewer than 64 positions) |

**The budget covers the chunk's peak** (#2050). Before, it covered the scores tensor alone. So 512 MB gave 1,024 positions, and the real peak was several times the budget. Team 4 counted 8 live `[positions, V]` tensors in one KAS chunk's forward, recompute and backward. On a CPU, process memory grows by about 5 such tensors. The KAS head uses the larger count until a GPU measurement replaces it (`KASHead.CHUNK_COPIES`). The trainer's `auto` line names the expected peak in MB. KE2 measured the peak on #2077 (CPU, `torch.profiler`): a KAS training chunk of n positions holds about (4n + 150) x V x 4 bytes. That is 4 copies per position plus a fixed part, mostly the `[V, 64]` correction after row dropout and its gradients. With 8 per position the fixed part fits even at the smallest chunk of 64 positions (406 against 512 positions' worth). If a GPU measurement lowers `CHUNK_COPIES` toward 4, the fixed part needs its own term in the formula.

## Evidence

`tests/test_head_chunk.py`: 9 passed, plus 1 CUDA test skipped on this CPU machine.

| Test | Shows |
|---|---|
| `test_dropout_is_on_and_the_chunks_share_one_mask` | With dropout on (0.3): two seeds give different losses, so dropout is active. Chunks of 1, 3 and 7 match the one-piece loss and **every gradient**, `head.tok_u` included (rtol 1e-5) |
| `test_the_rng_after_a_chunked_step_is_the_one_piece_steps` | The random numbers after a step do not depend on the chunk size (one draw either way) |
| `test_bf16_autocast_matches_within_bf16_tolerance` | Under CPU autocast bf16, with dropout on, chunks match the one-piece loss and gradients (rtol/atol 2e-2) |
| `test_bf16_on_cuda` | The same on CUDA (runs where a GPU is present) |
| `BudgetTests` (5) | With 1 copy, 512 MB → 1,024 and 100 MB → 192. With the head's copies (#2050), 512 MB → 128 with 8 and 256 with 4. Always a multiple of 64. Under 64 positions is refused, and the message names the copies. `KASHead.CHUNK_COPIES` is 8, a dense head counts 4. Config rules |
| Earlier tests (3) | fp32, dropout off: unchanged and still passing |
| Without the fix | Per-chunk masks: loss 65.42 vs 65.36 one piece; the dropout test fails |

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | This plan | Mon 30 Nov, done |
| 2 | Dropout mask once per forward, the bf16 and dropout tests | Mon 30 Nov, done |
| 3 | `head_chunk: auto` from the budget, its test; PR ready | Mon 30 Nov, done |
