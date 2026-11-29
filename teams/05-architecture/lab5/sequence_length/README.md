# Sequence-length strategy and a review of pre-training speed-ups: approach

**Brief item (Team 5, Tasks):** "Write a sequence-length strategy: the length at each stage of training, the batch size at each, and what changes when the length changes (memory, loader, evaluation). Also review published methods that speed up pre-training (for example Token Superposition Training, arXiv 2605.06546). Say which one you would test first, what it costs, and what it needs from the loader."
**Owner:** Deepjyoti Saha. **Builds on:** Revant's context-length recommendation (#825, `docs/long_context_plan.md`) and the packing plan (#831).

## What it delivers

This README (`teams/05-architecture/lab5/sequence_length/README.md`) is the canonical file; there is no copy in `docs/` (TSAI review, 28 Nov). It holds:

1. A stage table: the training length at each stage, the batch size in rows and in tokens, and the share of the token budget.
2. For each change of length: what changes in memory, in the loader and in evaluation.
3. A review of speed-up methods, TST first, ending with the one to test first, its cost and what it needs from the loader.

## Starting point

- #825 recommends `data.seq_len = 2048` to start and 4,096 as the first extension candidate, and defers 8,192 until a 4K checkpoint shows useful long-range behaviour.
- With today's one-window-per-row loader, 4,096 needs 1.81 times the positions of 2,048 and about 3.62 times the dense attention pairs per pass. Packing removes the padding part of that difference: both lengths need about 1.01B positions per pass on the 41 shards, so the cost of 4,096 becomes the attention per row only.
- On the 41 shards, 28.4% of content tokens lie past the first 2,048 tokens of their document and 16.8% past 4,096; for science documents it is 80.8% and 71.1%.
- Every number here is recomputed from #825's committed table by `seq_numbers.py` (below).

## Progress, 29 Nov

### TSAI's review (28 Nov): the three points

| Point | Done |
|---|---|
| A command behind every quoted number | `python teams/05-architecture/lab5/sequence_length/seq_numbers.py` recomputes each one from `results/context_length/document_lengths.csv`, the table `harness/context_length_profile.py` wrote over the 41 approved sample-v0 shards (#825, Revant). `tests/test_seq_length_numbers.py` checks them |
| Which file is canonical | This README (above) |
| TST is a switch, off in dry run 2 | Code: `harness/week2/tst.py`, `active(step, total, run)` is true only while `run.tst` is on and `step <= round(tst_frac * total)`; the trainer calls it once per step (`train_week2.py`, `tst_on = tst_mod.active(...)`). Config: `configs/arms/dryrun2.yaml` line 23, `tst: false`. Tests: `tests/test_week2_tst.py` (11 tests, including off when not set) and `tests/test_week2_dryrun2_arm.py::test_tst_never_active` |

**Measured or estimated.** Every number in the table below is measured (from #825's table or #890's fill), except where a row says "estimate".

| Number | Value | Source | Measured or estimate |
|---|---|---|---|
| Padded positions per pass, today's loader | 2,862,192,640 at 2,048; 5,175,980,032 at 4,096 | #825 table, `seq_numbers.py` | Measured |
| 4,096 against 2,048 | 1.81 times the positions; 3.62 times the dense attention pairs | Same | Measured (arithmetic on the table) |
| Fill today at 2,048 | 35.22% | Same | Measured |
| Packed positions per pass | 1,009,387,985 (content plus one EOS per document), about 1.01B at either length | Same; #890 measures 99.5% packed fill at 2,048 and 99.8% at 4,096 | Measured |
| Content tokens past the first 2,048 / 4,096 of their document | 28.40% / 16.80% (science 80.83% / 71.11%) | Same | Measured |

### Stage table (draft)

Rule: keep **real tokens per step** the same across a length change (half the rows at twice the length), so the step-indexed WSD schedule (#713) and the learning rates are unaffected. This matches T4's batch choice (#893): with packed rows, 3 to 4 rows of 2,048 keep dry run 2's real tokens per step (about 6,900).

| Stage | Length | Packed rows per step | Positions per step | Share of the token budget | Why |
|---|---|---|---|---|---|
| A | 2,048 | 4 | 8,192 | Most of it (to set) | #825's recommendation; packed fill 99.5% (#890) |
| B | 4,096 | 2 | 8,192 | The later part (to set) | #825's first extension; 16.8% of content tokens lie past 4,096, so most of the long-document gain is here |
| C | Long context | — | — | The end | Design task 5b (position-free recalibration), Shivanshu's; this plan hands over to it |

The shares wait on the corpus-v1 token count and the model size (design task 2), which are not posted; the plan gives the rule and recomputes when they are.

### What changes at the switch from 2,048 to 4,096 (draft)

- **Attention work.** At the same positions per step, the dense attention pairs per step double (2 rows × 4,096² against 4 rows × 2,048²). In the eager path the score matrix per row grows with the square of the length; SDPA does not store it. #890 measured SDPA with the document mask at 1.29 times the speed of eager with 29% less memory at 2,048 (T4 GPU), so stage B should use SDPA. Its time per step at 4,096 is to be measured on the team GPU (estimate not given).
- **Loader.** Re-pack at the new length (the packed format carries per-document positions). Fewer documents are split across windows: the share of content tokens past the window falls from 28.4% to 16.8%.
- **Evaluation.** Score held-out bits per byte at both lengths around the switch, so its effect is visible. #825 notes the frozen held-out set has few full 4,096-token documents; long held-out examples are a Team 9 question.

### Speed-up review: where it stands

TST is the first method. The trainer's own note (`harness/week2/tst.py`) records TSAI's evidence as dense only, one seed, +0.004 bits per byte at equal compute, and zero gain on KE2 at bag sizes 4, 8 and 16: "unconfirmed on KE2". The paper's own numbers and conditions (arXiv 2605.06546) are the next step (S4), with one more method (a short-to-long length schedule).

## Approach

1. **Inputs.** The numbers above; dry run 2's step time and memory (#869); the planning assumption of one node with 8 GPUs of 80 GB; Team 7's memory budget and the model designs (design task 2) when they are posted.
2. **Stage table.** Draft: most of the budget at 2,048, a later stage at 4,096, and the long-context step (position-free recalibration, design task 5b, or a longer stage) at the end. Keep tokens per step the same across a length change (half the rows at twice the length), so the step-indexed WSD schedule (#713) is unaffected.
3. **What changes at a switch.**
   - Memory: in the eager path the attention scores grow with the square of the length per row; packing changes the number of rows, not this.
   - Loader: re-pack at the new length; the packed format (packed_rows/) carries `pos_ids`, so positions stay per document.
   - Evaluation: score held-out bits per byte at both lengths around each switch, so the switch is visible. #825 notes that the frozen held-out set has few full-length 4K documents; long held-out examples are a Team 9 question.
4. **Speed-up review.** For each method: what it changes, its reported gain and the conditions, the cost (compute, code, risk), what it needs from the loader and from the KAS input, and the smallest test at 49M to 100M that would decide it.
   - **TST (arXiv 2605.06546)** first: the G5 trainer already has a TST switch (`harness/week2/tst.py`, #713, #773), off in dry run 2, so a test costs little code.
   - Then one or two others, for example starting with shorter sequences and lengthening them during training.
5. **Recommendation.** The method to test first and the test; a GPU run is optional this week.

## Checks

- Every number in the stage table is derived from a file or command in the note.
- The tokens-per-step rule holds at every switch.
- Each claim about a method cites the paper's own numbers and conditions, not a summary.

## What it needs from others

Team 7 (memory budget), design task 2 (model sizes), Team 9 (long held-out examples), Team 6 (loader limits).

## What it cannot tell

The final lengths depend on the model size and the corpus-v1 mix, which are not settled; the plan gives the rule and the numbers to recompute it.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | Stage table and switch effects (draft) | Mon 30 Nov |
| 2 | TST and one other method reviewed | Tue 1 Dec |
| 3 | Final note and recommendation | Wed 2 Dec, 07:00 |
