# Free-GPU screen, A0 (p1536) against A1 (262k): negative result

TSAI's screen on #1098 (1 Dec). Kaggle, 2 x Tesla T4, one arm per GPU, started 14:22 IST, `screen.py` wall time
2.64 h. Code at 38199b6e (branch mukund-23:ke2-units). One seed (1234), u49m in fp32, smoke mode.
Training text: Team 3's public stand-in (TSAI confirmed), train_public.jsonl, 36,591 documents, 250,233,178 bytes,
0 documents equal to a heldout_v1 document, sha256 de461e3f1166f1750da4803fd3e782ec61ca0b29aa252bfe33adf2d78a0d0674.
Held-out: heldout_v1 (3,762,753 scored bytes, the same for both arms).

**Result: the kill rule fired.** At 20M p1536-token equivalents A1 is 0.0424 bits per byte behind A0 (threshold
0.004), so both arms stopped there (A0 at step 3,044 of 3,663, A1 at 1,921 of 2,880) and there is no 30M point.

| Arm | Steps done | bpb at 10M | bpb at 20M | tokens/s | bytes/s | step ms (median) | peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 p1536 | 3,044 / 3,663 | 1.4984 | 1.4033 | 2,914 | 12,648 | 2,811 | 4.02 |
| A1 262k | 1,921 / 2,880 | 1.5125 | 1.4458 | 1,883 | 9,029 | 4,350 | 6.24 |
| A1 - A0 | | +0.0141 | +0.0424 | 0.65x | 0.71x | 1.55x | 1.55x |

On this text p1536 needs 1.272 times the 262k list's tokens (1.19 on heldout_v1), and A0 reads it 0.82 times.
Evaluation steps: A0 1,221 and 2,442; A1 960 and 1,920. Loss and gradient norm finite at every step in both arms.
Peak GB is `torch.cuda.max_memory_allocated` of each arm's process.

KAS head alone (today's gather head, `bench_head.py`, width 384, 1,024 positions, Tesla T4): p1536 273.0 ms and
2,134 MB extra peak; 262k 603.5 ms and 4,238 MB (2.21x time per position). Production now uses the fold head, so
these rows are the cost of today's KASHead, not of the production head.

## Per slice

`python teams/04-ke2/src/units/screen_slices.py --a0 A0/metrics.jsonl --a1 A1/metrics.jsonl`; the last column is
p1536 scored tokens per 262k scored token on that slice.

| slice | bytes | A0 10M | A1 10M | A1-A0 10M | A0 20M | A1 20M | A1-A0 20M | p1536/262k tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 3,762,753 | 1.4984 | 1.5125 | +0.0141 | 1.4033 | 1.4458 | +0.0424 | 1.19 |
| as | 253,230 | 1.1448 | 1.1647 | +0.0199 | 1.0458 | 1.0782 | +0.0324 | 1.07 |
| bn | 265,042 | 1.0884 | 0.9896 | -0.0989 | 1.0077 | 0.9640 | -0.0437 | 1.42 |
| code | 250,262 | 4.1267 | 4.2668 | +0.1401 | 3.9338 | 4.0862 | +0.1524 | 1.14 |
| en | 247,056 | 1.9841 | 2.0764 | +0.0923 | 1.8825 | 1.9860 | +0.1035 | 1.30 |
| gu | 250,826 | 1.1430 | 1.1750 | +0.0320 | 1.0753 | 1.1100 | +0.0348 | 1.00 |
| hi | 255,134 | 0.9902 | 0.9668 | -0.0235 | 0.9044 | 0.9159 | +0.0116 | 1.45 |
| kn | 250,459 | 1.0827 | 1.1217 | +0.0390 | 1.0256 | 1.0772 | +0.0516 | 1.01 |
| math | 259,449 | 2.8612 | 2.8361 | -0.0251 | 2.6664 | 2.7408 | +0.0745 | 1.32 |
| ml | 251,018 | 0.9661 | 0.9816 | +0.0155 | 0.9018 | 0.9517 | +0.0499 | 1.01 |
| mr | 250,524 | 1.0735 | 1.0395 | -0.0341 | 1.0067 | 1.0075 | +0.0008 | 1.32 |
| or | 225,421 | 1.0214 | 1.0396 | +0.0182 | 0.9280 | 0.9890 | +0.0610 | 1.00 |
| pa | 254,686 | 1.1094 | 1.2003 | +0.0909 | 1.0244 | 1.0753 | +0.0509 | 1.02 |
| sci | 250,710 | 1.8658 | 1.9356 | +0.0698 | 1.7502 | 1.8528 | +0.1026 | 1.27 |
| ta | 256,545 | 0.9301 | 0.8882 | -0.0419 | 0.8881 | 0.8635 | -0.0246 | 1.26 |
| te | 255,189 | 1.0670 | 0.9967 | -0.0703 | 0.9892 | 0.9780 | -0.0112 | 1.35 |

What the table shows (observations, not tested causes):

- At 20M A1 is ahead only on Bengali, Tamil and Telugu (-0.011 to -0.044), where the 262k list merges most (1.26x to
  1.42x); Hindi and Marathi are level. On every Indic slice A1's lead from 10M shrinks by 20M (bn -0.099 to -0.044,
  te -0.070 to -0.011, hi -0.024 to +0.012).
- Where the list hardly merges (gu, kn, ml, or, pa: 1.00x to 1.02x) A1 still trails by 0.035 to 0.061. Merging cannot
  explain that; two differences that can are A1's fewer optimizer steps for the same bytes (1,920 against 2,442 at
  20M) and its larger head (131,072 more rows). This screen does not separate them.
- A1 trails most on English, code, science and math (+0.07 to +0.15), with 1.14x to 1.32x merging there. The training
  text has no code, math or science.

## What this screen cannot tell

One seed; 20M tokens; fp32 smoke mode on a T4; a public stand-in text, close to the text the 262k list was learned
on. No 30M point (kill rule). No scores at unseen-unit positions (`eval_units.py` was not run) and no checkpoints:
the trainer writes checkpoint.pt and summary.json only when a run ends normally. Merging here is 1.19x to 1.27x, not
the 2x and 3x of task 000.

## Files

- `screen.md`, `screen.json`: screen.py's report and record (commands, sha256 of every input).
- `train_A0.log`, `train_A1.log`: trainer output per arm.
- `A0/`, `A1/`: `metrics.jsonl` (every step and evaluation), `manifest.json`, `peak_memory.json`.
- `bench_head.json`; `counts_p1536.json`, `counts_262k.json` (token counts of the training text).
- `train_public.source.json`: the training text's record from public_text.py.
