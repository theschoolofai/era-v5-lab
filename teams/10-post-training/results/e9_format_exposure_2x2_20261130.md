# E9 follow-up: answer format x exposure, a 2x2 SFT factorial (SmolLM2-135M, OCR-2, 30 Nov 2026)

**Question.** E9 found that the short (code-only) OCR-2 arm forgot much more than the full-trace arm (+0.070 against
+0.019 bits per byte). But the short arm had also been trained for about 10.8 epochs, against 0.7 for the full arm.
How much of that gap comes from the answer format and how much from repetition? And which recipe should go forward
to the capstone SFT pilot?

**Answer.** Mostly repetition. With the same 1,501 parents, the same 150 updates and the same learning-rate
schedule, exposure (1x to 10x) adds +0.036 bpb of forgetting and format (full to short) adds +0.017, plus a small
positive interaction (+0.012). Along the path from full 1x to short 10x, about four fifths of the old E9 gap is
repetition and one fifth is format. The preregistered selection rule returns **`short_x1`**, but that is a
**turn-closure** result, not a code-correctness result. At 135M no checkpoint passed a single problem (0 of 864
scored draws). The constant program `print(0)` meets the primary endpoint ("a program that runs") on 16 of 16
problems. `short_x1` takes closure from 0% to 100% and running programs to 40.6% of draws. That shows the model
learned to close its turn with a code block, not that it learned to solve anything.

Evidence level: dense 135M model, OCR-2 rows alone, 150 updates, two seeds that differ only in row order. The
forgetting aggregate hides opposite signs by slice (see the exploratory slice table). Scale, tokenizer and data mix
all break transfer.

## Setup

| Item | Value |
|---|---|
| Model | `HuggingFaceTB/SmolLM2-135M` @ `93efa2f0`, full fine-tune, FP32 master weights and optimizer, native bf16 autocast, TF32 off |
| Data | OCR-2 v2 `full` and `short` files: 1,501 aligned parents (329 family keys), identical parents in both formats; `short` keeps the code and drops the reasoning trace |
| Cells | full 1x (1,769,301 supervised tokens), short 1x (111,707), full 10x (17,693,010), short 10x (1,117,070); 150 updates each; seeds 1 and 2 |
| Schedule | warmup 10, cosine to 0.1 x peak 1e-4, AdamW betas (0.9, 0.95), wd 0, clip 1.0; per-epoch row order `Random(1000*seed+e).shuffle`; both formats share step membership at a given exposure |
| Forgetting | all 1,059 G5 v1 held-out documents (15 source slices), 2,048-token windows, FP32, byte-weighted bpb; D = checkpoint bpb minus the frozen base (1.0981069068, reproduced to 2.21e-08) |
| Generation | unfiltered panel fixed before any model ran: 16 `rung1` and 8 `rest` problems (SHA-256 order of id), 2 draws each, temperature 1, budgets 1,024 and 2,048 new tokens, Docker sandbox scoring |
| Statistics | 10,000 paired bootstrap replicates (documents resampled within slice; problems by family cluster), mean of the two seeds, margin 0.01 bpb |
| Hardware | one Modal H100 80 GB (Amendment A2); Study 5 spend **$1.925** cumulative, including two CPU dry runs and the H100 timing gate |

## Forgetting: the 2x2

| Cell | D seed 1 | D seed 2 | Mean D | 95% interval |
|---|---:|---:|---:|---|
| full_x1 | +0.02226 | +0.02212 | **+0.0222** | +0.0207 to +0.0238 |
| short_x1 | +0.03562 | +0.03136 | **+0.0335** | +0.0318 to +0.0353 |
| full_x10 | +0.05201 | +0.05172 | **+0.0519** | +0.0491 to +0.0547 |
| short_x10 | +0.07706 | +0.07370 | **+0.0754** | +0.0719 to +0.0791 |

| Contrast | Mean | 95% interval | Registered reading |
|---|---:|---|---|
| Main effect of exposure (10x − 1x) | **+0.0358** | +0.0341 to +0.0375 | positive |
| Main effect of format (short − full) | **+0.0174** | +0.0158 to +0.0190 | positive |
| Interaction I = Rs − Rf | **+0.0122** | +0.0111 to +0.0135 | positive |
| Rf (full, 10x − 1x) | +0.0297 | +0.0282 to +0.0312 | positive |
| Rs (short, 10x − 1x) | +0.0419 | +0.0399 to +0.0440 | positive |
| F1 (1x, short − full) | +0.0113 | +0.0097 to +0.0129 | uncertain (lower end under the 0.01 margin) |
| F10 (10x, short − full) | +0.0235 | +0.0217 to +0.0254 | positive |

An independent bootstrap seed with a different resampling algorithm moved no interval end by more than 0.0001 bpb
and changed no reading. Short 10x minus full 1x is +0.0532, which reproduces the old E9 gap (+0.051). It splits into
F1 (+0.0113, format at one pass) and Rs (+0.0419, repeating the short rows).

## Generation and the selection

**Registered primary endpoint:** share of draws with a running program, `rung1`, 1,024 new tokens.

| Contrast (rung1, 1,024) | Seed 1 | Seed 2 | Mean | 95% interval |
|---|---:|---:|---:|---|
| full_x1 − base | +0.000 | +0.094 | +0.047 | +0.000 to +0.094 |
| **short_x1 − base** | +0.500 | +0.312 | **+0.406** | +0.266 to +0.562 |
| full_x10 − base | +0.031 | +0.094 | +0.062 | +0.000 to +0.172 |
| short_x10 − base | +0.281 | +0.344 | +0.312 | +0.156 to +0.484 |
| 1x: short − full | +0.500 | +0.219 | +0.359 | +0.203 to +0.531 |
| 1x: short − full, closed with content | +0.969 | +0.875 | +0.922 | +0.859 to +0.969 |
| any cell − base, **pass** | 0 | 0 | **0** | 0 to 0 |

Selection rule, clause by clause:

| Clause | full_x1 | short_x1 | full_x10 | short_x10 |
|---|---|---|---|---|
| Both seed D ≤ 0.05 | yes | yes | no (0.0520, 0.0517) | no |
| Upper interval of mean D ≤ 0.05 | yes (0.0238) | yes (0.0353) | no (0.0547) | no (0.0791) |
| Both seed gains in running programs positive | no (seed 1: 0 of 32) | yes | yes | yes |
| Lower interval of that gain above zero | no (0.000) | yes (0.266) | no (0.000) | yes (0.156) |
| No demonstrated decrease in pass | vacuous | vacuous | vacuous | vacuous |
| **Qualified** | no | **yes** | no | no |

Decision: **`short_x1`** (prefer 1x; short is the only qualified cell at 1x).

**Audit correction 2, read next to the selection: the `print(0)` control and the zero-pass fact.**

| | Running program | Pass |
|---|---|---|
| `short_x1` (rung1, 1,024, mean of seeds) | 40.6% of draws | 0 |
| constant control `print(0)` | **16 of 16** (`rung1`), **8 of 8** (`rest`) | 0 |
| every checkpoint, both budgets, both strata | | **0 of 864 scored draws** |

- The primary endpoint cannot tell a model that solves problems from one that only closes a code block: a constant
  program scores 2.5 times the selected cell.
- Of the 140 draws that ran, 130 passed none of their tests and 10 passed one or two (of between 3 and 20).
- Unused (strict) tests exist for only **2** of the 24 panel tasks, so "0 of 4 strict" carries no information.
- At this size E9 measured about 4 passes in 1,024 draws for the short arm, so a panel of 32 draws per seed would
  show zero passes whichever recipe was better.

What `short_x1` does show, for SmolLM2-135M on this panel: one pass over code-only rows takes the model from never
closing its turn with a code block to always doing so (closure 0% to 100%; 14 of 16 rung1 problems with at least one
running program; none of 16 worse than base; sign test p = 0.0001). It does this with one sixteenth of the full
format's supervised tokens, about 80 to 93 generated tokens per answer, and +0.0335 bpb of forgetting. Ten passes buy
nothing measurable on generation (short 10x − short 1x: −0.094, interval −0.281 to +0.094) and cost more forgetting
in both formats.

**Short 10x's low train loss is memorisation.** Over the last 15 updates, short 10x scores 0.041 nats per target on
rows it has already seen nine times (its final update: 0.042 and 0.044 in the two seeds). Short 1x at the same point
scores 0.323 on rows it has never seen. The ratio is 0.13, against 0.82 for the full format (0.921 against 1.120).
The memorised model writes no more running programs than short 1x, writes more syntax errors, and forgets more than
twice as much.

**The pick holds at 2,048 tokens.** Full 1x fails only on generation at 1,024. At 2,048 it would qualify, and short
would then have to beat it by more than 5 points with both seeds positive. It does: +0.281 (seeds +0.438 and
+0.125), lower end +0.109. This check was not registered.

## Audit correction 1: the generation bootstrap seed

`aggregate_e9x.py` line 175 seeds the generation bootstrap with `seed + 1`, that is **2912**. The registration
specified **2911**, which the forgetting bootstrap (line 116) does use. The results JSON and its rendered tables
report `rng_seed: 2911` for everything. The same line is present in the aggregator copy archived on 29 Nov, before
any H100 call. So this is a coding deviation that predates every outcome, not a choice made after seeing data.

Sensitivity, all 128 generation contrasts (256 interval ends), compared with the as-run 2912 intervals:

| Recomputed with | Ends that move | Largest move | Selection conditions | Decision |
|---|---:|---:|---|---|
| 2911, fresh stream | 17 of 256 | 0.031 (two steps of the 1/64 grid) | identical | `short_x1` |
| 2911, one stream continued after the forgetting draws | 17 of 256 | 0.031 | identical | `short_x1` |
| independent seed (20261130), different algorithm | 23 of 256 | 0.063 | identical | `short_x1` |

0 selection-rule changes. Under 2911, three intervals change whether they exclude zero. All three are in the
8-problem `rest` stratum and none enters the selection rule: `short_x10 − base` runs at 1,024 and 2,048, and
`short − full` at 10x at 1,024 (lower end 0.000 becomes +0.031). The four intervals the rule reads (`rung1`, 1,024)
have identical lower ends under every seed. The intervals in this report are the as-run 2912 values; the 1x
`short − full` row is +0.203 to +0.516 under 2911.

## Audit correction 3: the 1,024 vs 2,048 token budget

Share of `rung1` draws that hit the new-token cap, and mean generated tokens:

| Checkpoint | Hit cap at 1,024 | Hit cap at 2,048 | Mean tokens at 2,048 |
|---|---:|---:|---:|
| base | 43.8% | 31.3% | 991 |
| full_x1 s1 / s2 | 68.8% / 68.8% | 25.0% / 15.6% | 1,246 / 1,140 |
| full_x10 s1 / s2 | 87.5% / 87.5% | 21.9% / 25.0% | 1,492 / 1,458 |
| short_x1 s1 / s2 | 0% / 0% | 0% / 0% | 80 / 93 |
| short_x10 s1 / s2 | 0% / 0% | 0% / 0% | 90 / 85 |

Full-trace models hit the 1,024 cap in **69 to 88%** of draws and the 2,048 cap in **16 to 25%**. Short models stop
after about 80 to 93 tokens in `rung1` (101 to 114 in `rest`) and never hit either cap.

Registered budget trade-off ("better short closure and runs at 1,024, a smaller format gap at 2,048 and worse short
D"). Gap at 1,024 minus gap at 2,048, `rung1`, paired by problem and draw:

| Gap (short − full) shrink, 1,024 → 2,048 | Mean | Seeds | 95% interval |
|---|---:|---|---|
| runs, 1x | +0.078 | +0.062 / +0.094 | +0.016 to +0.156 |
| closure, 1x | +0.484 | | +0.359 to +0.609 |
| runs, 10x | +0.125 | +0.219 / +0.031 | +0.031 to +0.250 |
| closure, 10x | +0.625 | | +0.500 to +0.750 |

All exclude zero: the format gap does shrink at 2,048, and the shrink comes entirely from the full format needing
the longer budget. At 2,048, full 1x − base is +0.125 (+0.062 to +0.203) and full 10x − base +0.188 (+0.078 to
+0.328). With F10 positive and F1 positive but uncertain, the prediction holds in all three parts, the third weakly
at 1x.

## Audit correction 4: forgetting by slice (exploratory)

**Exploratory. These within-slice intervals were not registered, and 15 slices are read without a multiplicity
correction.** Treat signs that sit many interval-widths from zero as findings and the rest as description. Each of
the 15 slices is about 6.6% of the bytes, so the eleven Indic slices are 73.3% of the all-document number.

| Group | Docs | Byte share | Base bpb | full_x1 D | short_x1 D | full_x10 D | short_x10 D | short − full at 1x (95%) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| code | 338 | 6.6% | 0.755 | +0.0441 | +0.0542 | +0.0822 | **+0.1508** | +0.0101 (+0.0074 to +0.0126) |
| math | 55 | 6.9% | 0.924 | +0.0684 | +0.0562 | +0.1116 | +0.1332 | −0.0122 (−0.0199 to −0.0034) |
| sci | 170 | 6.6% | 0.828 | +0.0284 | +0.0191 | +0.0490 | +0.0492 | −0.0093 (−0.0109 to −0.0078) |
| en | 140 | 6.5% | 0.995 | +0.0332 | +0.0166 | +0.0556 | +0.0450 | −0.0166 (−0.0195 to −0.0135) |
| Indic (11 slices) | 356 | 73.3% | 1.179 | +0.0143 | +0.0323 | +0.0434 | +0.0682 | +0.0180 (+0.0163 to +0.0197) |

Per Indic slice at 1x (full → short): as +0.033 → +0.074, or +0.010 → +0.041, gu +0.012 → +0.038, kn +0.011 →
+0.035, ta +0.010 → +0.032, bn +0.013 → +0.031, te +0.011 → +0.027, mr +0.015 → +0.022, ml +0.012 → +0.020, hi +0.014
→ +0.017, pa +0.018 → +0.019.

- **The format effect changes sign by slice.** At one pass, short rows forget *less* than full rows on English
  (−0.017), science (−0.009) and math (−0.012), and *more* on code (+0.010) and on **10 of the 11** Indic slices.
  Punjabi is the exception: its interval includes zero and its two seeds disagree in sign. The two seeds agree in
  sign on the other 14 slices.
- **The headline format effect is driven by Indic text.** Indic carries 47% of full 1x's total D and 71% of short
  1x's. The all-document F1 is positive because the evaluation set is three quarters Indic by bytes. On the four
  non-Indic groups together the picture is mixed.
- **Repeating short rows hurts held-out code most.** Short 10x on code is **+0.151 bpb**, a fifth of the base value
  and the largest number in the table. Short − full at 10x on code is +0.069 (+0.062 to +0.075). On English the
  short format still forgets less even at 10x (−0.011, −0.015 to −0.007).
- Three slices (as, math, code) are above 0.05 on their own under short 1x, although the aggregate passes at
  +0.0335. 97 to 100% of documents per slice get worse in every cell: these are broad shifts, not outliers.

A possible mechanism: short rows carry no natural-language targets, so prose is disturbed less, while other scripts
are not rehearsed at all. That would fit, but nothing here tests it; it is a hypothesis.

## Run cost and throughput (H100 against the 29 Nov L4 gate)

The registration's single L4 could not fit the design. The disposable-base timing gate projected 7,484 s of
sequential work on L4, and the study moved to one H100 (Amendments A1 and A2; no scientific parameter changed).

| Item | L4 (29 Nov) | H100 | Ratio |
|---|---:|---:|---:|
| full 10x train, padded tok/s | 13,792 (micro 8,192) | 77,092 (micro 32,768) | 5.6x |
| short 10x train | 18,418 | 87,969 | 4.8x |
| full 1x train | 13,312 | 54,666 | 4.1x |
| short 1x train | 17,169 | 30,945 | 1.8x |
| FP32 forgetting, tok/s (160 windows) | 13,955 | 62,023 | 4.4x |
| 48 rows x 2,048 decode, no stops | 145.6 s | 35.9 s | 4.1x |
| Projected remaining work, sequential | 7,484 s | 1,716 s | **4.4x** |

| Spend | USD |
|---|---:|
| CPU dry run 1 + image build | 0.04010 |
| CPU dry run 2 | 0.03707 |
| H100 timing gate (A1) | 0.10240 |
| Phase 2B run (A2): H100 1.61569, CPU 0.07739, memory 0.05236 | 1.74544 |
| **Study 5 cumulative** | **1.92500** |

The billing report matched the spend ledger exactly. No app or volume was left running.

## What follows for G10 SFT

1. **Hold exposure at one pass over OCR-2; approve no extra epochs.** Both formats, both seeds and both outcome
   families agree: ten passes add +0.030 (full) and +0.042 (short) bpb of forgetting with no generation gain shown.
   A count between 1 and 10 is untested.
2. **Carry `short_x1` into the matched DR2 pilot as a candidate component beside `full_x1`, not as a replacement.**
   Report pass as the primary endpoint, with the `print(0)` control beside every number. Use a panel large enough to
   see passes, and extend unused-test coverage beyond 2 tasks. Keep "runs" and closure as format diagnostics only.
   Do not set a mixture fraction from this study.
3. **Score full-trace models at ≥ 2,048 new tokens.** At 1,024 they are cut off in 69 to 88% of draws and look like
   format failures.
4. **Gate forgetting per slice, not only in aggregate, and report Indic separately.** The aggregate hides opposite
   signs: short rows cost Indic and code, full rows cost English, science and math.
5. **Keep FP32 master weights for SFT at these learning rates.** The first update moved 99.97 to 100% of FP32
   entries (matching a float64 AdamW replay); stored in BF16 it would have moved only 2.2%.
6. **Keep the checkpoints next time.** The eight trained weight files were deleted with the volume, so any further
   probe (a larger panel, per-layer drift, a pass measurement) means retraining (about $1.75).

## Not measured

- **Code correctness.** 0 of 864 draws passed; the panel cannot see correctness at 135M. The informative comparison
  is short 1x against full 1x at a size where passes occur (E9 saw 6.3% of problems at 360M with full traces at
  2,048), with the endpoint and controls of item 2. Nothing was launched.
- **Which ingredient of "short" does the work.** The format contrast bundles supervision length, target composition
  and 16 times fewer supervised tokens.
- Mixture fractions, intermediate epoch counts, RL readiness, DR2 forgetting level (out of registered scope).
- The `rest` stratum on its own (only 2 of 8 problems ever produce a running program; interval touches zero).
- Run-to-run variance: the two seeds share one initialisation and differ only in row order; intervals are over
  documents or problems, not training runs.

## Does not transfer

- **Scale and starting ability.** The 135M base produces no running program at all, so the whole generation effect
  is "learn to close a code block". A capstone base that already closes its turn has no such headroom.
- **Architecture.** In an MoE, code-only rows route to a subset of experts, so forgetting may concentrate in those
  experts or the router.
- **Optimizer and schedule.** AdamW peak 1e-4, 150 updates. "10x" here means ten times more targets per update at a
  fixed 150 updates, not ten times longer training.
- **Tokenizer.** Indic bpb depends on how the tokenizer splits those scripts; re-measure with the capstone
  tokenizer before relying on the slice table.
- **Data.** OCR-2 alone. In the real mix other components act as rehearsal, so the slice pattern will differ.
- **The 0.05 limit** was applied to a base at 1.098 bpb; the same absolute number on a stronger base is a different
  relative loss.

## Reproduce

Study harness code, raw per-document rows and generations are not part of this repository. SHA-256 of the records:

| File | SHA-256 |
|---|---|
| aggregate (`RESULTS_E9_2X2.json`) | `71dfb0ec1f9c8b41db67e5ce774100b53693127a15d9ce66f2a5755e2dfb8ce8` |
| preregistration (`PREREG_E9_2X2.md`) | `3470fcc3b97e4995ce6fb9c0bbb9e771ea2a7dc813651d56c78262844403edcf` |
| independent recomputation (`phase3_verify_h100.json`) | `cd32fd84f44cbf358939cd3ef3d9d20dc66cabf7ab174e864c8cbb3b278ce317` |
| H100 timing gate (`gate_h100.json`) | `8fe027d809db31262f61371aaf27b27e097b9f59041cb51da4fadeaf8429ab65` |

The independent recomputation does not import the study's aggregator. It recomputes every number from the
per-document forgetting files, the generation token ids, the per-draw scoring rows, the per-step train reports and
the payload, and is deterministic (two runs, same hash). It matched the aggregate exactly (largest difference 0.0 on
every D, interval and contrast). A separate Docker re-scoring of all 9 checkpoints x 48 draws x 2 budgets
reproduced 864 of 864 rows. The trained weight files no longer exist, so the reload and writeback results are the
run's own records with a consistent hash chain. Record-keeping note: Amendment A2 gives 02:55 IST as its writing
time, which is after the launch at 02:52:41; file times show it was saved at 02:51:29, before launch, and no outcome
existed until 03:16.
