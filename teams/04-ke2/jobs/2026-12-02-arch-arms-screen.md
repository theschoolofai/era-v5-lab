# Job request: design task 4 arms at 49M: free-GPU screen first

Team 4 (KE2), 28 Nov brief, design task 4 (architecture discovery at 49M: n-gram memory, attention across earlier
layers' outputs, shared multi-token-prediction block, vocabulary dropout rates). Following TSAI's ruling on #1098
(1 Dec: no lab GPU for long 49M runs this week; prove it first on a free GPU, one seed, with a kill rule), this file
asks for no lab GPU time. It is the free-GPU screen; the full-protocol run (2 seeds, 100M tokens) is requested
separately once this screen has measured the rate (see "If the screen is positive"). Background, the four changes
and the stage plan: `teams/04-ke2/handoff/arch_arms/README.md`.

```text
Team:            04-ke2
Owner:           swatibansal
Lead approval:   swatibansal (screen as ruled by TSAI on #1098, 1 Dec)
Question:        At 49M parameters, one seed and 20M p1536 tokens of the same text, which of the seven single
                 changes (vocabulary dropout 0.0 and 0.1, n-gram memory n = 2, 3, 4, depth mix of earlier layers'
                 outputs, shared MTP block) keeps or improves heldout_v1 bits per byte against the base without a
                 speed or memory cost?
Script:          teams/04-ke2/src/units/public_text.py (training text), then teams/04-ke2/src/arch/screen_arch.py
                 (commit: this PR's merge commit). screen_arch.py builds the p1536 byte table once
                 (units/unitvocab.py, units = base), writes one runtime file per arm, trains each arm with Team 5's
                 train_week2.py unchanged (one process per arm, one arm per GPU at a time, base first), applies the
                 kill rule, writes screen.json and screen.md with the sha256 of every input and config.
Config:          teams/05-architecture/configs/arms/ke2_arch/{base,drop0,drop10,ngram2,ngram3,ngram4,dwa,mtp_shared}.yaml.
                 base inherits ../ke2_units/u49m_screen.yaml: u49m.yaml (6 layers, width 384, 6 heads, 2 key-value
                 heads, context 1,024, 8 routed experts plus 1 shared, top-2, KAS v2 input and head, Muon 0.006 /
                 AdamW 0.001, WSD, batch 8 x 1,024) in fp32, because free GPUs have no native bf16. Smoke mode
                 (--smoke --smoke-steps N): outputs are labelled SMOKE. Every other yaml changes one model key.
Runs:            8 arms, seed 1234, 2,442 steps each = 20,004,864 p1536 tokens (2,442 x 8 x 1,024); heldout_v1 at
                 steps 814, 1,628 and 2,442 (6.7M, 13.3M, 20.0M tokens). Same documents in the same order, same
                 windows, same tokenizer in every arm. Base first.

                 | Arm        | Change (one key)                         | Parameters  | vs base    |
                 |------------|------------------------------------------|-------------|------------|
                 | base       | none (u49m screen model, dropout 0.05)   | 60,275,617  | +0         |
                 | drop0      | kas_tok_dropout 0.0                      | 60,275,617  | +0         |
                 | drop10     | kas_tok_dropout 0.1                      | 60,275,617  | +0         |
                 | ngram2     | ngram_memory n=2, 16,384 x 64            | 61,348,769  | +1,073,152 |
                 | ngram3     | ngram_memory n=3, 16,384 x 64            | 61,348,769  | +1,073,152 |
                 | ngram4     | ngram_memory n=4, 16,384 x 64            | 61,348,769  | +1,073,152 |
                 | dwa        | cross_layer dwa                          | 60,275,645  | +28        |
                 | mtp_shared | mtp shared_block, weight 0.3             | 61,554,721  | +1,279,104 |

                 Counts from teams/04-ke2/handoff/arch_arms/params.md (params_table.py; formula = built model).
Inputs:          p1536 tokenizer.json, sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b
                 (teams/05-architecture/harness/week2/artifacts.py, P1536_SHA256; release frozen-p1536), from the
                 private Kaggle dataset <ds>. Byte table built on the machine by unitvocab.py (131,072 x 32, raw).
                 Training text (TSAI confirmed on #1098, 1 Dec): Team 3's public stand-in for sample v0
                 (teams/03-tokenizer/harness/build_public_sample.py, on this branch: FineWeb-2 for 11 Indic languages
                 and Sanskrit, FineWeb-Edu for English; no code, math or science), --total-mb 250, written as JSONL
                 by public_text.py: train_public.jsonl, 250,233,178 text bytes, 0 documents equal to a heldout_v1
                 document, sha256 de461e3f1166f1750da4803fd3e782ec61ca0b29aa252bfe33adf2d78a0d0674 (the #1098
                 screen's file; a rebuild must reproduce the sha or the difference is written down).
                 Held-out text: heldout_v1 (1,059 documents, 3,775,551 bytes) with heldout_v1_sources.jsonl, from
                 teams/05-architecture/heldout_v1/data/ in the repository.
Hardware:        Free GPU: Kaggle 2 x T4 (16 GB each), one arm per GPU, or Colab (one GPU, arms in sequence). fp32.
                 GPU and start time posted on the PR before the run.
Max time:        About 15 GPU h: 20,004,864 tokens / 2,914 tokens/s = about 1.9 h per arm, from the base model's
                 measured rate on one T4 in the #1098 screen
                 (teams/04-ke2/jobs/evidence/2026-11-30-units-49m/screen/screen.md: A0 2,914 tokens/s, 4.02 GB).
                 About 8 h wall on two T4s; less when arms are killed; the mtp_shared arm is slower than the base's
                 rate because its shared head scores twice per step. Kaggle's 12-hour session is the hard limit;
                 screen.json and screen.md are written when the last arm ends; if the session ends first, the
                 per-arm metrics.jsonl and <arm>.log files are the evidence, and the remaining arms run in a second
                 session with --arms <remaining> (the script always re-runs the base first, so that session costs
                 one base run more; both sessions' files are kept).
Measures:        heldout_v1 bits per byte on the stored NFC bytes at steps 814, 1,628, 2,442 for every arm;
                 median tokens/s over the last 90% of steps; peak GPU memory (the trainer's gpu_peak_gb); for
                 mtp_shared, tokens/s and peak GB include the trainer's second full-width head pass (its MTP
                 branch scores the 131,072-wide head over every position again and ignores run.head_chunk), so
                 most of that arm's cost is the second head pass, not the 1.28M-parameter block;
                 parameters from params.md; idle time per GPU: screen.json's wall_seconds against the started and
                 finished lines of the console log (an arm's run time is its finish minus its start), idle =
                 wall minus the sum of that GPU's arm times; reported per GPU.
Kill rule:       TSAI's #1098 rule: at the 2/3 point (step 1,628, 13.3M tokens), an arm whose bpb is more than
                 0.004 above the base's at the same step is stopped and reported as a negative result. The base
                 always runs to the end. An arm whose process exits with a nonzero code is reported as such,
                 not as killed.
Expected result: all eight arms finish or stop by the kill rule with finite loss; a table with 8 rows (bpb per
                 point, difference vs base at step 1,628, tokens/s, peak GB, steps, result) and one sentence per
                 arm, negative results written down. Guess, so a surprise shows: drop0 and drop10 within 0.004
                 of the base either way; the n-gram arms slightly better on the Indic slices and about 5% slower;
                 dwa within noise of the base at this depth; mtp_shared not better on next-token bpb at 20M and
                 the slowest arm.
Outputs:         screen.md (table, provenance, exact commands), screen.json, per-arm logs (<arm>.log), per-arm
                 metrics.jsonl and manifest.json, table.log, the pre-flight smoke's base.log and table.log; under
                 teams/04-ke2/jobs/evidence/2026-12-02-arch-arms-screen/ (screen/ and preflight/); under 5 MB.
Test log:        On this branch (1 Dec):
                 python -m pytest teams/05-architecture/tests/test_week2_arch_arms.py -q  32 passed, 11 subtests
                 python -m pytest teams/04-ke2/tests/test_arch_screen.py -q               5 passed
                 python -m pytest teams/04-ke2/tests/test_units.py -q                     17 passed, 1 skipped
                 python teams/05-architecture/harness/sizing.py --check                   t1, t2, t3, dryrun2 OK
                 screen_arch.py --dry-run: 8 commands, 8 runtime files, no training. Not a speed or quality result.
```

## Command

From the repository root, as run on Kaggle (2 x T4, internet on, Kaggle's own torch and tokenizers; `<ds>` is the
private dataset with the p1536 tokenizer file). `build_public_sample.py` is on this branch, so no fetch from main is
needed.

Step 1, the training text (skip if the #1098 screen's train_public.jsonl is attached as a dataset; check its sha256):

```bash
python teams/04-ke2/src/units/public_text.py --work /kaggle/working/public --out /kaggle/working/train_public.jsonl \
  --total-mb 250 --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl
sha256sum /kaggle/working/train_public.jsonl   # expect de461e3f1166f175...
```

Step 2, pre-flight: a 3-step smoke of `base` with the real p1536 table. The trainer's byte-table check
(`week2/artifacts.py`: format_version 2, kind raw, tokenizer_sha256, content hash, 131,072 x 32, every row against
`raw_token_bytes`) has never run on a table from `units/unitvocab.py` with units = base under
`--tokenizer-release frozen-p1536`; the #1098 screen went through `run_units.py` with release `units`. The check runs
when the trainer starts, so a failure shows in the first minute of `base.log`. Keep `table.log` and `base.log` under
`preflight/`. Do not start step 3 until this step exits 0.

```bash
python teams/04-ke2/src/arch/screen_arch.py \
  --p1536 /kaggle/input/<ds>/tokenizer.json \
  --train-data /kaggle/working/train_public.jsonl \
  --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
  --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \
  --arms base --steps 3 --gpus 0 --out /kaggle/working/arch_preflight
```

(`--device cpu` works too, on a machine without a GPU; the check is the same, the three evaluations are slower.)

Step 3, the screen:

```bash
python teams/04-ke2/src/arch/screen_arch.py \
  --p1536 /kaggle/input/<ds>/tokenizer.json \
  --train-data /kaggle/working/train_public.jsonl \
  --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
  --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \
  --arms base,drop0,drop10,ngram2,ngram3,ngram4,dwa,mtp_shared --steps 2442 \
  --out /kaggle/working/arch_screen --gpus 0,1
```

screen_arch.py writes one runtime file per arm, `teams/05-architecture/configs/ke2_arch_runtime_<arm>.yaml` (the
trainer reads runtime files only from that folder); they are not committed. Checkpoints are off (`--no-checkpoint`)
unless `--keep-checkpoints` is given; none is needed for this screen.

## What the screen cannot tell

One seed, one model size (6 layers, width 384), 20M tokens, smoke mode in fp32 on a T4: a screen, not the answer. A
difference under about 0.004 bits per byte is within what one seed can move, so an arm "within 0.004" is "not
distinguishable", not "equal". The training text is a public stand-in with no code, math or science, so bits per byte
on those heldout_v1 slices is high for every arm; the lab's staged training text is not in the screen. Depth and width
are fixed, so the depth mix (dwa, 28 parameters at 6 layers) is tested at the depth where it has the least to mix,
and the shared MTP block is tested where one extra block is a large share of the stack. Nothing here is a claim about
the 2B model. The n-gram memory is scored on the plain packed-rows path only; TST bag training bypasses it. The
shared KAS head draws a second vocabulary-dropout mask inside the MTP block, so the mtp_shared arm's random stream
differs from the base's after step 0 (its data order does not). The n-gram table, an embedding, is on Muon by Team 5's
shape rule; whether a lookup table belongs on AdamW is open for the lead or TSAI.

## If the screen is positive

The result goes on the PR and into `lab5_evidence.md` row 4. A survivor is an arm that, at step 2,442 (20M tokens),
is within 0.004 bpb of the base or better, with median tokens/s at least 0.9 x the base's and peak GB at most 1.1 x
the base's, all from the same screen. For the survivors, Team 4 writes a stage 2 job request to TSAI for the full
protocol: seeds 1234 and 1235, 100M tokens = 12,207 steps of 8 x 1,024 (as
`teams/05-architecture/configs/arms/ke2_units/u49m_p1536.yaml`), the base plus the survivors, same text order, same
measures, GPU hours from the rates this screen measures (about 5 x the screen's per-arm time at the same rate, before
any bf16 speed-up on the lab GPU). An arm that beats the base on bpb but fails the speed or memory rule is written down
as "helps bpb at a cost" and not requested, unless TSAI asks for it. Arms killed or not better are negative results and
stay in the table.
