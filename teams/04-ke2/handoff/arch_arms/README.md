# Design task 4: architecture discovery at 49M (Team 4, KE2)

Owner `swatibansal`. Lab 5 brief (TSAI, 28 Nov 2026), design task 4 for Team 4. This folder holds the parameter
table (`params.md`) and this note; the code lives in Team 5's harness and in `teams/04-ke2/src/arch/`. Stage 0 only:
code, tests, counts and a dry run. No GPU has run yet, so this file has no bits-per-byte number.

## 1. What the brief asks

The brief's sentence: "Architecture discovery at 49M (protocol below): an n-gram memory on the input side
(n = 2, 3, 4), attention across earlier layers' outputs, a shared multi-token-prediction block, vocabulary dropout
rates."

Its "Rules for every architecture experiment", one line each, and how this work meets them:

1. Small model, fixed token budget (49M to 100M parameters, 100M to 500M tokens), same data order, same seed list
   (at least 2 seeds), one change at a time. Here: the 49M-class u49m model, one model key per arm, seed 1234 in
   the screen and seeds 1234 and 1235 in the full run (section 5).
2. Report bits per byte on the same held-out bytes, tokens per second, peak memory; a change that helps bpb and
   costs half the speed is not a win. Here: heldout_v1 bpb, median tokens/s, peak GB per arm, all from the
   trainer's metrics.jsonl.
3. Write down negative results. Here: every arm gets a row and a sentence in screen.md, killed arms included.
4. Say what the small test cannot tell (scale, depth, data mix). Here: section 7.

The "stop wasting compute" rules also apply: measure the rate before you scale (section 5, stage 1 gives the rate
for stage 2), report idle time (the job request's Measures), every number comes with a command or file (every number
in this file names its file).

TSAI's ruling on #1098 (1 Dec): no lab GPU for long 49M runs this week; prove it first on a free GPU (Colab,
Kaggle), one seed, with a kill rule. The stage plan in section 5 follows that ruling.

## 2. The four changes, in plain words

Every change is off unless an arm's yaml names its key, and every one starts as the identity: at step 0 a model with
the key computes the same numbers as the base, and only the extra parameters differ. The parameter costs below are
from `params.md` (base 60,275,617 parameters, the A0 count in
`teams/04-ke2/jobs/evidence/2026-11-30-units-49m/screen/A0/manifest.json`). The optimizer group of each new tensor
follows Team 5's shape rule (`teams/05-architecture/harness/week2/optim.py`, `uses_muon`): every 2D matrix goes on
Muon, every 0D or 1D tensor on AdamW.

**Vocabulary dropout rate** (`model.kas_tok_dropout`; `KASHead` in `teams/05-architecture/harness/week2/kas_v2.py`).
The KAS head keeps one learned correction row per token id (`tok_u`). During training a random share of those rows is
switched off each step, so the head cannot lean on any single row; like a teacher who covers a few flash cards each
round so the student learns the rule, not the cards. The base runs 0.05 (dry run 2's value, unchanged default). The
arms `drop0` (0.0) and `drop10` (0.1) move only that number. Cost: 0 parameters. Nothing new to optimize. Design
choice (Team 4, not from the brief): 0 and 0.10 against the 0.05 base; a rate of 0 draws no random numbers, so that
head gives the same logits in train and eval (test `KasDropoutKeyTests.test_zero_rate_draws_no_mask_and_matches_eval`).
The data order is the loader's own generator's in every arm (`week2/data.py`), whatever the rate.

**N-gram memory on the input side** (`model.ngram_memory: {n, buckets, dim}`; `NGramMemory` in
`teams/05-architecture/harness/week2/arch_arms.py`). Besides the embedding of the current token, the model looks up a
small vector for the last n tokens together, like a phrase book that has an entry for "New York" and not only for
"New" and "York". The n ids are hashed (Horner's rule with the multiplier 1,000,003, modulo 2^31 - 1, then modulo the
bucket count) into a table of 16,384 rows x 64, and a 64 x 384 projection adds the row to the embedding. The table
starts at std 0.02 and the projection at zero, so the memory adds nothing at step 0. The module is built last in
`LanguageModel.__init__` (it acts first, but its tensors draw from the RNG), so at the same seed every shared tensor
of an n-gram arm equals the base's (test `SameSeedSharedWeightsTests`). A window that would cross a packed-document boundary, or start before the row, adds
nothing. Cost: +1,073,152 parameters for each of `ngram2`, `ngram3`, `ngram4` (16,384 x 64 + 64 x 384). Both tensors
are 2D, so both go on Muon by the shape rule (test `NGramMemoryArmTests.test_both_tensors_go_on_muon_by_the_shape_rule`);
the `nn.Embedding` table on Muon is a consequence of that rule, flagged in section 6. Team 4 choices, not from the
brief: the table size (16,384 x 64, +1.8% on the base, one size for all three n so the arms differ only in n; the
budget line is the reason), the std 0.02 table init (a common table init; Team 5's input table uses its own
scale), and the hash multiplier 1,000,003 (a prime below 2^20, so the Horner step stays in int64).

**Attention across earlier layers' outputs** (`model.cross_layer: dwa`; `DepthMix` in `arch_arms.py`). In the base,
block i reads only block i-1's output. With this key, block i (and the final norm) reads a learned weighted mix of
the embedding output and every earlier block's output, like an editor who re-reads all earlier drafts, not just the
latest one, with a dial per draft. This is DenseFormer-style depth-weighted averaging (Pagliardini et al., 2024).
Each consumer has one 1D weight vector, initialised one-hot on the latest output, so the mix is the identity at
step 0. Cost: +28 parameters (1 + 2 + ... + 7 at 6 layers). All 1D, so AdamW by the shape rule (test
`DepthMixArmTests.test_weights_are_1d_so_adamw_owns_them`). Design choice (Team 4): the weights are unconstrained (no
softmax, no normalisation), as in the DenseFormer paper. The mix runs in fp32 outside autocast and returns in the
inputs' dtype, so under bf16 the residual stream stays fp32 as in the base (test
`DepthMixArmTests.test_identity_under_bf16_autocast`).

**Shared multi-token-prediction block** (`model.mtp_mode: shared_block`, with `mtp: true` and `mtp_weight: 0.3`;
`SharedMTPBlock` in `teams/05-architecture/harness/week2/model.py`). Multi-token prediction asks the model to guess
the token after next as well as the next one, a second small homework question each step. Team 5's existing
`mtp: true` does that with a second 384 x 131,072 output matrix, 50,331,648 parameters at this shape, which alone
breaks the 49M-to-100M budget. The shared block instead adds one extra pre-norm block (attention, a dense SwiGLU of
the expert width 768, three norms) on top of the final hidden states and scores the second-next token through the
model's own KAS head; no V x d matrix. Cost: +1,279,104 parameters. The block's matrices go on Muon, its three norm
gains on AdamW (the AdamW count rises by 1,152 in `params.md`). The block is not the identity in the strict sense
(it is a new loss term), but the next-token path is unchanged, and the loss is `ntp + 0.3 * mtp`; the 0.3 is a cited
value (Team 6's V4 weight), not a Team 4 choice. Design choice (Team 4): expert-width SwiGLU (768) rather than a
wider dense FFN, to keep the cost near the n-gram arms'. Where the arm's cost comes from: the trainer's MTP branch
(`train_week2.py`, the `return_mtp=True` call) scores the full 131,072-wide head over every position a second time
and ignores `run.head_chunk`, so the arm's tokens/s loss and its extra peak memory (about one more 1,024 x 131,072
fp32 logits tensor and its gradient at micro-batch 1, about 0.5 GB each) come mostly from that second head pass, not
from the 1.28M-parameter block. The shared KAS head also draws a second vocabulary-dropout mask per microbatch in
that pass (section 6).

## 3. Baseline identity

With every new key absent the model is byte-identical to the base: no new module, no new parameter, the same
initialisation order and RNG draws (the linear MTP head is still built before the KAS head). Checked by
`BaselineUnchangedTests` in `teams/05-architecture/tests/test_week2_arch_arms.py` (no key means no new module and no
new parameter; the u49m arm still validates), by the identity-at-init tests of each module
(`NGramMemoryArmTests.test_equals_baseline_at_init_and_adds_the_formula_parameters`,
`DepthMixArmTests.test_identity_at_init_and_parameter_count`,
`SharedMTPBlockTests.test_linear_mode_is_today_s_head`), by `SameSeedSharedWeightsTests` (at the same seed, with no
state copied, every tensor an arm shares with the base is equal to the base's, for the n-gram, dwa and mtp_shared
arms), and by `harness/sizing.py --check`, which still passes for t1, t2, t3 and dryrun2 (formula = model for all
four; run on this branch).

One trainer-side regression was found and fixed on this branch. The unit-arm head subclass in
`teams/04-ke2/src/units/methods.py` (`make_head_class`) overrode `KASHead.__init__` without the new `tok_dropout`
argument, so a unit arm with `model.kas_tok_dropout` set would have failed to build. The fix passes the argument
through; two guard tests in `teams/04-ke2/tests/test_units.py` check the default 0.05 and a set rate of 0.1:
`MethodTests.test_installed_head_takes_the_model_dropout_key` and
`HeadParityTests.test_tok_dropout_passes_through_the_unit_head`.

## 4. How to run

From the repository root. The three test files and the counts measured on this branch (1 Dec):

```bash
python -m pytest teams/05-architecture/tests/test_week2_arch_arms.py -q   # 32 passed, 11 subtests passed
python -m pytest teams/04-ke2/tests/test_arch_screen.py -q                # 5 passed
python -m pytest teams/04-ke2/tests/test_units.py -q                      # 17 passed, 1 skipped
```

The parameter table (`params.md`; exit code 1 if any formula differs from the built model):

```bash
python teams/04-ke2/src/arch/params_table.py --out teams/04-ke2/handoff/arch_arms/params.md
```

The screen, as in the docstring of `teams/04-ke2/src/arch/screen_arch.py`:

```bash
python teams/04-ke2/src/arch/screen_arch.py --p1536 tokenizer.json --train-data train_public.jsonl \
    --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
    --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \
    --arms base,drop0,drop10,ngram2,ngram3,ngram4,dwa,mtp_shared --steps 2442 \
    --out /kaggle/working/arch_screen --gpus 0,1
```

It builds the p1536 byte table once (`units/unitvocab.py` with units = base), writes one runtime file per arm with
heldout_v1 evaluation at 1/3, 2/3 and 3/3 of the steps, trains each arm with Team 5's `train_week2.py` in fp32 smoke
mode (one process per arm, as many at a time as there are GPUs, the base first), applies the kill rule, and writes
`screen.json` and `screen.md` with the sha256 of every input and config and the git head. Options: `--dry-run`,
`--device cpu|cuda`, `--seed`, `--kill`, `--poll-seconds`, `--keep-checkpoints`, `--trainer-arg`.

The dry-run check (prints the eight trainer commands and writes the runtime files, trains nothing; works on a laptop
with no tokenizer file):

```bash
python teams/04-ke2/src/arch/screen_arch.py --p1536 tokenizer.json --train-data train_public.jsonl \
    --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
    --out /tmp/arch_dry --gpus 0,1 --dry-run
```

Run on this branch: 8 commands printed, 8 runtime files written to `teams/05-architecture/configs/`
(`ke2_arch_runtime_<arm>.yaml`; delete them afterwards, they are not committed).

## 5. Stage plan

**Stage 0 (this PR).** Code, tests, parameter counts, dry run. No GPU. Deliverables: the modules and keys, the eight
arm yamls, `params.md`, the screen script, this file and the job request
`teams/04-ke2/jobs/2026-12-02-arch-arms-screen.md`.

**Stage 1 (free-GPU screen).** One seed (1234), 20M tokens per arm (2,442 steps x 8 x 1,024 = 20,004,864 p1536
tokens), the eight arms, heldout_v1 bpb at steps 814, 1,628 and 2,442, kill rule against the base at step 1,628
(margin 0.004 bpb, TSAI's value on #1098, not a Team 4 choice; the base always runs to the end). GPU-hours estimate, from the rate the #1098 screen measured for
the same base model on one T4 in fp32 smoke mode (`teams/04-ke2/jobs/evidence/2026-11-30-units-49m/screen/screen.md`:
A0 2,914 tokens/s, 4.02 GB peak): 20,004,864 / 2,914 = 6,865 s, about 1.9 h per arm; eight arms about 15.3 GPU h;
about 7.6 h wall on two T4s (four arms each), less when arms are killed, more for `mtp_shared`, whose shared head
scores twice per step. The estimate uses the base's rate for every arm; the measured rates come out of the run.
Pre-flight: before the eight-arm session, a 3-step smoke of `base` with the real p1536 table (section 6, byte-table
check), its log kept with the evidence.

**Stage 2 (full protocol, TSAI job request).** Survivors of stage 1 at 2 seeds (1234 and 1235) and 100M tokens
(12,207 steps, as in `teams/05-architecture/configs/arms/ke2_units/u49m_p1536.yaml`), requested from TSAI after
stage 1 gives the measured rate per arm. A survivor is an arm that, at the 20M point, is within 0.004 bpb of the
base or better, and whose median tokens/s is at least 0.9 x the base's and whose peak GB is at most 1.1 x the base's
(both measured in the same screen on the same GPU type). An arm that beats the base on bpb but fails the speed or
memory rule is written down as "helps bpb at a cost" and is not requested; TSAI can overrule.

## 6. Differences from the reference check and known limits

- Smoke mode (`--smoke --smoke-steps N`): the only trainer mode that runs without the lab's approvals; outputs are
  labelled SMOKE.
- fp32 on a T4: free GPUs have no native bf16 and the trainer refuses bf16 there (`u49m_screen.yaml`). The lab's
  runs are bf16; the dtype may move numbers by a small amount.
- Public stand-in training text (Team 3's `build_public_sample.py`, via `teams/04-ke2/src/units/public_text.py`):
  FineWeb-2 for 11 Indic languages and Sanskrit, FineWeb-Edu for English; no code, math or science. bpb on those
  heldout_v1 slices is high for every arm.
- One seed in stage 1. A difference under about 0.004 bpb is within what one seed can move; stage 2 has two.
- The trainer's MTP branch (`train_week2.py`, the `return_mtp=True` call) scores the full 131,072-wide head over
  every position a second time and ignores `run.head_chunk`. The `mtp_shared` arm's tokens/s loss and extra peak
  memory (about one more 1,024 x 131,072 fp32 logits tensor and its gradient at micro-batch 1) therefore come mostly
  from the second head pass, not from the 1.28M-parameter block; the screen's tokens/s and peak GB for that arm
  include it.
- The shared KAS head draws a second vocabulary-dropout mask per microbatch in that pass (a documented consequence
  of sharing the head; `SharedMTPBlock` docstring). The `mtp_shared` arm's RNG stream therefore differs from the
  base's after step 0; its data order does not.
- Code identity. Adding `week2/arch_arms.py` and editing `model.py`, `config.py` and `kas_v2.py` changes the
  trainer's code identity (`train_week2.py` hashes every `week2/*.py` into the checkpoint identity), so an in-flight
  committed run resumes on this branch only with `--resume-allow-change` (smoke runs only). The same holds for every
  week2 change.
- TST bag training (`week2/tst.py`) calls `hidden_from_embeddings` directly, so the n-gram memory is bypassed under
  TST. The arms run with `run.tst` off: neither `u49m.yaml`, `u49m_screen.yaml` nor their parent `t1.yaml` sets it,
  and the trainer treats an absent key as off.
- `nn.Embedding` tables (the n-gram table) go on Muon by the shape rule, like Team 5's own input tables. Whether a
  lookup table should rather be on AdamW is a lead or TSAI decision; the arm reports what the rule gives.
- The runtime files `teams/05-architecture/configs/ke2_arch_runtime_<arm>.yaml` are written by the screen and
  untracked by convention (the trainer reads runtime files only from that folder), like the #1098 screen's
  `ke2_screen_runtime_*` files.
- Byte-table pre-flight. The trainer's `week2/artifacts.py` check (format_version 2, kind raw, tokenizer_sha256,
  content hash, 131,072 x 32, every row against `raw_token_bytes`) has never been exercised on a table from
  `units/unitvocab.py` with units = base under `--tokenizer-release frozen-p1536`; the #1098 screen went through
  `run_units.py` with release `units`. So the job starts with a 3-step smoke of `base` on the real p1536 and records
  its log before the eight-arm session.
- Parameter counts are for the p1536 vocabulary (131,072 ids); the base is 60.3M, above the 49M name because the
  KAS head grows with the list (`u49m.yaml`).

## 7. What the small test cannot tell

- Depth and width: one shape (6 layers, width 384). A memory, a depth mix or an extra block may matter more or less
  at 12 or 24 layers.
- Data mix: one public stand-in text with no code, math or science; the lab's staged training text is not in the
  screen.
- The effect at the 2B shape: nothing here is a claim about the V5 model; the screen ranks changes at 49M.
- Two seeds: stage 1 has one; the protocol's two seeds come in stage 2.
- The n-gram arms are scored only on the plain packed-rows path; TST training is not in the screen.

## 8. Files on this branch

| File | Change |
|---|---|
| `teams/05-architecture/harness/week2/arch_arms.py` | new: `ngram_buckets`, `NGramMemory`, `DepthMix` |
| `teams/05-architecture/harness/week2/model.py` | `SharedMTPBlock`; `LanguageModel` builds the n-gram memory, depth mix and shared block from the keys; `kas_tok_dropout` passed to the head |
| `teams/05-architecture/harness/week2/kas_v2.py` | `KASHead(..., tok_dropout=0.05)` |
| `teams/05-architecture/harness/week2/kas_terms.py` | docstring follows the configurable rate |
| `teams/05-architecture/harness/week2/config.py` | the four keys allowed and validated (`kas_tok_dropout`, `ngram_memory`, `cross_layer`, `mtp_mode`) |
| `teams/05-architecture/harness/sizing.py` | groups `ngram`, `depth_mix`, shared-block `mtp`; `--check` reads the keys |
| `teams/05-architecture/configs/arms/ke2_arch/base.yaml` | the base (inherits `../ke2_units/u49m_screen.yaml`) |
| `teams/05-architecture/configs/arms/ke2_arch/drop0.yaml`, `drop10.yaml` | vocabulary dropout 0.0 and 0.1 |
| `teams/05-architecture/configs/arms/ke2_arch/ngram2.yaml`, `ngram3.yaml`, `ngram4.yaml` | n-gram memory, 16,384 x 64 |
| `teams/05-architecture/configs/arms/ke2_arch/dwa.yaml` | depth mix |
| `teams/05-architecture/configs/arms/ke2_arch/mtp_shared.yaml` | shared MTP block, weight 0.3 |
| `teams/05-architecture/tests/test_week2_arch_arms.py` | new: 32 tests for the keys, modules, baseline identity, same-seed shared weights, bf16 identity and arm configs |
| `teams/04-ke2/src/arch/__init__.py` | new, empty |
| `teams/04-ke2/src/arch/params_table.py` | new: parameter table, formula against the built model |
| `teams/04-ke2/src/arch/screen_arch.py` | new: the free-GPU screen |
| `teams/04-ke2/handoff/arch_arms/params.md` | new: the parameter table |
| `teams/04-ke2/handoff/arch_arms/README.md` | new: this file |
| `teams/04-ke2/jobs/2026-12-02-arch-arms-screen.md` | new: the free-GPU screen job request |
| `teams/04-ke2/src/units/methods.py` | the unit-arm head subclass passes `tok_dropout` through |
| `teams/04-ke2/tests/test_units.py` | two guard tests for that pass-through |
| `teams/04-ke2/tests/test_arch_screen.py` | new: 5 tests for the screen's summary, kill rule, report and exit code |
