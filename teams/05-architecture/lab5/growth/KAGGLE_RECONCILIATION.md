# Kaggle screening reconciliation into PR #897

The uploaded ZIP and the T4 growth-notebook source overlay were reconciled into
the G5 harness and tests. A pre-edit backup and per-file hashes are recorded in
`evidence/kaggle-screen-v1/source-reconciliation.json`. Existing unchanged code
was retained. The original notebook and frozen run are not modified.

## Integrated

- Frozen stage DAG, per-seed whole-batch token accounting, strict input/code pins,
  verified completion skips, role-checked parent conversion and native resume.
- Prepared shard-window input with BOS/EOS and explicit byte accounting; data-pool
  preparation, dedup/selection receipts and associated tests.
- Main supplies the shared optimizer implementation. The package-specific zero-gradient
  guard and unrelated optimizer test edits were excluded from this growth change.
- Explicit bounded engineering-screening support from the notebook. Scientific
  budget/precision gates are unchanged. Screening output remains quality-ineligible.
- The actual user-supplied Kaggle frozen manifest and configuration audit.

## Important boundaries

The actual run is 24 arms/seeds, 6,416,897 scheduled targets, Torch 2.11.0+cu130,
FP32. The frozen acceptance text incorrectly says BF16; resolved configs are
authoritative and the discrepancy is retained as an erratum. Model totals are
52.63M dense, 52.67M MoE, 73.15M depth-grown and 115.69M expanded. The last exceeds
the brief's 100M ceiling. The 200k-target continuations are screening, not the
required 100MÃ¢â‚¬â€œ500M per-growth-step evidence. Do not rewrite those frozen inputs.

Latest class main was merged on 29 November. G7 `ckpt.py` follows main rather
than the package local patch. Native and scientific/DCP paths must be requalified
after that merge; earlier dependency assessments are historical. The readiness
checker must pass against the selected implementation; missing state is never
silently filled. G6 mixture-loader compatibility remains provisional.

Raw token binaries, tokenizer and byte table are external artifacts, not added
to Git. Their hashes/locations are in the frozen manifest and dataset declaration.
The official heldout file already exists in the repo under heldout_v1/data and
matches the packaged hash; portable package paths differ.

Notebook orchestration (parallel seed processes, bounded checkpoint segments,
isolated recovery-verification namespace and storage cleanup) is still embedded
in the notebook and needs review before becoming a general repository CLI.
Completed Kaggle metrics, summaries, conversion receipts and evidence hashes are
pending download. No training quality or production readiness is claimed here.

## Historical verification before the latest main merge

G5 regression: 397 passed, 3 skipped, 1 deselected, 117 subtests passed;
2 FlashAttention-only tests failed because the local Windows Torch 2.5.1 build
was compiled without FlashAttention. No model change was made for that environment
limitation. Two G7 checkpoint test files were excluded and one real-G7 KAS test
was deselected pending the checkpoint reconciliation described above. The old
head-grouping test was updated to assert TSAI's 2D Muon / 1D AdamW policy.
Git diff whitespace check passed. These checks do not establish trained quality.


## Archived launcher

See [kaggle/README.md](kaggle/README.md) for the notebook, editable screening plan,
external input layout and strict separation from the updated-main launcher.

## Post-main focused verification

72 growth tests and 37 subtests passed after merging class main. See
evidence/post-main-growth-tests.txt. Scope: study freezing, shard windows,
reference/sparse/depth/expert conversions and native/stage-state mechanics.
This does not qualify G7 DCP, the external routing window, or trained BPB results.
