# Native trainer growth-stage integration

The growth path now uses the existing `train_week2.py` loop and original-byte BPB scorer. No second training loop or alternative optimizer algorithm is introduced.

## Workflow

1. Run a fresh functional dense stage with `--growth-stage dense-stage.json`.
2. Declare the next stage and pin its parent's `checkpoint.pt` and `manifest.json` hashes.
3. Use the target arm with `--growth-stage ... --prepare-only` to emit a native step-zero template. This performs no evaluation or optimizer updates.
4. Run `prepare_growth_stage.py` with the parent, template, tokenizer and byte table. It verifies matching data/artifacts/code/environment/seed, loads the native factory, validates role-based conversion, transfers optimizer state, preserves sampler/RNG, and emits a new stage-zero checkpoint plus conversion receipt/completion marker.
5. Start that stage through the existing `--resume` path, using the target arm and unchanged stage declaration. New-stage schedule progress starts at zero; ordinary later resumes continue the saved schedule. Cumulative source-token exposure stays explicit.

Supported transition kinds: `continue` (matched same-model control), `upcycle`, `depth`, `experts`; a root uses `dense`. Hash-bound JSON declarations record an explicit conversion seed or layer map. The source is required to have completed updates. Historical name-grouped optimizer checkpoints are not migrated silently.

New engineering metrics record optimizer milliseconds/share, batch-fetch time, useful-token throughput, cumulative scored tokens and CUDA peak allocated memory where applicable. The existing padded-input throughput field remains unchanged. Batch-fetch time is not claimed as measured GPU idle time.

## Current gate

Growth integration currently requires native file checkpoints and `--smoke`. It does not bypass the existing trainer's quality approval/held-out checks or certify Team 7 DCP growth transitions. Quality runs remain disabled for this feature until the protocol, complete data preparation and evaluation inputs are frozen. Optimizer shape membership is audited and old native grouping is rejected.

The growth branch does not silently include unmerged optimizer changes. Testing used an isolated checkout combining #913 head `80989a6ed5a691fd9946822c59b146f8a6638f43` and #899 head `67dc1f46566635520bfd694188f65e5e0bb27644`. Those are explicit test dependencies.

## Evidence

- 119 regression tests and 49 subtests pass, including native model/schedule/smoke/checkpoint tests and the growth/state suites. Five expected single-process/deprecation warnings were recorded.
- Eight real-text native smoke paths pass: dense, dense continuation control, upcycle, three depth maps, expert expansion and depth-plus-expert expansion.
- Seven converted paths match uninterrupted versus interrupted/resumed model, optimizer, sampler, RNG and loss traces exactly.
- Inputs are a few short, unmodified whole documents selected from the supplied pilot train/validation splits, using the real frozen-p1536 tokenizer and raw-byte table. The held-out denominator is original UTF-8 bytes through the lab scorer.
- Bodies are tiny, with four CPU updates per stage. These are engineering integration checks, not 49M–100M architecture comparisons, approved held-out evaluation, a trained compatible source or GPU throughput evidence. Sample selection is not representative.

`check_native_growth_pipeline.py` reproduces the smoke in an isolated integration checkout. It records commands, source/sample hashes, per-stage scored/cumulative tokens, held-out byte counts and BPB values explicitly marked ineligible for quality comparison. It does not upload anything or start a sustained run.

Remaining: promote/test the agreed dependency revisions, freeze real experiment inputs/budgets, add full quality-mode protocol checks and orchestration, coordinate router recovery, and complete target-stage tables from Tanmay's provisional #906 specifications. B3's 5.8% active ratio remains a documented deviation from the brief's 2–3%; its memory/offload numbers are estimates.
