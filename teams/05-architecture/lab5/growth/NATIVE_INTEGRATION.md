# Native trainer growth-stage integration

**Evidence-only PR after TSAI’s split request.** Trainer edits, growth operators and their tests are separated into `g5-lab5-growth-implementation`. Implementation descriptions and test results below refer to recorded revisions, not code landing in this PR. See [reproduction scope and frozen source](REPRODUCTION_SCOPE.md).



## Current main integration, 30 November



The cleaned growth patch was checked on main `a485a151`, including merged #1084 and #991. **580 tests passed, 12 skipped, 125 subtests passed** in the full G5 CPU suite (PyTorch 2.14.1, Windows). A focused default-training/#1084 selection passed 56 tests and 17 subtests. The actual trainer with growth unused matches main for model, optimizer, stream, RNG, loss traces, checkpoint keys and identity hash; it does not rely on stored cross-platform numeric goldens.



Fixed during integration: growth-only identity fields had invalidated ordinary-run evidence, and an optional retention addition had changed the default from two local copies to three. Growth identity/history fields are now opt-in; default retention is unchanged. A sealed arm and explicit screening stage are required before puzzle initialization/family protection, so an arm cannot silently start random experts. The duplicate per-step routing toggle was removed.



**No optimizer algorithm or default grouping changed.** #1084's merged tests pass. The current studies use router Muon; TSAI's newly authorized A8 router-on-AdamW ablation is separate work, not silently enabled in growth or the queued LR package.



### Cross-team source-pin compatibility



The broader recheck found that G10 RouteReplay deliberately hashes the source of the shared `MoE.forward`. Optional branches inside that function broke its guard even with growth disabled. The shared function is now exactly main (SHA256 `12a237ec0ae62ee51498d1fd24972d9e21e20572e3be0a8cf1b1af4538d4b6ce`). Growth-family sampling and diagnostics live in `week2/growth_runtime.py`, activated explicitly only in growth workflows.



Activation preserves parameter objects, state-dict keys and tensors. Exported state-dicts load strictly into the ordinary lab model; the runtime class is not serialized into native checkpoint weights. Activation refuses an existing instance-level forward override, and refuses an unreviewed base-forward revision. Live growth runtime and route replay are not silently composed. No G10 pin or other team's code was changed.



Post-fix checks: 580 G5 tests / 125 subtests (12 skips), 41 G10 route-replay tests and six G9 model/scorer tests pass. Selected G7 checkpoint tests pass eight; G8 monitoring passes 36. G10 artifact-adapter tests have one pass and 35 skips without their external fixtures; HF rollout tests need missing Transformers and are not certified. No new GPU/distributed qualification is claimed. The completed LR study retains its original code identity.



### Upstream loader boundary



#991 supplies the merged G6 loader. #1006 remains the owner of G5's mixture adapter, trainer CLI and CheckpointProgress hooks. Those borrowed changes are excluded from this growth implementation. Packed preparation reports #1006 as an explicit dependency and never substitutes another loader. Ordinary JSONL and legacy frozen-window growth paths stay available without that adapter.



In a temporary composition with #1006 `7fbc5368`, preserving current main's strict-resume support, **18 tests passed, two real-loader environment tests skipped, ten subtests passed**. This checks the owner's stand-in adapter/trainer/resume contract, not real shards, GPU execution or a distributed loader. The dependency layer was removed afterward; it is not part of our source commit.



The historical two-setting upcycle LR helper is excluded. The completed six-run expert-growth LR package retains its frozen source identity; audited results are in [RUN3_LR_RESULTS.md](RUN3_LR_RESULTS.md). It does not qualify the later integrated runtime. Code changes do not retroactively requalify frozen runs or waive strict source/runtime identity checks.



Machine-readable pins, results, fixes and limitations: [integration-current-main.json](evidence/integration-current-main.json).



## Historical native integration notes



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



Remaining: promote/test the agreed dependency revisions, freeze real experiment inputs/budgets, add full quality-mode protocol checks and orchestration, coordinate router recovery, and complete target-stage tables from @tanmays369's provisional #906 specifications. B3's 5.8% active ratio remains a documented deviation from the brief's 2–3%; its memory/offload numbers are estimates.


## Dependency reconciliation, 30 November

#906, #1006 and #893 are merged in main. Current integration supersedes earlier pending-dependency notes above; historical experiment pins remain historical. Target calculations now read canonical corrected #906 files. Packed growth preparation consumes #1006 and requires a matching `--leak-check` report. No historical run is retroactively certified. Plans do not state a production model scale. This is a proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets.

## Current-runtime GPU qualification, 1 December

[GPU recovery results](CURRENT_RUNTIME_GPU_RESULTS.md) supersedes earlier pending-GPU notes for the tiny native synthetic fixture only: both seeds pass four stages, with 132 reported checks and eight audited SIGKILL receipts. Sampled zero-utilization intervals are reported with their limits. Real-shard loader/DCP, C/D family-distinct replay, interior-terminal repair quality and production-scale execution remain unvalidated. Earlier trained recovery evidence keeps its original scope.
