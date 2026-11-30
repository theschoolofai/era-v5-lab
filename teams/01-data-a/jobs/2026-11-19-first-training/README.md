# First-training input preparation

## Completed corpus-v1 run and future jobs

TSAI has confirmed in G1 chat that corpus-v1 execution is complete. The original
[job request](../2026-11-19-first-training.md) remains the historical request;
this follow-up does not amend that completed run or require it to restart.
The preparation commands and generated settings below apply to future runs.
For the completed run, use its actual immutable artifacts and the separate
[post-run leakage verification procedure](leak_check_handoff.md), after TSAI
confirms the artifact paths, checked revision and resource allocation.
Execution completion alone does not establish that this independent B4 check passed.

`approved_inputs.json` allows the 38 unique sample-v0 pack IDs, with their pinned
dedup policy, source restrictions and licence provenance. Scope confirmed by TSAI on 22 Nov 2026 (corpus-v1): additional production Parquets use these same sources and
`<raw>/<train|heldout>/<pack_id>/part-<number>.parquet` layout. Sample-v0's 86 parts
are a reference, not the production part count.

TSAI's 28 Nov ruling on #952 requires **train and validation shards in the same
job**, from the same final data state: `stages.shards.split: all` and
`validation_fraction: 1.0`. Raw `heldout/` parts become `validation` shards;
G9 chooses its evaluation slice later. The validation sharder (#952), production
split/inventory policy (#973), independent leakage checker (#994) and dedup fix
(#1005) are merged into main. This job-owner follow-up (#1019) adds the leakage
stage to newly generated full and production configs. Revalidate the combined
revision before executing a future run or standalone check. The current scope
hash includes the approved split policy.

Use the recorded subsets: MegaMath is `megamath-web`; code retains per-file
licensing and attribution; notebook, Stack Exchange and Nemotron configs must
match `subset_requirements`. Other pack IDs are rejected.

## Prepare the manifest and inventory

Stage the complete selected raw-file set, with at least one train and one heldout
part per selected pack. By default all 38 approved packs are required. Numeric part indices must be unique within a pack/split.
Record upstream revisions/configs and verify the fetch against its source catalog.
With PyArrow installed, run from the repository root:

```bash
python -I teams/01-data-a/jobs/2026-11-19-first-training/build_inventory.py --input-root /path/to/raw --out out/first-training-inputs --packs-file teams/01-data-a/jobs/2026-11-19-first-training/staged_packs_33.json
```

TSAI confirmed the exact selection in G1 at **24 Nov 2026, 08:23:26 IST**.
The committed [`staged_packs_33.json`](staged_packs_33.json) contains that list.
The five blocked packs are **en-dclm, en-nemotroncc, en-nemotroncc-synth,
math-finemath and ind-hi-hplt**; exclude their files from this run's raw root.
This selects a subset of the approved 38-source universe, without changing
`approved_inputs.json` or its policy hash. Local audit-pack availability does
not change the confirmed production selection. To prepare all 38 for a separate
rehearsal, omit `--packs-file`.

For a partial run, supply `--packs-file staged_packs_33.json` to
`build_inventory.py`. That file must be a JSON array naming exactly 33 distinct
IDs from `approved_inputs.json`, confirmed against TSAI's staged source catalog.
Do not infer the list from an incomplete download. Stage only those selected
packs under the supplied raw root; files from deferred packs are rejected.
The manifest records the selected 33 and deferred five in `pack_selection`,
while retaining the hash and licence provenance of the full approved scope.
Every selected pack still requires both splits. Omitting a selected pack or
split fails; the builder never silently shrinks the inventory.

`prepare_run.py` consumes this frozen selection without another selection flag.
It writes metadata for exactly the selected packs and selects
`minhash_overlap.py` with `minhash_overlap_partial.json`. Full-scope preparation
also selects MinHash, with `minhash_overlap.json`. The existing inventory gates
continue to require exactly the selected parts through ledger and sharding.
H3 keeps its existing measurement scope; it removes only hi–en matches (below).

The output folder must be new. The builder reads all staged Parquets, checks the
allowlist, schema columns and file identities, and publishes:

- `input_manifest.json`: actual paths, raw rows/bytes/SHA256, source metadata and
  the approved-scope hash and split policy.
- `expected_inventory.json`: all parts with raw SHA256/rows and expected status,
  bound to the exact input manifest's SHA256.

These files are generated before cleaning. The builder cannot verify upstream
subset identity or discover files omitted from the fetch; check those against the
source catalog. The clean preflight validates row values and per-part doc_id
uniqueness.

**Regenerate old bundles for new runs.** The updated scope invalidates manifests generated
under the previous train-only shard policy. Use a new bundle folder, rerun
`build_inventory.py` and `prepare_run.py` (with a new `--run-id` if the example's
output folders already exist), and use the newly generated manifest,
inventory and all three run configs together. Preparation rejects a mismatched
scope/split policy or inventory expecting heldout `not_sharded`. Keep old logs
and manifests as historical evidence; do not edit their hashes or provenance.
Regenerate clean outputs and sizing under the current manifest and cleaner pin
before adoption, as specified in the job request. Do not restart the completed
corpus-v1 run solely to acquire the new leakage setting; use the separately
confirmed procedure below instead.

After TSAI stages the pinned offline LaBSE model, use the shard metadata in `approved_inputs.json` (accepted lanes plus licence
provenance) to generate the pinned run config without hand-copying hashes or part counts:

```bash
python -I teams/01-data-a/jobs/2026-11-19-first-training/prepare_run.py --bundle out/first-training-inputs --input-root /path/to/raw --tokenizer /path/to/p1536/tokenizer.json --f2-workers 30 --run-id first-training-v1
```

The generator materializes `out/first-training-inputs/pack_metadata.json` from
`approved_inputs.json`; there is no second committed table. `--pack-table` can
optionally select an explicit table, whose licences are checked against the scope. `--f2-workers` defaults
to 1; choose 30 only on a host with enough CPU and RAM (the rehearsal used 32 vCPU).
The generator checks the published LaBSE weight/config sizes and SHA256 before
writing `run.json`; model revision and staging commands are in the job request.

Use one Python 3.12 environment with `requirements_pipeline.txt`; the overlap
and H3 requirements agree on NumPy 2.4.3 and PyArrow 23.0.1.

## Pipeline settings

| Setting | Value |
|---|---|
| `inventory` | Generated `expected_inventory.json` |
| `stages.clean.manifest` | Generated `input_manifest.json` |
| `stages.clean.manifest_sha256` | Inventory's `input_manifest_sha256` |
| `stages.clean.input` / `stages.ledger.raw` | Same staged raw root |
| `stages.clean.expected_parts` | Actual generated train/heldout counts |
| `stages.shards.packs` | All allowed IDs, or omit to select all |
| `stages.shards.dataset_version` | `corpus-v1` (fixed by `prepare_run.py`; independent of `--run-id`) |
| `stages.shards.split` | `all`: train and validation in one job |
| `stages.shards.validation_fraction` | `1.0`: every eligible held-out document |
| `stages.shards.validation_seed` | `20261101` (recorded; fraction 1.0 does not sample) |
| `stages.reconcile` | Enabled |
| `stages.leak` | `{"workers": 16}`; uses merged #994, runs after reconciliation in full/production configs |
| `stages.f2.workers` | Selected with `--f2-workers` |
| `stages.shards.pack_table` | Generated `out/first-training-inputs/pack_metadata.json` |

Process both splits through clean, overlap, dedup/apply, F2 and the raw ledger.
For H3, add `"h3": {"mode": "run", "settings":
"teams/01-data-a/jobs/2026-11-19-first-training/h3.json", "remove": {"hi-en": true}}`
to `stages`, as `prepare_run.py` writes it.
The runner runs H3 after overlap on the same cleaned parts, verifies its completed
summary and match-file hash, then supplies that match file to dedup with
`stages.h3.remove`. `prepare_run.py` sets it to `{"hi-en": true}` (TSAI, 27 Nov):
a hi–en train document matched directly to a held-out document is removed (rule
H3, priority rule 0); sa–en and sa–hi stay report-only until E5d sets the
Sanskrit thresholds, and Odia stays report-only. The runner fails the run if
dedup recorded another setting.
The job requests a CUDA host; H3 retains the rehearsed `device: auto`, fp16 on
CUDA, and default sentence threshold 0.7 for every pair. E5c's provisional
Sanskrit 0.55 threshold is deferred to a separate measurement.
Stage the offline LaBSE model at the `model_path` in `h3.json` and install
`dedup/requirements_h3.txt` in the job environment. This setting currently
measures the Sanskrit, Hindi and English packs named in `h3.json`; expand the
pack/language-pair scope only after reviewing thresholds and compute cost.
Dedup protects heldout rows; F2 may remove fingerprint matches from either split.
The shard runner receives the complete `final/` root and writes train and
validation shards together. Inventory part names retain `train/` or `heldout/`;
heldout shard IDs/manifests use `validation`. Both input splits must end as
`written`, `empty` (no final rows) or `all_left_out` (all final rows excluded for
recorded writer reasons). Reconciliation must account for each final document;
`not_sharded`, failed or skipped parts are not accepted. Fraction 1.0 permits
no `not_in_slice` exclusions. Use a pack table with lane and licence metadata
for all selected packs. G9's bits-per-byte denominator is `n_raw_bytes` in
`docs.parquet` (stored, cleaned text before tokenizer normalization); `n_bytes`
counts normalized text.

## Independent B4 leakage check

### Future runs

Newly generated full (`run.json`) and production (`run_production.json`) configs
end with the independent B4 leakage check from merged #994, after reconciliation.
The clean-only config still stops at clean. The checker compares document IDs,
exact token sequences and decoded-text H1 keys between train and validation.
It refuses inconsistent shard artifacts and the pipeline verifies coverage of
all written shards. Near-duplicate H2/H3 filtering remains with dedup.

### Completed corpus-v1 run

The completed corpus-v1 run is not retroactively amended by this generator change.
After successful shard verification, inventory accounting and reconciliation,
use the proposed standalone read-only procedure in [the leak handoff](leak_check_handoff.md),
subject to TSAI confirmation of the actual run artifacts, revision, tokenizer,
output path and resource allocation. Compare the standalone result with the
written-shard inventory, including payload hashes, splits and document/token
counts. Require `passed: true`, zero leaking pairs and complete coverage; retain
`leak_summary.json`, `leaks.csv`, shard-list hashes and the execution log.
Do not rewrite the completed run's pipeline manifest to imply it executed the stage.

Reserve runtime for both splits using the handoff's conservative estimate with
16 workers; measure actual elapsed time and aggregate peak memory. Neither the
sample benchmark nor the synthetic regression tests establish a production B4 pass.
D3 freeze-gate integration (#1029), D4 mixing and mix-level cross-run checks remain
separate. Evidence-tracker changes are handled in the dedicated tracker PR (#1018).

The clean settings retain Parquets and enable five audit samples per pack/rule.
`clean/rule_examples.csv` contains IDs, actions and character counts; per-part
sidecars live in `clean/audit/`. See the job request for the return contract.

## Tests

From the repository root, record the tested revision and run the regression suite:

```bash
git rev-parse HEAD
python -m pytest -q -ra \
  teams/01-data-a/jobs/2026-11-19-first-training/tests \
  teams/01-data-a/pipeline/tests \
  teams/01-data-a/shards/tests \
  teams/01-data-a/dedup/tests
```

For focused job and leakage-stage checks:

```bash
python -m pytest -q -ra teams/01-data-a/jobs/2026-11-19-first-training/tests teams/01-data-a/shards/tests/test_leak_check.py
python -m pytest -q -ra teams/01-data-a/pipeline/tests/test_run_pipeline.py -k leak
```

The synthetic train/validation integration test uses merged #952 and #994.
It uses adopted synthetic upstream stages, the existing fake F2, and the real raw
ledger, shard writer/verifier, reconciliation and leak checker with the generated
job settings. It verifies a clean pass and a planted cross-split token/H1 leak
that stops the run after reconciliation. Record the regression results for the
actual final revision before execution; synthetic evidence is not a production
B4 result.
