# attribution_v1 on corpus-v1: url, source and licence credit for every written document

```text
Team:            01-data-a
Owner:           kunal2016
Lead approval:   patilvijay23
Question:        Does every document written into corpus-v1's shards join exactly one raw row, so that attribution_v1 credits all 4,062,134 of them (url or "not in source data", source, dataset, licence)?
Script:          teams/01-data-a/pipeline/attribution_v1.py (this PR; sha256 9e840873fa91f0674d81ce2c200b9bf172ee1bb7b1a55bad78a798ed2e4151de)
Command:         python -I teams/01-data-a/pipeline/attribution_v1.py --expected-run-id first-training-v1 --shards out/pipeline/first-training-v1/shards --raw <original_untrimmed_raw_root> --raw-inventory <frozen_raw_input_manifest.json> --reconcile out/pipeline/first-training-v1/reconcile/reconcile_summary.json --approved-inputs teams/01-data-a/jobs/2026-11-19-first-training/approved_inputs.json --out out/attribution_v1/corpus-v1
Config:          none (all inputs are on the command line)
Inputs:          corpus-v1 run first-training-v1 (shards folder with manifests and .docs.parquet, reconcile_summary.json); original untrimmed raw packs (columns doc_id, url, source; pack_id checked if present), frozen raw inventory with path/pack_id/rows/sha256; approved_inputs.json (LF sha256 1e23375b6b84ac84…)
Hardware:        CPU (4 vCPU, 16 GiB RAM)
Max time:        60 minutes
Precision:       not used
Measures:        rows, missing / conflicting / duplicate raw joins, per-pack and per-split counts against reconcile, url "not in source data" and no-source counts per pack, table sha256, run time, peak RAM
Expected result: COMPLETE, exit 0: 4,062,134 rows (train 4,021,176, validation 40,958); missing 0, conflict 0, identical duplicates 0; written = reconcile in_shards for all 33 packs; writer left-outs recorded (empty 16, secret 6,005, special 30); about 1,274,678 rows "not in source data" (the 14 null-url packs, if the full raw matches the sample); no source 0
Outputs:         out/attribution_v1/corpus-v1/attribution_summary.json and the console log, to the results PR (both well under 1 MB); attribution_v1.parquet (about 150–200 MB) through the run's artifact channel, like the shards
Test log:        teams/01-data-a/jobs/logs/2026-11-30-attribution-v1-hardening/ (current tests and synthetic scale); 2026-11-30-attribution-v1-sample/ is historical pre-hardening D3 evidence, refresh explicitly deferred to Kunal when original inputs are available; not a prerequisite for implementation review
```

## What it does

`attribution_v1.py` takes the written set from the shard folder: every shard that `shards_summary.json` lists as written,
its manifest and its `.docs.parquet` (each map's sha256 and `doc_count` are checked). It joins each written document to its
raw row by (`pack_id`, `doc_id`) and reads only `doc_id`, `url`, `source` and `pack_id` from the raw parts, never text.
It writes one row per written document:

| Column | From |
|---|---|
| `doc_id`, `pack_id` | the shard's document map |
| `url` | the raw row; **"not in source data"** where the raw url is null or empty (TSAI, 30 Nov: never built or guessed) |
| `source` | the raw row |
| `dataset`, `dataset_revision`, `licence`, `licence_source` | the pack's entry in `approved_inputs.json` (`source`, `source_revision`, `license`, `license_source`; licence table `ecb9a27d`) |

The build exits 1 and the table is NOT COMPLETE if a written document has no raw row, two raw rows match (including identical duplicates), a document
has no source, or the counts differ from `reconcile_summary.json` in total or per pack and split. A written pack missing from
`approved_inputs.json`, duplicate pack definitions, blank dataset/licence/licence-source fields, missing raw metadata columns, or an inventory hash/row/pack mismatch stop the build.
Reconciliation is mandatory and its input hashes must match the current shard summary, manifests and document maps.
The expected run defaults to `first-training-v1` and is explicit in the production command;
missing or different run IDs fail before raw reads. Sample runs require `--expected-run-id <sample-run-id>`.
A new output directory is required. Failed builds retain JSON diagnostics and publish no attribution Parquet.

## Before running

1. **Checkout:** a `main` that contains this PR, or the script at the sha256 above. The run reads nothing else from the
   repository except `approved_inputs.json`.
2. **Run paths:** the run folder is `out/pipeline/first-training-v1/` (from `run_production.json`:
   `out` `out/pipeline`, `run_id` `first-training-v1`). Supply that run's reconciliation summary,
   including `inputs.shard_files` hashes. If the summary lacks them, rerun reconciliation against
   the existing ledger and shards; no cleaning, deduplication, tokenization or shard generation is needed.
3. **Original raw inputs:** use the original untrimmed raw root containing `url` and `source`.
   Corpus-v1 staging retained only four columns, so the trimmed `<job_root>/staged_root` is unsuitable.
   TSAI must confirm the original raw packs and map them to this run before execution.
4. **Frozen raw inventory:** supply a reviewed `input_manifest.json` describing those original files,
   using the `build_inventory.py` manifest shape: `{"shards": [{"path": "train/<pack>/part-00000.parquet",
   "pack_id": "<pack>", "rows": 123, "sha256": "<64 hex digits>"}]}`.
   Paths are relative to `--raw`. Every file needed for a written pack must be listed and hashed;
   missing columns are fatal. Files outside this inventory are reported as unlisted and never read;
   inventory packs outside the written set are explicitly recorded as `not_written_pack`.
   Do not reuse the trimmed staging inventory with the original raw root: hashes and row counts
   must identify the untrimmed files. Archive this reviewed inventory with the results.
5. **Fresh output:** choose an unused `--out` path for each attempt. Deliver the Parquet only when
   exit code is 0 and the matching summary says `complete: true` with an artifact hash.

## Historical sizing (pre-hardening builder)

| Run | Written documents | Raw rows read | Time | Peak RAM |
|---|---|---|---|---|
| D3 sample (Linux, Python 3.10, pyarrow 25) | 14,057 | 1,444,766 | 80 s | 441 MB |
| Synthetic corpus-v1 size (Linux, 2 vCPU, pyarrow 26) | 4,062,102 | 4,208,391 | 26 s | 4.9 GB |

These historical measurements are retained for context; current scale evidence is in
[hardening validation](logs/2026-11-30-attribution-v1-hardening/README.md).
The historical synthetic run has near-corpus-v1 document counts but short texts, so reading and hashing the real raw parts will take
longer. The 60-minute limit and 16 GiB allow for that.

## Known open point

`source_revision` is null for all 38 packs in `approved_inputs.json`, so `dataset_revision` is null in every row. The
summary lists those packs (`approved_inputs.dataset_revision_null`). G10/source-catalog owner must provide revisions tied to the actual fetched files, or TSAI must
explicitly accept null revisions before final licence/release handoff. Current successful builder validation
does not imply this external acceptance; do not infer fetch revisions from current upstream defaults.
