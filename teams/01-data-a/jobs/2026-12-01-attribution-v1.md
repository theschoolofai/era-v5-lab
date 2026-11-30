# attribution_v1 on corpus-v1: url, source and licence credit for every written document

```text
Team:            01-data-a
Owner:           kunal2016
Lead approval:   patilvijay23
Question:        Does every document written into corpus-v1's shards join exactly one raw row, so that attribution_v1 credits all 4,062,134 of them (url or "not in source data", source, dataset, licence)?
Script:          teams/01-data-a/pipeline/attribution_v1.py (this PR; sha256 a75c9d09663c8cd3e8ebdabda59ee32e209dd6ccdab4abb5c4b74ba4fb6749a2)
Command:         python -I teams/01-data-a/pipeline/attribution_v1.py --shards out/pipeline/first-training-v1/shards --raw <job_root>/staged_root --reconcile out/pipeline/first-training-v1/reconcile/reconcile_summary.json --approved-inputs teams/01-data-a/jobs/2026-11-19-first-training/approved_inputs.json --out out/attribution_v1/corpus-v1
Config:          none (all inputs are on the command line)
Inputs:          corpus-v1 run first-training-v1 (shards folder with manifests and .docs.parquet, reconcile_summary.json); the staged raw parts it was built from (<job_root>/staged_root, columns doc_id, url, source, pack_id); approved_inputs.json (LF sha256 1e23375b6b84ac84…)
Hardware:        CPU (4 vCPU, 16 GiB RAM)
Max time:        60 minutes
Precision:       not used
Measures:        rows, missing / conflicting / duplicate raw joins, per-pack and per-split counts against reconcile, url "not in source data" and no-source counts per pack, table sha256, run time, peak RAM
Expected result: COMPLETE, exit 0: 4,062,134 rows (train 4,021,176, validation 40,958); missing 0, conflict 0; written = reconcile in_shards for all 33 packs; writer left-outs recorded (empty 16, secret 6,005, special 30); about 1,274,678 rows "not in source data" (the 14 null-url packs, if the full raw matches the sample); no source 0
Outputs:         out/attribution_v1/corpus-v1/attribution_summary.json and the console log, to the results PR (both well under 1 MB); attribution_v1.parquet (about 150–200 MB) through the run's artifact channel, like the shards
Test log:        teams/01-data-a/jobs/logs/2026-11-30-attribution-v1-sample/ (the D3 sample run: COMPLETE, 14,057 rows, 80 s, 441 MB peak; plus a synthetic run at corpus-v1 size)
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

The build exits 1 and the table is NOT COMPLETE if a written document has no raw row, two raw rows disagree, a document
has no source, or the counts differ from `reconcile_summary.json` in total or per pack and split. A written pack missing from
`approved_inputs.json` stops the build.

## Before running

1. **Checkout:** a `main` that contains this PR, or the script at the sha256 above. The run reads nothing else from the
   repository except `approved_inputs.json`.
2. **Paths:** the run folder is `out/pipeline/first-training-v1/` (from `run_production.json`: `out` `out/pipeline`,
   `run_id` `first-training-v1`), and the raw root is `run_production.json`'s `<job_root>/staged_root`. If
   `reconcile_summary.json` is elsewhere in the run folder, use that path.
3. **Raw columns:** the staged parts need `url` and `source` (TSAI confirmed the raw packs keep both). A part without
   them is skipped, and its documents then show up as missing, so the build reports NOT COMPLETE instead of passing.
   If the staged copies were trimmed, point `--raw` at the untrimmed raw parts in the same
   `<train|heldout>/<pack>/part-<number>.parquet` layout.

## Sizing

| Run | Written documents | Raw rows read | Time | Peak RAM |
|---|---|---|---|---|
| D3 sample (Linux, Python 3.10, pyarrow 25) | 14,057 | 1,444,766 | 80 s | 441 MB |
| Synthetic corpus-v1 size (Linux, 2 vCPU, pyarrow 26) | 4,062,102 | 4,208,391 | 26 s | 4.9 GB |

The synthetic run has corpus-v1's document counts but short texts, so reading and hashing the real raw parts will take
longer. The 60-minute limit and 16 GiB allow for that.

## Known open point

`source_revision` is null for all 38 packs in `approved_inputs.json`, so `dataset_revision` is null in every row. The
summary lists those packs (`approved_inputs.dataset_revision_null`). If TSAI wants a revision recorded, it has to come from
the source catalog; the builder does not invent one.
