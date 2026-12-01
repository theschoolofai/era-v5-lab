# attribution_v1: historical sample evidence (30 Nov – 1 Dec 2026)

**Historical builder only:** the hashes, command and measurements below apply to the
pre-hardening builder `a75c9d09…` at commit `c9f0d281`. The hardened builder requires
`--raw-inventory`, mandatory hash-bound reconciliation, and a new output folder.
The original D3 shard/raw inputs are absent from this checkout, so this evidence has
not been regenerated. Refresh is explicitly deferred from implementation review; Kunal
owns the rerun when original inputs become available. Use `--expected-run-id d3-freeze-proof`,
a reviewed raw inventory and a fresh output path with the current builder. See [fresh hardening validation](../2026-11-30-attribution-v1-hardening/README.md)
for current tests.

Evidence for `pipeline/attribution_v1.py`, the builder for the attribution task in
`pipeline/attribution_v1_task.md`. This is **sample evidence only**: no corpus-v1 table, counts or hashes are
claimed here. The corpus-v1 run is the job request `jobs/2026-12-01-attribution-v1.md`, run by TSAI where corpus-v1 is
staged.

`attribution_summary.json` holds counts, hashes and doc_ids only (no text, no urls). The table itself
(`attribution_v1.parquet`, 14,057 rows, 565,528 bytes) stays out of Git.

```bash
python -I teams/01-data-a/pipeline/attribution_v1.py \
    --shards out/pipeline/d3-freeze-proof/shards \
    --raw ../Cap1-packs/Cap1-packs \
    --reconcile out/pipeline/d3-freeze-proof/reconcile/reconcile_summary.json \
    --approved-inputs teams/01-data-a/jobs/2026-11-19-first-training/approved_inputs.json \
    --out out/attribution_v1/sample
```

## Inputs

| Input | Identity |
|---|---|
| shard folder | the D3 sample proof run (`jobs/logs/2026-11-29-d3-freeze/proof/`): run_id `d3-freeze-proof`, 86 shards, `shards_summary.json` `17a082c9…`, cleaning pipeline `2a4bea1d…` |
| raw packs | sample v0 (38 packs, 86 Parquet files; each file's sha256 and rows are in the summary) |
| reconcile summary | the same run's `reconcile_shards.py` output, `acaf7eea…` (check passed) |
| approved inputs | `jobs/2026-11-19-first-training/approved_inputs.json`, LF sha256 `1e23375b…`, licence table `ecb9a27d` |
| builder | `attribution_v1.py` `a75c9d09…` |

Run on Linux, Python 3.10.12, pyarrow 25.0.1: 80 s, peak 441 MB.

## Result: COMPLETE

| Check | Result |
|---|---|
| written documents (from manifests and document maps; every map's sha256 and doc_count checked) | 14,057: train 13,913, validation 144 |
| rows in the table | 14,057, one per written document |
| missing raw row / conflicting raw rows / identical duplicates | 0 / 0 / 0 |
| documents with no source | 0 |
| reconcile: written = in_shards | 14,057 = 14,057 |
| reconcile: per pack and split | equal for all 38 packs |
| ledger-kept documents left out by the writer | 35 (`left_out:secret`); kept 14,092 = 14,057 + 35 |
| url "not in source data" | 3,266 (the 14 packs below) |
| table sha256 | `ec5ac3bc…` (identical on two runs) |
| summary sha256 | `72806b1d…` |

## Packs with no url: TSAI's ruling (30 Nov)

14 of 38 packs have a null `url` for every document; `source` is present for all. TSAI ruled that `source` is the credit
for these, with the pack's dataset name, version and licence from the licence table, and that url is written as
"not in source data", never built or guessed. The builder does that, and every row carries `dataset`,
`dataset_revision`, `licence` and `licence_source` from `approved_inputs.json`.

| Packs | Documents in the sample |
|---|---|
| `cadj-commits`, `cadj-notebooks`, `cadj-stackexchange` | 753, 157, 416 |
| `ind-hi-indiccorp` | 1,111 |
| the ten Sangraha packs (`ind-*-sangraha-s`, `ind-*-sangraha-v`) | 829 together; per pack in the summary |

StarCoderData's code packs and the web packs have urls for every document. `source_revision` is null for all 38 packs in
`approved_inputs.json`. This historical artifact used null `dataset_revision` values.
TSAI's 1 December ruling supersedes that encoding: the current builder writes
`not in source data` per affected output row. The original sample has not been regenerated.

## Synthetic fixture limitation

The synthetic fixture uses fake metadata and is not throughput evidence. Its timing,
memory and resource-sizing quotations have been removed per TSAI's 1 December review.

## Tests

`pipeline/tests/test_attribution_v1.py`: 13 tests on a made-up run (no real data): a complete build with the credit
columns ("not in source data", a null revision kept null), a written document without a raw row, conflicting and
identical duplicate raw rows, a document with no source, raw packs without a `pack_id` column, three reconcile
disagreements, a written pack missing from the approved inputs, a document map off its manifest, a document written
twice, and `--out` outside `out/`. Dropping the missing-row check or the per-pack check from the builder makes them fail.
