# attribution_v1: sample evidence (30 Nov 2026)

Evidence for `pipeline/attribution_v1.py`, the builder for the attribution task in
`pipeline/attribution_v1_task.md`. This is **sample evidence only**: no corpus-v1 table, counts or hashes are
claimed here. The production run needs corpus-v1's raw packs and its full run folder (shards, document maps,
reconcile summary), which are not in the files returned so far.

`attribution_summary.json` holds counts, hashes and doc_ids only (no text, no urls). The table itself
(`attribution_v1.parquet`, 14,057 rows, 561,524 bytes) stays out of Git.

```bash
python -I teams/01-data-a/pipeline/attribution_v1.py \
    --shards out/pipeline/d3-freeze-proof/shards \
    --raw ../Cap1-packs/Cap1-packs \
    --reconcile out/pipeline/d3-freeze-proof/reconcile/reconcile_summary.json \
    --out out/attribution_v1/sample
```

## Inputs

| Input | Identity |
|---|---|
| shard folder | the D3 sample proof run (`jobs/logs/2026-11-29-d3-freeze/proof/`): run_id `d3-freeze-proof`, 86 shards, `shards_summary.json` `17a082c9…`, cleaning pipeline `2a4bea1d…` |
| raw packs | sample v0 (38 packs, 86 Parquet files; each file's sha256 and rows are in the summary) |
| reconcile summary | the same run's `reconcile_shards.py` output, `acaf7eea…` (check passed) |
| builder | `attribution_v1.py` `83554d4b…` |

Run on Linux, Python 3.10.12, pyarrow 25.0.1, 82 s.

## Result: COMPLETE

| Check | Result |
|---|---|
| written documents (from manifests and document maps; every map's sha256 and doc_count checked) | 14,057: train 13,913, validation 144 |
| rows in the table | 14,057, one per written document |
| missing raw row / conflicting raw rows / identical duplicates | 0 / 0 / 0 |
| reconcile: written = in_shards | 14,057 = 14,057 |
| reconcile: per pack and split | equal for all 38 packs |
| ledger-kept documents left out by the writer | 35 (`left_out:secret`); kept 14,092 = 14,057 + 35 |
| table sha256 | `edfa94d9…` (identical on two runs) |
| summary sha256 | `56fa8b54…` |

## Finding for TSAI's disposition: packs with no url

14 of 38 packs have a null `url` for every document; `source` is present for all. The raw packs carry no url for
these sources, so the builder reports the null and does not invent one.

| Packs | Documents in the sample |
|---|---|
| `cadj-commits`, `cadj-notebooks`, `cadj-stackexchange` | 753, 157, 416 |
| `ind-hi-indiccorp` | 1,111 |
| the ten Sangraha packs (`ind-*-sangraha-s`, `ind-*-sangraha-v`) | 829 together; per pack in the summary |

StarCoderData's code packs and the web packs (FineWeb-2, HPLT, DCLM, Nemotron-CC, FineWeb-Edu) have urls for every
document. Open question: is `source` alone accepted as the credit for these 14 packs, or is another raw field
needed? The acceptance checklist needs this resolved before the production table is declared complete.

## Tests

`pipeline/tests/test_attribution_v1.py`: 11 tests on a made-up run (no real data): a complete build, a written
document without a raw row, conflicting and identical duplicate raw rows, raw packs without a `pack_id` column,
three reconcile disagreements, a document map off its manifest, a document written twice, and `--out` outside
`out/`. Dropping the missing-row check or the per-pack check from the builder makes them fail.
