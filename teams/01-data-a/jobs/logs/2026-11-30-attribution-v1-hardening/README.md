# Attribution v1 hardening validation - refreshed 1 December 2026

Current builder SHA-256: `58e1c6b89bd1e95c0468353ffd90158ecb05fa25ca8cd56b15ed900b940efe14` (also in `builder.sha256`).
This directory contains **local implementation validation only**, with no real corpus text,
URLs or production attribution artifact. Historical D3 sample evidence remains in
[the sample directory](../2026-11-30-attribution-v1-sample/README.md); its builder hash
has not been relabelled as current.

## Implementation

Mandatory reconciliation now checks input hashes for the shard summary, manifests and
maps, all other recorded shard inputs, and run ID when present. The summary hash binds
run identity/settings even with older reconciliation outputs that have no explicit run ID.
The expected run defaults to `first-training-v1` in the CLI and Python API. Missing or
different run IDs fail before raw reads; sample and synthetic runs require an explicit
expected run override. The accepted expected ID is recorded in the summary.
Count checks remain mandatory in total and per pack/split. Raw inputs come from an explicit
frozen manifest; missing columns/files, hash/row/pack mismatches and unsafe/duplicate paths
fail. Unlisted files and inventory entries outside the written pack set are reported.

Exactly one raw row is required, including rejection of identical duplicates. Approved pack
definitions must be unique, with nonblank dataset, licence and licence source. Missing URLs
retain the TSAI placeholder. Per TSAI's 1 December ruling, missing dataset revisions
are written as `not in source data` in every output row; known revisions are preserved.
The summary records the affected packs and placeholder disposition.
Only passing builds publish the final Parquet, via a temporary file and rename; failures
write JSON diagnostics. Output reuse is refused, preventing stale artifacts on retries.

Raw reads use 65,536-row Arrow batches and retain only written matches. Matches are released
as output rows are assembled. Joins remain Python-based.

## Commands and results

Environment: Linux, Python 3.12, PyArrow 23.0.1. Run in an environment with PyArrow and pytest installed.

```bash
python -m pytest teams/01-data-a/pipeline/tests/test_attribution_v1.py -q -rs
python -m pytest teams/01-data-a/pipeline/tests/test_reconcile_shards.py -q -rs
git diff --check
sha256sum teams/01-data-a/pipeline/attribution_v1.py
```

Attribution tests: **56 passed**, including missing/incorrect reconciliation identity,
raw inventory validation, identical duplicate rejection, required licence fields,
output reuse, bounded batch iteration, CLI requirements, simulated write failure and production run checks (including a
self-consistent sample rejected by default, a matching production ID, and explicit sample override).
Revision coverage checks null/blank revisions in output rows, preserves known revisions,
and confirms the disposition for all 38 approved packs.
See `attribution_tests.txt` for attribution results and `regression_tests.txt` for the
completed shard-reconciliation suite (**22 passed**). These are targeted regressions; the broader
pipeline/shard suite was not rerun for this review fix. Warning paths in the saved logs
are normalized to `<python-env>` to remove machine-specific filesystem paths.

## Synthetic fixture scope

`synthetic_scale.py` generates fake metadata using the committed production per-pack/split
counts. It can exercise correctness at that row count; it is not throughput evidence.
Synthetic timing, memory, artifact-size quotations and resource-sizing claims have been
removed, along with the synthetic console and summary snapshots. No synthetic results
are quoted to justify the production resource request. Real-input execution is required
to establish production runtime and memory needs.

## Pending external evidence

- Original D3 shard/raw files are absent from this checkout (`out/pipeline/d3-freeze-proof`
  and `../Cap1-packs/Cap1-packs`). Refresh is explicitly deferred from implementation review.
  Kunal owns the rerun when inputs are available, with `--expected-run-id d3-freeze-proof`,
  a reviewed raw inventory and a new output path. Historical evidence remains historical;
  current regressions support implementation review only.
- TSAI/Kunal must confirm original untrimmed production raw files and inventory, execute
  the [production request](../../2026-12-01-attribution-v1.md), and return summary/log/artifact.
- TSAI resolved the missing revisions on 1 December: all 38 approved input revisions remain
  null in the pinned manifest, and the builder writes `not in source data` per output row.
  No revision lookup or additional disposition is pending for these unavailable values.
- Implementation review may proceed with the D3 refresh explicitly deferred above.
  PR #1047 describes the current builder, validation scope and remaining production acceptance.
- Actual production attribution results and corpus-v2 retention belong in separate PRs.
