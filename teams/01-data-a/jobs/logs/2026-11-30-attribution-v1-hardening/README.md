# Attribution v1 hardening validation — refreshed 1 December 2026

Current builder SHA-256: `9e840873fa91f0674d81ce2c200b9bf172ee1bb7b1a55bad78a798ed2e4151de` (also in `builder.sha256`).
This directory contains **local implementation validation only**, with no real corpus text,
URLs or production attribution artifact. Historical D3 sample evidence remains in
[the sample directory](../2026-11-30-attribution-v1-sample/README.md); its builder hash
and measurements have not been relabelled as current.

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
retain the TSAI placeholder. Dataset revisions remain an explicit external disposition.
Only passing builds publish the final Parquet, via a temporary file and rename; failures
write JSON diagnostics. Output reuse is refused, preventing stale artifacts on retries.

Raw reads use 65,536-row Arrow batches and retain only written matches. Matches are released
as output rows are assembled. Joins remain Python-based; the full-size measurement below
supports the proposed resource budget without introducing a new join implementation.

## Commands and results

Environment: Linux, Python 3.12, PyArrow 23.0.1, using `/home/vijay/envs/llm/bin/python`.
Use an equivalent environment when reproducing; the system `python3` lacks PyArrow.

```bash
/home/vijay/envs/llm/bin/python -m pytest teams/01-data-a/pipeline/tests/test_attribution_v1.py -q -rs
/home/vijay/envs/llm/bin/python -m pytest teams/01-data-a/pipeline/tests/test_reconcile_shards.py -q -rs
git diff --check
sha256sum teams/01-data-a/pipeline/attribution_v1.py
```

Attribution tests: **52 passed**, including missing/incorrect reconciliation identity,
raw inventory validation, identical duplicate rejection, required licence fields,
output reuse, bounded batch iteration, CLI requirements, simulated write failure and production run checks (including a
self-consistent sample rejected by default, a matching production ID, and explicit sample override).
See `attribution_tests.txt` for attribution results and `regression_tests.txt` for the
completed shard-reconciliation suite (**22 passed**). These are targeted regressions; the earlier broader
pipeline/shard run was interrupted, and no full-suite pass is claimed.

Reproduce the synthetic scale run from the repository root with a fresh directory:

```bash
/home/vijay/envs/llm/bin/python teams/01-data-a/jobs/logs/2026-11-30-attribution-v1-hardening/synthetic_scale.py --out out/attribution-scale-<new-name>
# Run the builder command printed by the generator in a separate process.
```

The generator uses only the committed production reconciliation's per-pack/split counts.
It makes fake shard maps/manifests, raw metadata and a synthetic passing reconciliation
fixture; it does not perform or validate real ledger reconciliation. Each raw pack/split
contains one extra unwritten row. Input hashes and output metrics are in
`synthetic_summary.json`; the command's output is in `synthetic_console.txt`.
The 1 December refresh reused the generated synthetic inputs and ran:

```bash
/home/vijay/envs/llm/bin/python -I teams/01-data-a/pipeline/attribution_v1.py --expected-run-id synthetic-attribution-scale --shards out/attribution-scale-hardening/shards --raw out/attribution-scale-hardening/raw --raw-inventory out/attribution-scale-hardening/raw_inventory.json --reconcile out/attribution-scale-hardening/reconcile_summary.json --out out/attribution-scale-hardening/result-run-guard
```

Use a new output path for another attempt.

| Metric | Fresh synthetic result |
|---|---|
| written documents / output rows | 4,062,134 / 4,062,134 |
| train / validation | 4,021,176 / 40,958 |
| written packs / synthetic shards | 33 / 112 |
| raw files / rows read | 66 / 4,062,200 |
| missing / conflict / identical duplicates | 0 / 0 / 0 |
| per-pack and split reconciliation | PASS (synthetic fixture) |
| elapsed / peak RSS | 29.2 seconds / 3,094.8 MiB |
| table SHA-256 | `f712a5e638756e3c86101a16aee4cb15df5273bdaabbb12e6758d375e8ac1d56` |
| table bytes | 2,787,804 (highly repetitive fake metadata) |

These measurements include raw file reading and hashing but use short repetitive fake
metadata. They do not establish real-corpus throughput or expected artifact size. Peak RSS
is the builder process's Linux high-water mark. This workstation has about 7.6 GiB RAM;
the proposed production request remains 4 vCPU, 16 GiB and 60 minutes.

## Pending external evidence

- Original D3 shard/raw files are absent from this checkout (`out/pipeline/d3-freeze-proof`
  and `../Cap1-packs/Cap1-packs`). Refresh is explicitly deferred from implementation review.
  Kunal owns the rerun when inputs are available, with `--expected-run-id d3-freeze-proof`,
  a reviewed raw inventory and a new output path. Historical evidence remains historical;
  synthetic scale and current regressions support implementation review only.
- TSAI/Kunal must confirm original untrimmed production raw files and inventory, execute
  the [production request](../../2026-12-01-attribution-v1.md), and return summary/log/artifact.
- G10/source-catalog owner must supply fetch revisions or TSAI must accept null revisions
  explicitly before final attribution handoff. All 38 approved pack revisions remain null.
- Implementation review may proceed with the D3 refresh explicitly deferred above.
  PR #1047 describes the current builder, validation scope and remaining production acceptance.
- Actual production attribution results and corpus-v2 retention belong in separate PRs.
