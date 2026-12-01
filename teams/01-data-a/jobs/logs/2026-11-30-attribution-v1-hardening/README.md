# Attribution v1 hardening validation — 30 November 2026

Current builder SHA-256: `38909693c76c19d6c73c4baa76289028fd7ce262f659f52c9886d67cd0a0f7d5` (also in `builder.sha256`).
This directory contains **local implementation validation only**, with no real corpus text,
URLs or production attribution artifact. Historical D3 sample evidence remains in
[the sample directory](../2026-11-30-attribution-v1-sample/README.md); its builder hash
and measurements have not been relabelled as current.

## Implementation

Mandatory reconciliation now checks input hashes for the shard summary, manifests and
maps, all other recorded shard inputs, and run ID when present. The summary hash binds
run identity/settings even with older reconciliation outputs that have no explicit run ID.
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
/home/vijay/envs/llm/bin/python -m pytest teams/01-data-a/pipeline/tests teams/01-data-a/shards/tests -q -rs
git diff --check
sha256sum teams/01-data-a/pipeline/attribution_v1.py
```

Attribution tests: **43 passed**, including missing/incorrect reconciliation identity,
raw inventory validation, identical duplicate rejection, required licence fields,
output reuse, bounded batch iteration, CLI requirements and simulated write failure.
See `attribution_tests.txt` and `regression_tests.txt` for completed test results.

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

| Metric | Fresh synthetic result |
|---|---|
| written documents / output rows | 4,062,134 / 4,062,134 |
| train / validation | 4,021,176 / 40,958 |
| written packs / synthetic shards | 33 / 112 |
| raw files / rows read | 66 / 4,062,200 |
| missing / conflict / identical duplicates | 0 / 0 / 0 |
| per-pack and split reconciliation | PASS (synthetic fixture) |
| elapsed / peak RSS | 40.2 seconds / 3,081.6 MiB |
| table SHA-256 | `f712a5e638756e3c86101a16aee4cb15df5273bdaabbb12e6758d375e8ac1d56` |
| table bytes | 2,787,804 (highly repetitive fake metadata) |

These measurements include raw file reading and hashing but use short repetitive fake
metadata. They do not establish real-corpus throughput or expected artifact size. Peak RSS
is the builder process's Linux high-water mark. This workstation has about 7.6 GiB RAM;
the proposed production request remains 4 vCPU, 16 GiB and 60 minutes.

## Pending external evidence

- Original D3 shard/raw files are absent from this checkout (`out/pipeline/d3-freeze-proof`
  and `../Cap1-packs/Cap1-packs`); rerun the sample with a reviewed raw inventory and a new output.
- TSAI/Kunal must confirm original untrimmed production raw files and inventory, execute
  the [production request](../../2026-12-01-attribution-v1.md), and return summary/log/artifact.
- G10/source-catalog owner must supply fetch revisions or TSAI must accept null revisions
  explicitly before final attribution handoff. All 38 approved pack revisions remain null.
- Submit implementation for review once D3 evidence is refreshed. PR description draft is
  in `out/PR1047_DESCRIPTION.md`; no remote PR metadata or review state was changed locally.
- Actual production attribution results and corpus-v2 retention belong in separate PRs.
