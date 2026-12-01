# Implementation integration and evidence scope

1 December 2026. This evidence PR does not modify the shared trainer. The implementation is [#1137](https://github.com/theschoolofai/era-v5-lab/pull/1137), now ready for review; it is not approved or merged by this statement.

## Current integration

Commit `3fc18adf` incorporates main `71604c484921255b1083014e9e2ecb6cfd0563c3` with normal merges, retaining the original command/import layout. It includes all five follow-ups:

| Follow-up | Preserved behavior |
|---|---|
| #1114 | Attention-score tracking is screen-only and off by default |
| #1116 | Leak checks cover the actual scored held-out file; preparation passes its hash |
| #1117 | Shared dropout mask across chunks, BF16 support and budget-based automatic head sizing |
| #1118 | Reports generate gate records; next-stage request checker reruns gates and refuses missing/stale/edited/FAIL/PENDING records, subject to the explicit lead/TSAI override contract |
| #1119 | Upstream rank-stream interface; native trainer and preparation retain their single-process limits |

The upstream report/gate/loader implementations are consumed rather than duplicated. Shared MoE.forward stays unchanged from main; growth-specific behavior is opt-in. Shape-based Muon/AdamW policy remains.

## Final CPU checks

- Complete G5 suite: **640 passed, 16 skipped, 125 passing subtests**.
- G10 route replay: **41 passed**.
- Commands and interpretation are recorded in #1137's `harness/GROWTH_IMPLEMENTATION.md`.

These validate the integrated CPU paths. They do not upgrade old GPU or scientific results to this revision, certify every optional hardware path, or constitute TSAI approval.

## Recorded runtime evidence

[Trained recovery](TRAINED_RECOVERY_RESULTS.md) and [tiny synthetic GPU recovery](CURRENT_RUNTIME_GPU_RESULTS.md) retain their original runtime/source scope. They are distinct from the final main-integration checks above. Native serialization and the G7 DCP/distributed path are not interchangeable claims.

The pre-split tree and every run's finer source/package pins are described in [REPRODUCTION_SCOPE.md](REPRODUCTION_SCOPE.md). Exact older integration notes and dependency failures remain at [the immutable pre-cleanup snapshot](https://github.com/udisinghania/era-v5-lab/blob/c8b210715620fc143a6cd83f4ad6354bc991788d/teams/05-architecture/lab5/growth/NATIVE_INTEGRATION.md). Do not replay old bundles on arbitrary current source or treat their failed/passing tests as current statuses.

## Remaining boundaries

Protocol-length quality, routing health, interior-terminal repair quality and actual target execution remain unvalidated. The original source/role/load requirements remain part of the recipe. Plans do not state a production model scale; recommendations are a proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets.
