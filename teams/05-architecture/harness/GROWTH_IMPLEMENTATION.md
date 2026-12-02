# G5 opt-in growth implementation

Implementation separated from #897's study and evidence. It supplies inherited dense/shared MoE upcycling, explicit depth/expert growth, strict role/key transfers, optimizer-state migration and native checkpoint recovery. Original command/import paths are retained. Frozen notebooks/results are not rewritten by this PR.

## Final integrated baseline

Main `71604c484921255b1083014e9e2ecb6cfd0563c3` includes all five follow-ups: #1114, #1116, #1117, #1118 and #1119. It was incorporated with a normal merge at the user's request; no force-push/history rewrite was used.

- Screen-only attention-score tracking remains off by default.
- Leak reports must cover the actual scored held-out file. Growth preparation supplies its hash to the upstream checker.
- Head chunking retains one shared dropout mask, BF16 support and automatic budget-based sizing.
- Rank-stream integration retains the native trainer's single-process restriction; growth preparation refuses unsupported multi-process use.
- Every run report generates gate records by default. Next-stage job requests use the upstream checker, which reruns the gates and refuses missing, stale, edited, FAIL or PENDING records. A requested override must name both lead and TSAI. This PR does not copy or replace that gate implementation.

## File map

| Location | Responsibility |
|---|---|
| harness/train_week2.py | Explicit growth entry points and state/lineage validation |
| harness/week2/growth_*.py | Distinct transfer, optimizer/checkpoint, runtime and study operators |
| harness/prepare_*.py and launch_growth_study.py | Frozen preparation and execution commands |
| harness/check_*.py and qualification drivers | Scoped engineering checks |
| tests/*growth* and recovery fixtures | Operator, state, default-equivalence and preparation tests |

All PR changes are confined to Team 5 harness/tests. The complete pre-split source is preserved at `1bf32c34456c6a5c7a9256f8c42026a579d31e16`; individual experiment/package pins take precedence for exact historical replay.

## Final integration validation

CPU Torch 2.14.1, OMP_NUM_THREADS=1, harness on PYTHONPATH:

- Complete G5 suite: **640 passed, 16 skipped, 125 passing subtests**. `python -m pytest teams/05-architecture -q -p no:cacheprovider --tb=short`
- G10 route replay: **41 passed**. `python -m pytest teams/10-post-training/rl-loop/test_team5_route_replay.py -q`

The G5 suite includes gate automation and report checks, default-trainer equivalence, held-out/chunking/loader contracts and growth tests. No new GPU qualification or quality result is inferred from this main merge. Prior recovery and scientific evidence retains its original scope.

## Boundaries

Growth is opt-in; shape-based Muon/AdamW grouping and upstream defaults remain. No router-on-AdamW ablation or production LR default is proposed. Eight-GPU placement remains a proposal, not demonstrated execution. Protocol exposure is unmet in recorded screens. Earlier approach comments are not implementation approval.

Plans do not state a production model scale. Recommendations remain a proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets.
