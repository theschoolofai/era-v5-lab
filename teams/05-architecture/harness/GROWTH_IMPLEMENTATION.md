# G5 growth implementation: separate from study evidence

This branch contains the shared trainer/model/config/data edits, explicit growth operators, native state/optimizer migration and corresponding tests separated from #897 at TSAI's request. The evidence PR supplies the scientific reports and recorded outcomes; this branch is not production approval.

Complete pre-split source: `1bf32c34456c6a5c7a9256f8c42026a579d31e16` ([snapshot](https://github.com/udisinghania/era-v5-lab/tree/1bf32c34456c6a5c7a9256f8c42026a579d31e16)). Frozen experiment/package pins remain authoritative for replay. This implementation branch does not duplicate the study's evidence/figure tree.

## Rebase gate

Wait for #1118 before rebasing onto updated main. #1114, #1116, #1117 and #1119 are already merged. Reconcile their held-out guard, chunking/dropout/BF16, gate and distributed-loader changes rather than overwrite them. Preserve default training behavior and repeat the main-equivalence, loader/checkpoint and growth tests after that rebase. No current-main compatibility claim is made by the split itself.

## Boundaries

Growth is explicit/opt-in. Do not change the shape-based Muon/AdamW policy or silently enable router-on-AdamW ablations. Reuse upstream loader/checkpoint interfaces. Native synthetic recovery is distinct from real-shard DCP/distributed recovery. Plans do not state a production model scale. Recommendations remain a proposed solution, to be tested to TSAI's protocol at the production scale TSAI sets.

## Pre-rebase regression check

The separated original-baseline implementation passes 73 focused growth reference/sparse/depth/expert/native/state/puzzle tests with 37 subtests. This confirms preservation during the split; main-equivalence and distributed/loader integration must be retested after the requested rebase.

## Current-main merge, 1 December

Merged main at `e5f2997b9bd2a4a791569ff7982d28f092af860b` at the user's request. The trainer resolution preserves #1114's screen-only tracking, #1116's guard for the actual scored held-out file, #1117's shared dropout mask and automatic head-chunk sizing, and #1119's rank-aware loader plus the native trainer's single-process restriction.

Growth preparation now binds leak reports to the actual held-out file and uses the upstream rank-stream factory. It refuses multi-process preparation rather than imply a distributed gradient/checkpoint path. Earlier frozen packages/results are unchanged.

#1118 remains open. It changes run_report.py and adds gate record/request checks; those unmerged changes are not copied here. The requested final rebase/reconciliation after all five dependencies land remains pending. This intermediate merge does not claim TSAI acceptance or new GPU qualification.

## Validation of the current-main merge

On CPU Torch 2.14.1, the complete G5 suite passes: **631 passed, 16 skipped, 125 passing subtests**. Command: `python -m pytest teams/05-architecture -q -p no:cacheprovider --tb=short` with OMP_NUM_THREADS=1 and the harness on PYTHONPATH.

The conflict-focused growth/held-out/head-chunk/default-equivalence selection passes **21 tests, 2 skipped**. G10 route replay passes **41 tests** (`python -m pytest teams/10-post-training/rl-loop/test_team5_route_replay.py -q`). Shared MoE.forward remains identical to main. The two added growth-preparation tests cover binding the guard to the scored held-out bytes and refusing a distributed preparation environment. These are CPU compatibility checks, not a new GPU/quality qualification.

## Consolidated command and operator layout

Related one-off commands are grouped in `growth_tools.py`:

| Previous script | Current command |
|---|---|
| check_growth_artifacts.py | `growth_tools.py artifacts` |
| check_growth_checkpoint_readiness.py | `growth_tools.py checkpoint-readiness` |
| preflight_trained_recovery_import.py | `growth_tools.py import-checkpoints` |
| qualify_packed_data.py | `growth_tools.py packed` |
| prepare_growth_stage.py | `growth_tools.py prepare-stage` |

Each subcommand retains its existing flags. Shared-expert insertion, full-width inherited sharing and selected-channel inherited sharing now live together in `week2/growth_shared.py`. Family sampling, parent-map validation and observed family counts live together in `week2/growth_routing.py`. Callers and code-pin collection use the new paths.

This refactor changes current module paths and therefore future source/package hashes. Frozen run bundles are not regenerated: historical replay must use their original revisions. Reusable depth/expert/state operators and substantive tests remain separate. The PR is reduced from 60 to 53 files without dropping an operation or test.

Consolidation validation: complete G5 suite **633 passed, 16 skipped, 125 passing subtests**. The ten shared/routing function ASTs match their pre-consolidation definitions exactly. Two new CLI tests cover command help and preservation of the native conversion/artifact-validation handoff. Earlier validation counts above remain revision-specific. No frozen experiment records or bundles changed.
