# D3: restart before the first committed checkpoint

Updated against main `d8b31175` on 2 Dec 2026. This document describes #826's
single-process initialization path, not distributed training or automatic recovery.

## Review and rollout status

The [Team 7 review on #826](https://github.com/theschoolofai/era-v5-lab/pull/826#issuecomment-7224230860)
confirmed the checkpoint contract after the candidate precheck was added.
[TSAI accepted operator-triggered one-node restart](https://github.com/theschoolofai/era-v5-lab/pull/826#pullrequestreview-6096785004)
subject to merging the launcher job-status check. That check merged in #956.
The [G5 lead approved #826 on 30 Nov](https://github.com/theschoolofai/era-v5-lab/pull/826#pullrequestreview-6114922661).
The current-main refresh needs review of its new diff and evidence; these reviews
are not a claim of target-cluster acceptance or approval for other topologies.

## Problem and behavior

A trainer can claim a run ID and stop before its first checkpoint commits.
Ordinary fresh mode refuses that run ID, while committed resume has nothing to
restore. D3 permits initialization again after the previous attempt stopped.
It starts from the supplied reviewed inputs, not from uncommitted progress.

With a checkpoint store and `--checkpoint-at-start`, without native or committed
resume, G5 uses only G7's public checkpoint interfaces:

1. Read `candidates()` before claiming. Existing committed candidates cause exit
   78 with `use --resume-committed`, leaving the live owner's pointer unchanged.
2. Call `claim()` to acquire an ownership epoch through G7's existing CAS/fencing.
3. Read `candidates()` again. A checkpoint committed between the precheck and
   takeover is refused; this race path may already have advanced ownership.
4. With no candidates, request a step-zero checkpoint and wait for its commit
   before the first optimizer update. The watchdog covers evaluation/save/wait.

Lost ownership exits 78. A skipped, failed or unconfirmed step-zero commit exits
75 before training updates. G5 adds no lock protocol, recovery flag, pointer
identity field, private-state assignment or G7 implementation change.
Unreferenced uploads are not restored or deleted. Existing committed restore
keeps its checks. Without the initialization flag, ordinary fresh startup retains
its run-ID check and lazy claim. The output manifest records `team7_initialization`.

## Current-main integration

This refresh keeps main's mixture source, sampled-routing/growth resume safeguards,
head chunking, external heartbeat and smoke-only resume controls. It also retains
`steps = completed if args.prepare_only else ...`, so preparing an untrained growth
template cannot accidentally enter training. Both main's strict tensor-load test
for `--resume-allow-change` and D3's recovery regression tests are retained.

## Launcher and storage boundary

The caller must confirm the previous attempt stopped. #956 added `claim-owner`
and `sacct` classification to main. It still holds claim-only runs with exit 78
for both ended and unconfirmed owners. Enabling the ended-owner route to
`--checkpoint-at-start` remains a G7 follow-up; this PR does not edit that route.
A direct invocation does not acquire independent proof of process death.
The interim new-run-ID procedure applies only where nothing committed.

The store must be confirmed before adoption. G7's S3 `exists()` still maps all
ClientError responses to false at this pinned main; candidate reads can mistake
an access failure for no checkpoints. G7 owns making these reads fail closed
before adopting this path on S3. Filesystem fixtures do not validate S3 behavior.

## Future multi-rank prerequisite

Every rank currently reads `candidates()` independently. Different observations
or read errors could cause one rank to exit while another enters collective
`claim()` and hangs. Before distributed G5 use, classify candidates on rank 0 and
broadcast decisions/errors for both checks; test disagreement and coordinated
exits. This is documented, not implemented. The two-process success test uses
G7's tiny model/loader and does not establish distributed G5 training support.

## Validation and remaining work

Use PyTorch 2.14.1+cpu for the local regression evidence. Earlier 2.5.1 tests
exposed optimizer-state restore incompatibilities also reproducible on pristine
main; those results must not be relabeled as 2.14 evidence. CUDA 2.14 is not
installed in this environment. Runtime/dependency alignment belongs in its own
reviewed change, not in this conflict refresh.

Current-refresh test results are recorded below. Pending operational
work includes G7's enabled routing, confirmed store, and target-environment
launcher/trainer validation. No DR2 job is modified. D4 rollback is separate.

## Current-main validation (2 Dec 2026)

Pinned main: `d8b31175`. Functional merge revision: `8f869e4e`.
PyTorch 2.14.1+cpu: full G5/G8 suite plus both G7 T33 cases passed with
**643 passed, 18 skipped, 146 subtests passed**. The focused D3 checkpoint
and watchdog run passed with **24 passed, 22 subtests passed**.

Combined with the refreshed standalone D4 revision, the full same-scope suite
passed with **646 passed, 20 skipped, 160 subtests passed**. Focused combined
checkpoint/rollback/G8/T33 checks passed with **36 passed, 2 skipped,
36 subtests passed**. Current Linux launcher/queue tests: **58 passed**.

The separate CUDA 2.5.1 fixture bridge passed fresh initialization, committed
resume, per-attempt metrics and claim-only owner holds. It also confirmed
production rollback routing remains refused. SLURM was mocked; this is not
CUDA 2.14, S3 or target-cluster acceptance. Scoped diff checks against pinned
main passed. Growth/mixture/heartbeat behavior was retained in the full suite.
