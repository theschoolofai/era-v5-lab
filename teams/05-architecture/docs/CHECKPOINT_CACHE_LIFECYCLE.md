# Local checkpoint-cache placement (D5)

Team 7 requested a cache-root flag in [#819](https://github.com/theschoolofai/era-v5-lab/pull/819#issuecomment-7183200627). Every attempt has a new `--out`; caches below those folders accumulate because G7 retention sees only one attempt. A stable node-local root lets the existing G7 retention cover the run. There are no new locks, ownership records or trainer-side deletion.

## Interface and safety

- `--checkpoint-cache-dir PATH` selects the root passed to `Checkpointer`. G7 appends the run ID; do not pass a run subfolder.
- Without the flag, the default remains `<out>/checkpoint-cache`.
- The trainer does not read `V5_CKPT_CACHE_ROOT`. An exported variable does not change placement or break smoke runs without a store. Team 7 passes its selected value through the owned CLI flag.
- An explicit cache override requires `--checkpoint-store`.
- For a local store, resolved cache and store roots must be separate and non-nested. This also rejects symlink aliases and an unsafe default location. Rejection happens before input loading, output creation or checkpoint writes. The local comparison does not apply to `s3://` stores.
- Each attempt's `manifest.json` records the resolved path in `team7_checkpoint.cache_root`. The path is operational metadata, not a numerical recipe setting.

Completed saves retain two local copies by default across attempts. Capacity must still allow a third in-flight copy and restore staging. Logs, metrics and native exports stay in each attempt's output directory. Older legacy caches are not migrated or removed.

## Team 7/8 integration

Team 7 selects the stable node-local root and wires the owned flag into the launcher. The previous process must have ended before the cache is reused; publication fencing does not prove that a local writer stopped. Use separate roots for unrelated stores that reuse run IDs.

G7's current epilog targets `/nvme/ckpt/*/restore`. A different cache root needs matching cleanup. Team 7 registers and checks this epilog on the target node; outside Slurm an operator needs equivalent post-process cleanup. Without this route, saved copies are bounded but restore staging still accumulates. Team 8 confirmed its watchers/loaders do not read the cache and need no change. Node-to-controller transport is not owned by Team 8; whoever supplies it must exclude disposable caches while preserving metric ingestion.

The first-save free-space check is a separate [Team 7 follow-up](https://github.com/theschoolofai/era-v5-lab/pull/2017#issuecomment-7722400786). This change does not modify that check or the existing `--local-retain` disk-reserve logic.

## Reproduce

From repository root, run each new file alone and then the combined checkpoint controls. No inherited Team 7 `PYTHONPATH` is required:

```sh
python -B -m pytest -q -p no:cacheprovider --rootdir=. teams/05-architecture/tests/test_week2_checkpoint_cache.py
python -B -m pytest -q -s -p no:cacheprovider --rootdir=. teams/05-architecture/tests/test_week2_checkpoint_cache_restarts.py
python -B -m pytest -q -s -p no:cacheprovider --rootdir=. teams/05-architecture/tests/test_week2_checkpoint_cache.py teams/05-architecture/tests/test_week2_checkpoint_cache_restarts.py teams/05-architecture/tests/test_week2_team7_checkpoints.py teams/05-architecture/tests/test_week2_exposure_commit.py::Commit::test_resuming_a_committed_checkpoint_restores_the_lineage_of_the_loaded_model
```

Use `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` for the recorded CPU checks. Placement tests isolate the G7 import path. Overlap tests retain a durable checkpoint marker and pin record and verify rejection before config reads or any file changes. A remote-store path test needs no S3 access.

The restart test uses the actual G5 trainer and G7 DCP/LocalStore, synthetic data, AdamW and separate processes stopping at steps 3, 6, 9 and 12. Exactly two saved copies must exist before and after each epilog. The existing epilog is run only after process exit with its fixed root replaced by a bounded fixture root. A changed-LR resume must be refused, and final model, optimizer, stream, loss traces and RNG states must match an uninterrupted control exactly. Earlier immutable store/output hashes must remain unchanged.

This is CPU/local contract proof, not real Slurm, GPU, distributed, remote-store or production-capacity validation. PR1970's final-save watchdog and G7 durable-store/journal work are separate.

## Current review validation

The original revision's 17-test result predates these review fixes. On `96c2a4cc`, local Linux CPU checks with PyTorch 2.14.1+cpu passed the placement file alone (10 tests) and restart file alone (1 test); the local combined run did not produce a final result and is not claimed as passed.

[Team 7's independent re-review](https://github.com/theschoolofai/era-v5-lab/pull/2017#issuecomment-7725173383), on Linux CPU with PyTorch 2.15.0, reports 10 placement tests, 1 restart test, 25 combined tests plus 23 subtests, and 114 additional checkpoint-store tests plus 30 subtests (4 skipped). These results are attributed to Team 7, not a local rerun.

[Team 8 confirmed](https://github.com/theschoolofai/era-v5-lab/pull/2017#issuecomment-7726155440) that no watcher/loader change is needed: those readers consume per-attempt metrics and manifests, not checkpoint caches. Team 8 does not own file transport from nodes to controllers; that transport's ownership and cache exclusion must be settled separately. Team 7's launcher wiring, deployed epilog check and first-save capacity follow-up remain separate; no production activation is claimed.


After merging main `33f1b039`, the focused placement, watchdog and heartbeat checks passed locally: 14 tests, 5 subtests (1 warning), using the documented `-s` invocation. The source integration is at `e0f75bd2`; the subsequent documentation commit does not change runtime code.
