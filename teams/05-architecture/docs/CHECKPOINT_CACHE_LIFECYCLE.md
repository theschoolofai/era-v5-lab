# Local checkpoint-cache placement (D5)

The trainer's default cache is `<out>/checkpoint-cache`. Every attempt gets a new `--out`, so G7's per-cache `keep_local=2` does not bound earlier attempts' copies. Restore staging is also outside that retention. This is the known D5/C14 gap in Team 7's main-run checklist.

This change follows [Team 7's D5 request in #819](https://github.com/theschoolofai/era-v5-lab/pull/819#issuecomment-7183200627): supply one stable node-local cache root for the run, while retaining the existing G7 retention and launcher cleanup mechanisms. There is no trainer ownership lock, custom reclamation module, or trainer-side deletion.

## Interface

- `--checkpoint-cache-dir PATH` overrides the cache root passed to `Checkpointer`.
- `V5_CKPT_CACHE_ROOT` supplies the same default for launcher-owned commands. An explicit CLI path takes precedence.
- A checkpoint store is required with either override.
- Without either override, `<out>/checkpoint-cache` remains the default.
- Supply the root, not a run subfolder: G7 appends the run ID. Keep the cache separate from the durable checkpoint store; use a separate root for unrelated stores that reuse a run ID.

Every attempt of the same run must use this same root on that node. G7's existing `keep_local=2` then bounds saved copies across attempts after saves finish. Capacity must still allow a third in-flight save and a restore copy until cleanup. Logs, metrics and native exports remain under each attempt's output directory. No G7 source, checkpoint schema or ownership rule is changed.

## Required Team 7/8 integration

The launcher must confirm that the previous attempt ended before reusing the run cache, as in #826. This option is not a concurrent-writer safety mechanism; G7 epoch fencing governs publication and is not proof that an old local writer stopped.

Team 7 chooses the node-local disk and passes the root as an owned option/environment value. Its existing `slurm/epilog.sh` removes `/nvme/ckpt/*/restore` after a job ends. If a different root is selected, Team 7 must update that cleanup route accordingly. Registering and executing the epilog on the target cluster still needs operator evidence. Outside Slurm, an operator must perform equivalent restore-staging cleanup after the process exits. Without that route, saved copies are bounded but restore staging can still accumulate. Legacy attempt caches are not migrated or automatically removed.

Team 8 must exclude the disposable cache root from log shipping; the per-attempt metrics paths remain unchanged. Placement, space admission, launcher allowlisting and epilog deployment are not certified by this Team 5 PR.

## CPU/local proof

```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m pytest -q -s -p no:cacheprovider --rootdir=. teams/05-architecture/tests/test_week2_checkpoint_cache.py teams/05-architecture/tests/test_week2_checkpoint_cache_restarts.py teams/05-architecture/tests/test_week2_team7_checkpoints.py teams/05-architecture/tests/test_week2_exposure_commit.py::Commit::test_resuming_a_committed_checkpoint_restores_the_lineage_of_the_loaded_model
```

Tests cover the CLI/environment no-store guard, unchanged default placement, explicit placement and CLI precedence over the environment. The real G5 trainer + G7 DCP/LocalStore integration uses four fresh processes at steps 3, 6, 9 and 12 with a shared root, exercising CLI and environment activation. A changed-LR restore must be refused without changing saved cache files. After each process exits, the test executes the existing epilog script with only its fixed node path substituted by an isolated fixture path. This is an epilog-contract rehearsal, not a Slurm deployment test.

At most two saved copies must remain across attempts, and restore staging must disappear after the epilog. Immutable durable checkpoint and earlier output files are hashed across later attempts. Final model, optimizer, stream, loss traces and RNG must equal the uninterrupted control exactly. Synthetic data, AdamW, one CPU process, local filesystem only; no GPU, distributed or remote-store claim.

PR1970's final-checkpoint watchdog, PR1851's durable-store retention and PR1942/PR1972's commit-history repair are separate changes. This PR does not depend on them.

## Recorded result

On main `83af1b61` plus this local patch, Linux CPU, PyTorch 2.14.1+cpu:

```text
17 passed, 16 warnings, 18 subtests passed in 688.21s (0:11:28)
```

| Completed step | Saved copies after process exit | Restore copies after epilog | Logical cache bytes after epilog |
|---|---:|---:|---:|
| 3 | 2 | 0 | 1,542,945 |
| 6 | 2 | 0 | 1,546,548 |
| 9 | 2 | 0 | 1,550,096 |
| 12 | 2 | 0 | 1,553,783 |

The four-attempt final checkpoint matches the independent uninterrupted control exactly for model, optimizer, stream, step, both loss traces and Torch/CUDA/Python/NumPy RNG state (CUDA state is empty in this CPU run). The refused resume leaves saved cache files unchanged, and later attempts preserve earlier immutable store/output file hashes. Byte counts are logical fixture sizes, not a production disk-capacity estimate. The test rehearses the existing epilog at a substituted fixture path; real Slurm deployment and Team 7/8 activation remain outstanding.
