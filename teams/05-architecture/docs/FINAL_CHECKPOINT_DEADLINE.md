# Final checkpoint deadline

The trainer uses a separate wall-time deadline for its final checkpoint flush, save and wait. A local asynchronous DCP write may stall before any remote store call begins, so the per-store-call upload timeout does not cover this phase.

`--final-checkpoint-timeout-s` is a positive finite number of seconds, default 600. `V5_FINAL_CHECKPOINT_TIMEOUT_S` sets its default for launcher-owned commands. CLI values take precedence. It applies only with `--checkpoint-store`, and remains active when `--watchdog-s 0` disables optimizer-step timing. The deadline does not enter numerical run identity: changing it changes supervision, not the model or data recipe.

The existing G7 main-run argument allowlist does not accept this new CLI flag. Set and export `V5_FINAL_CHECKPOINT_TIMEOUT_S` in the job environment instead; no G7 files are changed. Production operators must size this budget from measured healthy flush/save/wait time, with margin. The 600-second initial default follows existing main-run watchdog timing. Production-size checkpoint timing has not been measured.

On expiry the watchdog emits `train.watchdog` with `phase: final_checkpoint`, `step` (completed optimizer step), `last_observed_commit`, `idle_s` and `limit_s`. The last-observed commit is a snapshot at entry, not an assertion that no later commit can have happened. The exit note uses the existing retry cause `hang_watchdog`, exit 75, and names the phase. The watchdog hard-exits the process because a blocked local DCP writer cannot be safely cancelled by returning from the main thread. G7's ordinary restore chooses the actual durable checkpoint next time.

If the final save times out twice at the same committed step and the events show `phase: final_checkpoint`, investigate the I/O and raise `V5_FINAL_CHECKPOINT_TIMEOUT_S` before the next start when healthy saves need longer. Retrying with the same insufficient limit cannot complete that save. Team 7's merged [#1941](https://github.com/theschoolofai/era-v5-lab/pull/1941) counts consecutive `hang_watchdog` or `heartbeat_stale` exits in the Slurm wrapper: by default, three such exits without a new committed step/path hold the job with exit 78, cause `hang_loop`. This bounds retries; it does not adjust the timeout or make the save succeed. Inspect the cause and budget before releasing the hold. The hold depends on an available shared hang ledger; if that ledger is unavailable or its conditional update races, the wrapper reports `hang_ledger_unavailable` and retries. Direct trainer runs do not acquire this Slurm wrapper policy automatically.

Team 7's merged [#1978](https://github.com/theschoolofai/era-v5-lab/pull/1978) adds CK-21 for a save that has started but neither committed nor failed: MEDIUM at 600 seconds and HIGH/page at 1200 seconds. Its live watcher measures to the clock even after training steps stop. This is the alert path for an open save, not a replacement for the watchdog or the #1941 retry hold; the watcher and paging route must be deployed.

Healthy saves close the timer before final native export. Ordinary optimizer-step behavior and G7's per-store-call timeout/fence are unchanged. The timer also closes on handled errors. No new checkpoint schema or dependency is introduced.

Local Linux validation passed on main `0863fad3`, without #1946. An earlier compatibility run also passed with #1946 applied.

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m pytest -q -p no:cacheprovider --rootdir=. teams/05-architecture/tests/test_week2_final_checkpoint_watchdog.py teams/05-architecture/tests/test_week2_team7_checkpoints.py teams/05-architecture/tests/test_week2_exposure_commit.py
```

```text
41 passed, 23 warnings, 29 subtests passed in 209.40s
```

The integration checks cover:

- Healthy final save succeeds.
- A seven-second local write succeeds with a fifteen-second final budget, despite a five-second optimizer-step limit.
- A stalled final local write exits 75 with a two-second final budget, with either the step watchdog on or off.
- Both interrupted cases restore committed step 1 in a fresh process. Model, optimizer, data cursor, loss traces and RNG match an uninterrupted run.
- Paid accounting records the replay as additional spent work while accepted lineage matches the recovered model; no reservations remain.

Scope: CPU local-folder tests with fixture artifacts/documents. GPU/distributed/S3 execution, kernel-level uninterruptible I/O and a production-sized budget are unproven. This guard does not cover startup, post-commit native export, monitoring deployment or every finalization operation. It does not replace a scheduler/job wall-time limit for failures a Python thread cannot interrupt.
