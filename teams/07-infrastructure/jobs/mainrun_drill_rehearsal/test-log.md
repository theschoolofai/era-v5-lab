# Test log: rehearsal of the main-run kill drill (`2026-12-01-mainrun-kill-drill.md`)

Owner: Smita Sasindran (smitasasindran), Team 07. Run on 1 Dec 2026, 19:32 to 19:54 UTC.

This is a rehearsal of the request's steps on a short run. It is not the main run and not a quality result.

## What was run

- Notebook: [rehearsal_colab.ipynb](rehearsal_colab.ipynb), run top to bottom on Colab, one 16 GB cloud GPU.
- Trainer: `teams/05-architecture/harness/train_week2.py` from lab main, with dry run 2's arm (`dryrun2.yaml`) and `run.dtype: fp32` (that GPU has no fast bf16). `--smoke --smoke-steps 80`, `--checkpoint-at-start`, `--checkpoint-interval-s 120`, tokenizer frozen p1536.
- Training text: up to the first 1,500 Markdown files of the repo, one document each. Held-out text: Team 05's smoke fixture.
- Checkpoint store: a local folder (`/content/store`), run ID `rehearsal-1`, `RUN_ID` and `V5_EVENTS_DIR` set.
- The restart was done by hand: the same command with `--resume-committed` and a new `--out`. No Slurm, no scheduler.
- The shell commands (PID check, kill with copies, events filter, pins) are the request's text, with the run ID and store path filled in.

## Result

Everything the request asks for worked in order. Files: [evidence/](evidence/).

| Step | Result |
|---|---|
| Pin step 0 after its first commit | `pin` and `verify` OK (`evidence/pin_part1.txt`) |
| PID check, no kill | Exactly one PID (1482) = the trainer (`evidence/pid_check.txt`) |
| Kill | 2nd commit after step 0 at step 23; kill 60 s later, 19:39:44 UTC. `latest.json` said step 23, and the copies were taken in the same command (`evidence/kill.txt`, `latest_a.json`, `commits_a.jsonl`). |
| Restart | `restore.done` at step 23, 64 s after the kill (including a 5 s pause before the restart). |
| First new commit | Step 34 (`main/step_00000034-e2`), 5 min after the kill |
| Pin K and retention dry run | `pins.json` = [0, 23]; `"protected"` = step 0, step 23, step 34 (the newest). `verify` on both: 0 bad files (`evidence/pin_part2.txt`) |
| `check_drill.py` | See below |

`check_drill.py` with `--commits-b` (`evidence/check_drill.txt`):

| Check | Result | Detail |
|---|---|---|
| 1. Restart lands on the last committed step | PASS | `latest.json` at the kill: step 23; restored step 23; step 23 is the newest commit |
| 2. Kill (b) | NOT CHECKED | Not part of the request |
| 3. Same run id; `commits.jsonl` continues | PASS | `rehearsal-1` everywhere; 4 commits, steps rising, epochs 1 and 2 |
| 3. By hand: a step above K with a higher epoch | PASS | K = 23 (epoch 1); step 34, epoch 2 (`evidence/manual_checks.txt`) |
| 4. Redone steps give the same loss | PASS | Steps 24 to 34: 11 of 11 bit-equal, largest difference 0; steps 0 to 23 carried over, 24 of 24 identical |
| 4. By hand: same data on the redone steps | PASS | `train/scored_tokens` and `train/utf8_bytes` equal on all 11 steps |
| 5. Last run finished | FAIL, by design | `summary.json` says `SMOKE` in smoke mode (a main run says `COMPLETED`) |
| 5. No lost steps | PASS | 81 training rows (steps 0 to 80), none missing, none twice; `losses.txt` 80 lines, equal to `metrics.jsonl` |

## Notes

- Only steps 24 to 34 could be compared, because the killed attempt flushed its metrics up to step 34 (every 10 steps).
- Attempt 1's log has one CUDA allocator out-of-memory warning during a save (1 GB request, 0.78 GB free). The run went on, and its saves and results are unaffected. Training stalled about 2 s per save; each commit took about 100 s to finish on Colab's disk. The final save at step 80 waited 66 s for the one before (`checkpoint.backpressure`).
- The two attempts' `manifest.json` files are not committed: they name the GPU model. `check_drill.py` does not read
  them. The notebook still copies them into the downloaded zip.
- `events/rehearsal-1.jsonl` also holds events written by the `ckpt.py` commands (`provenance_unknown`, `retention`). `check_drill.py` ignores them.

## What this does not test

- The main run's launch path: Slurm or `queue_runner.sh`, `srun`, a restart done by the system, 8 GPUs, bf16, the 600 s interval, the real training text.
- The PID check on the main-run node. Here the trainer had no worker processes. The check must still be run on the node before the kill, as the request says.
- Whether the restart restores the same loss on the main-run hardware; this run is one 16 GB cloud GPU.
