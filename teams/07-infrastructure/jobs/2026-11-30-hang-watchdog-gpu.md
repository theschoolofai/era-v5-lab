# Job request: hang test on 1 GPU, step watchdog ends it, whole job restarts

Lab 5, Team 07, TSAI ruling of 30 Nov (resume and failure tests): "For a hang: make the process stop making
progress and show the watchdog (a heartbeat timeout) kills it and the restart happens", as a short 1-GPU job.
The kill half of the ruling is `jobs/2026-11-29-restart-gpu.md` (#1020). This is the same test with the fault
changed: run B's first attempt stops at a random step and blocks forever (no SIGKILL from outside). Team 05's
step watchdog (`teams/05-architecture/harness/week2/watchdog.py`, the one `train_week2.py --watchdog-s` and
`mainrun.sbatch` use) must see no finished step for `WATCHDOG_S`, dump the stacks, write the exit note (cause
`hang_watchdog`) and exit 75; `ckpt/supervisor.py` must restart the whole job, which resumes from the last
COMPLETE checkpoint. It is Team 05's tiny MoE, **not** the main-run model.

```
Team: 07-infrastructure
Owner: Pradeep Kumar GS (pradeep-kumar-gs)
Lead approval: sureshmantha (pending)
Question: On the lab GPU, with Muon + AdamW (TSAI's shape rule), when the training process stops making progress at a random step, does the step watchdog end it (exit 75, cause hang_watchdog) and does the restarted job resume from the last COMPLETE checkpoint with the same next batch, the same loss and no lost or repeated step, compared with a run that never stopped?
Script: teams/07-infrastructure/jobs/restart_test/restart_test.py
Command: python jobs/restart_test/restart_test.py --run-id g7-hang-watchdog-gpu-20261130-01 --device cuda --optim muon --hang --kill-seed 20261130 --watchdog-s 20 --max-time-min 30
Config: teams/05-architecture/configs/config_v0.yaml + teams/05-architecture/configs/small/tiny_moe.yaml (the script's defaults)
Inputs: synthetic (Team 05's seeded token stream, generated in the job; no data, no network)
Hardware: 1 GPU
Max time:        30      (the CPU rehearsal takes 29 s: two runs of 200 steps on the tiny model plus the 20 s hang)
Precision: fp32, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8 (set by the script)
Measures: run A (no stop, watchdog armed) and run B (hangs after the drawn step, ended by the watchdog, restarted by ckpt/supervisor.py from latest.json): loss_ntp and loss_mtp bits and batch data id at every step 1-200; hang step, watchdog exit code and exit note, time the hung attempt lasted, restored step, number of restarts; exit code
Expected result: exit 0 and "PASS restart_test cuda muon: hang after step 60, watchdog exit 75 after ~22 s, restarted from COMPLETE checkpoint step 50, steps 1-200: loss_ntp and loss_mtp bit-equal, data ids equal"; result.json status "pass", numbers.exit_note {code 75, cause hang_watchdog, step 60}. Exit 1 = a step differs, or the watchdog did not fire as expected; exit 78 = the run crashed; exit 75 = stopped at the time limit
Outputs: out/g7-hang-watchdog-gpu-20261130-01/ (result.json, detail.json, logs/job.log with the watchdog's stack dump, logs/events.jsonl with train.watchdog, logs/supervisor.jsonl, logs/runs/ with the exit note, ckpt/a and ckpt/b with latest.json, commits.jsonl and MANIFEST.json; 19 MB on CPU, under 50 MB)
Test log: teams/07-infrastructure/jobs/2026-11-30-hang-watchdog-gpu.log (the same command with --device cpu: PASS, 200 of 200 bit-equal, check-out PASS)
Run ID: g7-hang-watchdog-gpu-20261130-01
Devices: 1
Log path: ./out/g7-hang-watchdog-gpu-20261130-01/logs/
Checkpoint path: ./out/g7-hang-watchdog-gpu-20261130-01/ckpt/
```

## Notes for TSAI

1. **Run from `teams/07-infrastructure`.** Needs Team 04's `kronecker_embeddings`
   (`pip install -r teams/04-ke2/src/requirements.txt`), the same as #1020's restart job.
2. **Check the output:** `python queue/queue_rules.py check-out ./out --run-id g7-hang-watchdog-gpu-20261130-01`.
3. **The hang step** comes from `--kill-seed 20261130`: random but repeatable, step 60. Checkpoints every 25
   steps, so the restart resumes from step 50 and steps 51-60 are done twice (only the second value is compared).
4. **The hang is real, not simulated:** the trainer blocks in `threading.Event().wait()` with the watchdog armed;
   nothing from outside kills it. Only Team 05's watchdog thread ends the process (`os._exit(75)`). The test fails
   if the restart is not exactly one exit 75, if the exit note is not `hang_watchdog` at the hang step, or if the
   hung attempt lasted less than `--watchdog-s`.
5. **20 s, not the production 600 s:** the limit is a flag; 20 s keeps the job short. Steps here take
   milliseconds, so 20 s cannot fire on a healthy step (run A runs with the same watchdog armed and must finish).
6. **What pass proves, no more:** a process that stops making progress is ended by the step watchdog and the
   whole job restarts from the last COMPLETE checkpoint, with no lost or repeated step after the restart. It does
   not test a hang inside an NCCL collective (one GPU, no collective); under the 30 Nov failure model the whole
   job restarts either way.
7. **Supervisor wording:** the supervisor log calls exit 75 `saved_and_stopped`, its name for code 75. Here
   nothing was saved at the hang; the exit note (`cause hang_watchdog`) is what says why.
