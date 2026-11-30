```
Team:            07-infrastructure
Owner:           Mallikarjun sajjan (millermuttu)
Lead approval:   sureshmantha (pending)
Question:        On a 1 node x 8 GPU machine (the Lab 5 assumption), does training survive the three failures of health/lab5_procedure.md §2: F1 a health check that fails during training (detect, save, exit 75, 0 steps lost, held, exact restore), F2 one GPU stuck in a NCCL all-reduce (the others stop after the timeout, flight-recorder trace in ./out), F3 one rank frozen with no NCCL error (watchdog exit 75, exact restore)?
Script:          teams/07-infrastructure/jobs/failure_test/failure_test.py
Command:         python jobs/failure_test/failure_test.py --run-id g7-failure-test-20261129-01 --device cuda
Config:          none (every setting is a command-line default in the script; the trainer reads support/simulation/config_v0.yaml)
Inputs:          synthetic
Hardware:        8 GPUs
Max time:        45      (CPU test: 7 min with 2 ranks; on 8 GPUs about 15 min: 4 training runs of 2000 steps x 0.05 s, 2 health intervals of 30 s, a 120 s watchdog and a 60 s NCCL timeout)
Precision:       fp32
Measures:        F1: detect_s, drain reason, trainer exit code, saved step, lost steps, held and repaired verdicts, restored step, steps with equal loss bits vs a run with no fault. F2: seconds to failure, the flight-recorder files. F3: watchdog detect_s, exit code and cause, saved and restored step, lost steps, steps with equal loss bits
Expected result: F1 PASS: detected within 60 s (30 s interval + check time), reason drill_force_fail, exit 75, lost steps 0, held verdict fail, repaired verdict pass, restored step = saved step, 2000 of 2000 steps bit-equal. F2 PASS: failure within 120 s (60 s timeout + 60 s), at least one trace file under logs/nccl_trace/. F3 PASS: watchdog within 180 s, exit 75 cause hang_watchdog, restored step = last commit, 2000 of 2000 steps bit-equal
Outputs:         out/g7-failure-test-20261129-01/ (result.json, logs/, rows/, ckpt/ receipts; 50 MB or less)
Test log:        teams/07-infrastructure/jobs/2026-11-29-failure-test.log (CPU, 2 ranks: F1 and F3 PASS, F2 skipped on CPU: it needs NCCL)
Run ID:          g7-failure-test-20261129-01
Devices:         8
Log path:        ./out/g7-failure-test-20261129-01/logs/
Checkpoint path: ./out/g7-failure-test-20261129-01/ckpt/
Depends on:      g7-health-baseline-8gpu-20261128-01 (status pass, medians in thresholds.yaml)
```

Note for the reviewer: run it only after the baseline job above has passed and its medians are in `health/thresholds.yaml`. Without an 8-GPU entry there, the script stops at once with exit 78 and says why. **F2 runs for the first time on this node**: on CPU it is skipped because it needs NCCL, so this run is its first real test.

`result.json` holds every number above, per case. The job never drains the node: it runs `health_check.py --mode periodic --report-only` and sends SIGUSR1 itself, in place of Slurm. The F1 drill is a file in `./out/<run_id>/health_state/`, and the job removes it at the end even if it fails. Nothing in the job can harm the GPUs: F2 is a rank that sleeps, F3 is `SIGSTOP` on one trainer process.

If `logs/health/f1_before.json` shows a real `fail` before the drill, F1 is reported as failed with that reason, because the drill would prove nothing on a node that is already failing. That report is then a finding about the node.

Python packages: `torch==2.14.1` (the lab pin; NCCL), `pyyaml==6.0.2`. `torchfrtrace` is used for `logs/f2_torchfrtrace.txt` if it is installed; F2's pass does not depend on it.
