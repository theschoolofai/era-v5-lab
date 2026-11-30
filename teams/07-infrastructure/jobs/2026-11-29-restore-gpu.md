# Job request: restore test on 2 GPUs with NCCL, same world size, Muon

Lab 5, Team 07 core task 1 + design task 4 (resume), the GPU/NCCL run of the resume tests (Pratik's part of the
split, G7 28 Nov). TSAI's brief: resume "with the same next batch and the same loss, at the same and at another world
size". Pradeep's reshard drill (`jobs/2026-11-29-reshard-drill.md`) covers another world size (2 GPUs to 1); this
request covers the same world size on 2 GPUs, through NCCL and DDP, which no GPU run has shown yet. It is Team 05's
tiny MoE, **not** the main-run model.

**Run this after #1002 merges:** `restore_test.py` gets its job mode (`--run-id`, `--max-time-min`, `result.json`)
there.

```
Team:            07-infrastructure
Owner:           Pratik Mukherjee (pratik-2025)
Lead approval:   sureshmantha (pending)
Question:        Does a checkpoint saved by 2 GPU ranks (NCCL, DDP, Muon + AdamW) restore through the Checkpointer on the same 2 GPUs and continue with bit-equal loss and the same batches at every step, as a run that never stopped?
Script:          teams/07-infrastructure/jobs/restore_test/restore_test.py (depends on #1002 merged: the job mode comes with it)
Command:         python jobs/restore_test/restore_test.py --run-id g7-restore-gpu-20261129-01 --device cuda --nproc 2 --optim muon --max-time-min 30
Config:          teams/05-architecture/configs/config_v0.yaml with teams/05-architecture/configs/small/tiny_moe.yaml (the script's defaults)
Inputs:          synthetic (Team 05's seeded token stream, generated in the job; no data, no network)
Hardware:        2 GPUs
Max time:        30      (R1 exception requested: restore_test.py has no self-stop, please stop the job at 30 min if it hangs; the CPU rehearsal takes 32 s)
Precision:       fp32, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8 (set by the script); torch 2.14.1 (pinned in teams/04-ke2/src/requirements.txt)
Measures:        run A (2 GPUs, no stop) and run B (2 GPUs, stopped at step 150, restored from the checkpoint at step 100 on the same 2 GPUs): loss_ntp and loss_mtp bits and the global batch data id at every step 101-200; exit code
Expected result: exit 0 and "PASS restore_test nproc=2->2 muon cuda": steps 101-200 bit-equal, data ids equal; result.json status "pass". Exit 1 = a step or a data id differs; exit 78 = a run crashed (for example the restore refused the checkpoint)
Outputs:         out/g7-restore-gpu-20261129-01/ (result.json, logs/job.log, logs/events.jsonl, ckpt/ with MANIFEST.json and commits.jsonl, rows/*.jsonl; 50 MB or less)
Test log:        teams/07-infrastructure/jobs/2026-11-29-restore-gpu.log (the same command with --device cpu, 2 gloo processes: PASS, check-out PASS)
Run ID:          g7-restore-gpu-20261129-01
Devices:         2
Log path:        ./out/g7-restore-gpu-20261129-01/logs/
Checkpoint path: ./out/g7-restore-gpu-20261129-01/ckpt/
```

## Notes for TSAI

1. **Run from `teams/07-infrastructure`, after #1002 merges.** Needs torch 2.14.1, the pinned version (DDP
   `init_sync` needs 2.14.1 or newer), and Team 04's `kronecker_embeddings`
   (`pip install -r teams/04-ke2/src/requirements.txt`).
2. **Check the output:** `python queue/queue_rules.py check-out ./out --run-id g7-restore-gpu-20261129-01`.
3. **What a pass proves, and no more:** at the same world size on GPUs, the saved state (weights, Muon `buf`, AdamW
   moments, scalars, data position) comes back exactly, so training continues bit for bit. Bit equality is between
   run A and run B on the same machine, not against the CPU numbers.
4. **R1 exception requested.** Unlike `restart_test.py`, `restore_test.py` does not stop itself before `Max time`
   (the same as Pradeep's reshard drill, which uses this script). The CPU rehearsal finishes in 32 s; please stop
   the job at 30 minutes if it hangs. Adding a deadline to the script itself belongs with #1002, which owns it.
5. **Order:** independent of the reshard drill, the health baseline and the failure test; any time after #1002.
