# Job request: reshard drill, 2 GPUs to 1 (restore at fewer ranks, same global batch)

Lab 5, Team 07 design task 4 (resume), and the open item from core 4 / design 6 (Mallikarjun, 29 Nov). TSAI's
rule: a failed node may restart on fewer GPUs, with the same global batch, only after a reshard drill (N ranks to
fewer) has passed. This is that drill on GPUs and NCCL, on Team 05's tiny MoE. It is **not** the main-run model:
`train_week2.py` is single-process today and `slurm/mainrun.sbatch` allows exactly one task, so the main run
cannot reshard yet. When Team 05's trainer runs on more than one GPU, this drill runs again on it.

```
Team:            07-infrastructure
Owner:           Pradeep Kumar G S (pradeep-kumar-gs)
Lead approval:   sureshmantha (pending)
Question:        Does a checkpoint saved by 2 GPU ranks (NCCL, DDP, Muon + AdamW) restore through the Checkpointer on 1 GPU and continue on exactly the same global batches, with the first loss after the restore equal to the saved weights' loss up to rounding?
Script:          teams/07-infrastructure/jobs/restore_test/restore_test.py
Command:         python jobs/restore_test/restore_test.py --run-id g7-reshard-drill-20261129-01 --device cuda --nproc 2 --resume-nproc 1 --optim muon --max-time-min 30
Config:          teams/05-architecture/configs/config_v0.yaml with teams/05-architecture/configs/small/tiny_moe.yaml (the script's defaults)
Inputs:          synthetic (Team 05's seeded token stream, generated in the job; no data, no network)
Hardware:        2 GPUs
Max time:        30      (the CPU rehearsal takes 44 s; four short launches of 200 steps on a tiny model)
Precision:       fp32, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8 (set by the script)
Measures:        per step 101-200: global batch position and sha256 of run A (2 GPUs, no stop) and run B (2 GPUs to step 150, restored from step 100 on 1 GPU); first-step loss gap after the restore against the tolerance (the larger of run C's step-1 gap, run C = straight run on 1 GPU, and 4 float32 units of the loss); later drift, run B and run C; exit code
Expected result: exit 0 and "PASS restore_test nproc=2->1 muon cuda": data ids equal at steps 101-200; first-step gap within the tolerance; result.json status "pass". Exit 1 = a data id or the first-step loss differs; exit 78 = a run crashed (for example the restore refused the checkpoint)
Outputs:         out/g7-reshard-drill-20261129-01/ (result.json, logs/job.log, logs/events.jsonl, ckpt/a b c/ with MANIFEST.json and commits.jsonl, rows/*.jsonl, rows/detail.json; 50 MB or less)
Test log:        teams/07-infrastructure/jobs/2026-11-29-reshard-drill.log (the same command with --device cpu: PASS, check-out PASS)
Run ID:          g7-reshard-drill-20261129-01
Devices:         2
Log path:        ./out/g7-reshard-drill-20261129-01/logs/
Checkpoint path: ./out/g7-reshard-drill-20261129-01/ckpt/
```

## Notes for TSAI

1. **Run from `teams/07-infrastructure`.** Needs torch 2.14.1 or newer (the script stops with a clear message on
   older torch: DDP `init_sync`) and Team 04's `kronecker_embeddings` (`pip install -r teams/04-ke2/src/requirements.txt`).
2. **Check the output:** `python queue/queue_rules.py check-out ./out --run-id g7-reshard-drill-20261129-01`.
3. **What a pass proves, and no more** (Team 05's review on #899): the data stream continues at the right global
   batch after the restore at fewer ranks, and the first forward pass sees the saved weights. Later updates drift
   like any two world sizes; both drifts are in `result.json`, not judged.
4. **Same global batch:** each rank takes rows `rank::world` of the same global batch, so at 1 GPU the one rank
   takes all rows. TSAI's rule says "more gradient accumulation"; this drill keeps the global batch by a larger
   per-rank batch instead. For the main run the two give the same global batch; accumulation saves memory.
5. **Next sizes.** 8 GPUs to 4 or 7 needs the queue rules to allow 8 devices (Mallikarjun's #982 changes
   `MAX_DEVICES`); this request stays within today's 2-device cap.
6. **No self-stop at the time limit (R1).** Unlike `restart_test.py`, this script does not stop itself before
   `Max time`. The CPU rehearsal finishes in 44 s; please stop it at 30 minutes if it hangs.
