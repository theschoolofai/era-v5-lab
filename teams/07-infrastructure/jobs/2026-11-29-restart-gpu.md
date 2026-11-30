# Job request: restart test on 1 GPU with Muon, killed at a random step

Lab 5, Team 07 core task 1 + design task 4 (resume), the GPU run of the resume tests (Pratik's part of the split,
G7 28 Nov). TSAI's brief: "A run killed at a random step resumes with the same next batch and the same loss." Pradeep's
#899 proved it on CPU (`results/restart_cpu_muon.txt`); this is the same test on a lab GPU, with Muon (TSAI's shape
rule) and the kill step drawn at random. The 4 Nov GPU run (`results/restart_node.txt`) used AdamW and a fixed kill
step. It is Team 05's tiny MoE, **not** the main-run model.

```
Team:            07-infrastructure
Owner:           Pratik Mukherjee (pratik-2025)
Lead approval:   sureshmantha (pending)
Question:        On a lab GPU, with Muon and AdamW (TSAI's shape rule), does a training job killed with SIGKILL at a random step restart under the supervisor from the last COMPLETE checkpoint and give the same loss and the same batch at every step as a run that never stopped?
Script:          teams/07-infrastructure/jobs/restart_test/restart_test.py
Command:         python jobs/restart_test/restart_test.py --run-id g7-restart-gpu-20261129-01 --device cuda --optim muon --kill-seed 20261128 --max-time-min 30
Config:          teams/05-architecture/configs/config_v0.yaml with teams/05-architecture/configs/small/tiny_moe.yaml (the script's defaults)
Inputs:          synthetic (Team 05's seeded token stream, generated in the job; no data, no network)
Hardware:        1 GPU
Max time:        30      (the CPU rehearsal takes 20 s; two runs of 200 steps on a tiny model)
Precision:       fp32, deterministic algorithms, CUBLAS_WORKSPACE_CONFIG=:4096:8 (set by the script)
Measures:        run A (no stop) and run B (SIGKILL after the drawn step, restarted by ckpt/supervisor.py from latest.json): loss_ntp and loss_mtp bits and the batch data id at every step 1-200; the kill step, the restored step, the number of restarts; exit code
Expected result: exit 0 and "PASS restart_test cuda muon": SIGKILL after step 142, restarted from the COMPLETE checkpoint at step 125, steps 1-200 bit-equal and data ids equal; result.json status "pass". Exit 1 = a step differs; exit 78 = a run crashed; exit 75 = stopped at the time limit
Outputs:         out/g7-restart-gpu-20261129-01/ (result.json, logs/job.log, logs/events.jsonl, logs/supervisor.jsonl, ckpt/a b/ with latest.json, commits.jsonl and MANIFEST.json; about 24 MB, 50 MB or less)
Test log:        teams/07-infrastructure/jobs/2026-11-29-restart-gpu.log (the same command with --device cpu: PASS, 200 of 200 steps bit-equal, check-out PASS)
Run ID:          g7-restart-gpu-20261129-01
Devices:         1
Log path:        ./out/g7-restart-gpu-20261129-01/logs/
Checkpoint path: ./out/g7-restart-gpu-20261129-01/ckpt/
```

## Notes for TSAI

1. **Run from `teams/07-infrastructure`.** Needs Team 04's `kronecker_embeddings`
   (`pip install -r teams/04-ke2/src/requirements.txt`), as for the 4 Nov run.
2. **Check the output:** `python queue/queue_rules.py check-out ./out --run-id g7-restart-gpu-20261129-01`.
3. **The kill step** comes from `--kill-seed 20261128`, so it is random but repeatable: step 142, the same draw as
   Pradeep's CPU result. The job stops itself before the time limit (R1).
4. **What a pass proves, and no more:** on this GPU, a SIGKILL between two checkpoints loses only the steps since the
   last COMPLETE one, and the restarted run repeats them exactly. Bit equality is between run A and run B on the same
   machine, not against the CPU numbers.
5. **Follow-ups, not in this request:** the same-size restore on 2 GPUs with NCCL
   (`jobs/2026-11-29-restore-gpu.md`), and Suresh's sharded (FSDP) restore of a model with an idle expert (#945),
   which needs T33 ported to FSDP first and runs with AdamW, since Muon is refused under FSDP (#981).
