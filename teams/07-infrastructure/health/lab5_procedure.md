# Health checks and failure test: procedure and pass criteria (Lab 5, core 4 + design 6)

Owner: Mallikarjun sajjan (millermuttu). Brief: Capstone Lab 5, 28 Nov 2026: "Health checks (dcgmi, NCCL) and the
failure test: write the procedure and the pass criteria." Assumption from the brief: **1 node × 8 GPUs, 80 GB each**.

How the checks work is in [README.md](README.md); the reasons are in [ADR 0003](../adr/0003-node-health-checks.md).
This page says only **what to run, in what order, and what counts as a pass**. Every step leaves a file; the file is
the evidence.

> **In simple words.** Before the run, we prove the node is healthy and measure how fast its GPUs talk to each other.
> Then we break it on purpose (a failed GPU check, a stuck GPU, a frozen rank, a wrong sum, a slow network) and check
> that each break is caught, the run saves, nothing is lost, and the run comes back from the right step.

---

## 0. What changes with one node

The Docker drills (week 1, [sim_results.md](../support/docs/sim_results.md)) had a hot spare: a drained node's job moved
to another node. **With 1 node × 8 GPUs there is no spare.** A failed check makes the job save and exit 75 first, in
every case. What happens next is TSAI's rule (TSAI, lab chat 29 Nov):

**Restart on fewer GPUs only when both conditions hold. Otherwise wait for the node.**

1. **The reshard drill has already passed on our model**: a restore from N ranks to fewer, in the style of
   `test_t38_muon_reshard_to_1` (#981) and `test_t2_reshard_to_1`, on the main-run model. **Without a passed drill,
   wait for the node**, whatever the GPU count.
2. **A smaller GPU count keeps the same global batch**, with more gradient accumulation per step, never a smaller
   batch. For example 8 → 4 GPUs with twice the accumulation. If no count does (for example 7 GPUs, when the global
   batch does not divide by 7), wait for the node.

Waiting means the run stops **cleanly** (saved, held, no crash loop) and resumes **exactly** after the repair. That is
what the failure test checks (F1, F3). **Today the reshard drill has not passed on our model, so the rule is: wait.**

---

## 1. Health checks (dcgmi, NCCL)

Run from `teams/07-infrastructure` on the 8-GPU node. `V5_EXPECT_GPUS=8` (the default in `thresholds.yaml`).

| # | When | Command | Pass criteria | Evidence |
|---|---|---|---|---|
| H1 | before every job | `python health/health_check.py --mode prolog --report-only --out h1.json` | verdict `pass`; `gpu_inventory` sees **8** GPUs; `ecc_uncorrectable` 0 on every GPU; `xid` no new fatal or restart code; `nvlink` every link active; **`dcgm_diag` (level 1) `pass`, not `skipped`**; `runtime_seconds` ≤ 30 | `h1.json` |
| H2 | once, on a known-good node (the baseline) | `bash jobs/health_baseline/run.sh --gpus 8 --run-id g7-health-baseline-8gpu-20261128-01` (job [2026-11-28-health-baseline-8gpu.md](../jobs/2026-11-28-health-baseline-8gpu.md)) | 5 of 5 runs verdict `pass`; all four collectives (all-reduce, reduce-scatter, all-gather, all-to-all) `pass` with `max_error` 0 on **NCCL, world size 8**; `dcgm_diag` (level 2) `pass`; busbw spread over the 5 runs ≤ 10% for messages ≥ 64 MB; each full run ≤ 15 min | `out/g7-health-baseline-8gpu-20261128-01/logs/baseline_summary.json`, `logs/results_check.txt`, `result.json` |
| H3 | after H2 | copy the medians from `baseline_summary.json` into `thresholds.yaml` as `baseline_busbw_gbps: {8: {op: {bytes: median}}}`, then `python health/health_check.py --mode full --report-only --out h3.json` | verdict `pass`; no collective detail says `busbw floor off` (the floor is on for all four ops at world size 8) | `h3.json`, the `thresholds.yaml` diff |
| H4 | while training | `python health/health_check.py --mode periodic --report-only --out h4.json`, every 30 s during a training job | verdict `pass`; `dcgm_health` `pass` (never `dcgm_diag`: it loads busy GPUs); `runtime_seconds` ≤ 30; step time with the check running ≤ 1.01 × step time without it | `h4.json`, the two step-time medians |

Rules that hold in every row:

- **A missing tool is never a pass.** If `nvidia-smi` is missing, the verdict is `warn`. **On a GPU node a missing
  `dcgmi` is a `fail`** of `dcgm_diag` (prolog, full) or `dcgm_health` (periodic), so the node is not admitted
  (TSAI, lab chat 29 Nov). On a CPU node it is `skipped`. TSAI confirms that the node image has DCGM before the main run.
- **A CPU (gloo) collective says nothing about the GPUs.** H2 and H3 pass only on `backend: nccl`.
- The busbw floor is **0.9 × the baseline median** for the same op, message size and world size
  (`busbw_floor_ratio`). A 2-GPU or 1-GPU baseline is never used for 8 GPUs.
- **Once the 8-GPU baseline exists (after H2), `busbw floor off` in a collective's detail counts as a fail**, in H3
  and in every later full check at world size 8: it means the floor was not applied, so the speed was never checked.
  Before H2 it is expected, and only H2 itself may show it.

---

## 2. Failure test

Each case injects one fault on purpose. F1 to F3 run as **one job**, `jobs/failure_test/failure_test.py`
(request [2026-11-29-failure-test.md](../jobs/2026-11-29-failure-test.md)). It trains the test trainer
(`support/simulation/trainer/train.py`) on all 8 GPUs, first once with no fault (the reference losses), then once per
case. The job plays Slurm's part: it runs the periodic check with `--report-only` and sends SIGUSR1 itself, so it
never drains the node it runs on. No case needs a real fault, and nothing in them can damage the GPUs.

| # | Fault | How to inject | Pass criteria | Evidence |
|---|---|---|---|---|
| F1 | a GPU check fails during training (drain path) | while training, `echo drill > $V5_HEALTH_STATE/force_fail`; the periodic check runs every 30 s, and on `fail` the job sends SIGUSR1 to the trainer ranks (Slurm's part) | (a) the check reports `fail`, reason `drill_force_fail`, within **60 s** of the file (30 s interval + ≤ 30 s check); (b) the trainer saves and exits **75**; (c) that checkpoint is committed (`checkpoint.committed` event, MANIFEST written); (d) **0 steps lost**: committed step = last step reached; (e) the run is held: the check still says `fail` while the file exists, so nothing restarts it; (f) after `rm force_fail` (the repair), `restore.done` has step = the committed step, and the restore checks pass (state digest, probe loss bits, next-batch hash, frozen fingerprints) | `health.report` and `train.*` / `checkpoint.*` / `restore.*` events, exit code |
| F2 | one GPU stops inside a collective (NCCL timeout) | `torchrun --nproc_per_node=8 support/kaggle/nccl_timeout_test.py --timeout-s 60 --out f2.json` (rank 1 sleeps instead of joining the all-reduce) | rank 0 raises an error within **timeout + 60 s**; **at least one flight-recorder file** exists, written to the run's trace folder (`TORCH_NCCL_DEBUG_INFO_TEMP_FILE`, runbook §11.1), **not** `/tmp`; `torchfrtrace <folder> -p rank_ --allow-incomplete-ranks` names rank 1 as the rank that did not join | `f2.json`, the trace files, the `torchfrtrace` output |
| F3 | **Cancelled by TSAI's 30 Nov ruling** (no 8-GPU failure job). Replaced by the 1-GPU hang test, `restart_test.py --hang` (#1080). Original case: a rank freezes with no NCCL error (hang) | train with `--watchdog-s 120`; after the first checkpoint, `kill -STOP <pid of rank 3>` | every other rank stops within **120 + 60 s**; the watchdog dumps all Python stacks and exits **75** (cause `hang_watchdog`); the restart restores the last committed step; lost steps ≤ the steps since that checkpoint | watchdog log with the stack dump, `restore.done` |
| F4 | a collective returns a wrong value | `V5_COLL_CORRUPT=all_to_all torchrun --nproc_per_node=8 health/allreduce_test.py --max-mb 64 --out f4.json` | `nccl_all_to_all` `fail` ("wrong values"), the other three `pass`; exit non-zero | `f4.json` |
| F5 | the network is slow (busbw below the floor) | copy `thresholds.yaml`, set every baseline value in it to **2 ×** the H2 median, and run `health_check.py --mode full --report-only --thresholds <copy>` | all four collectives `fail` with `busbw below 0.9 x baseline`; verdict `fail`; exit 4. With the real `thresholds.yaml` (H3) the same node passes | the two reports |
| F6 | broken GPU hardware (ECC, Xid) | `health_check.py --mode periodic --report-only --nvidia-smi-fixture support/tests/fixtures/health/nvidia_smi_bad.csv --kernel-log support/tests/fixtures/health/kernel_xid.log` | `ecc_uncorrectable` `fail` on the planted GPU; Xid 79 `fail`, Xid 94 `warn` (first time on that GPU), Xid 13 `warn`, the unknown code 157 `warn` (never ignored); the same kernel log run again **does not** fail the node a second time | the two reports |

F4 to F6 also run in CI on CPU (`support/tests/test_health.py`). On the 8-GPU node they show that the real
`nvidia-smi`, `dcgmi` and NCCL paths behave the same.

### The whole test passes when

1. H1 to H4 pass, with `dcgm_diag` and `dcgm_health` actually run (not `skipped`).
2. F1 to F6 each meet every criterion in their row.
3. In F1 and F3 the resumed run restores the committed step, and its loss at that step matches a run with no fault,
   as raw bits (the same check as `test_t1_bit_equal_resume`).
4. Every row has its evidence file, linked from the job's `.md` in `jobs/`.

A single miss fails the test. It is reported as a finding with its evidence, never as a softer pass.

---

## 3. Order and time on the node

| Step | Cases | Time |
|---|---|---|
| 1 | H1, H2 (baseline job) | ≈ 15–45 min |
| 2 | fill `thresholds.yaml`, H3 | ≈ 15 min |
| 3 | F4, F5, F6 (no training) | ≈ 10 min |
| 4 | H4, F1, F2, F3 (with training) | ≈ 30 min |

About 2 GPU-hours on one 8-GPU node. H2 is sent first as its own job because H3 and F5 need its numbers.

---

## 4. Status today (28 Nov)

| Item | Status |
|---|---|
| health checks (`health_check.py`, three modes, dcgmi, four collectives, Xid, ECC, NVLink) | built; CPU tests pass |
| busbw floor read from `thresholds.yaml` | built in this PR (nothing read the baseline before); test `test_busbw_below_floor_fails_and_no_baseline_says_so` |
| H2 baseline on 8 GPUs | job spec written, **not run**. Earlier baselines ran on 1 GPU (no collectives) |
| F1, F3 | passed in Docker Slurm with a spare (detect 26 s, MTTR 88 s, 0 steps lost; hang MTTR 88 s). `failure_test.py` on CPU, 2 ranks: both PASS (F1 0 steps lost, F3 watchdog at 20 s; 600 of 600 steps bit-equal). **Not run on GPUs** |
| F2 | script ready (`support/kaggle/nccl_timeout_test.py`), **not run on GPUs**; its first real run is the failure test job on the node; the trace folder is not set in `mainrun.sbatch` yet (runbook §14) |
| F4, F5, F6 | pass on CPU in CI; not run on the GPU node |
| a single job script for F1 to F3 on the 8-GPU node | `jobs/failure_test/failure_test.py`, request `jobs/2026-11-29-failure-test.md` (pending approval) |

---

## 5. Questions for TSAI

1. **One node, no spare.** *Answered (TSAI, lab chat 29 Nov):* restart on the remaining GPUs with the same global batch (more
   gradient accumulation), and only after a reshard drill has passed on our model. Without a passed drill, or if the
   global batch would change, wait for the node. See §0.
2. **`dcgmi` on the lab node.** *Answered (TSAI, lab chat 29 Nov):* a missing `dcgmi` is a `fail` in the production node check,
   not `skipped`. Done in `health_check.py` (test `test_missing_dcgmi_fails_on_gpu_node_only`); the Docker test's GPU
   nodes get a fake `dcgmi`. TSAI confirms that the node image has DCGM before the main run.
3. **Periodic check cost.** Is ≤ 1% of step time the right limit for H4? *Open.*
