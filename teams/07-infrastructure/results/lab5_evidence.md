# Team 07 (Infrastructure): Lab 5 evidence list

Owner of this list: pratik-2025. Due: **Wed 2 Dec 2026, 7:00 AM IST.**
Brief: TSAI's Team 7 briefing of 28 Nov (G7 group and the Capstone Lab 5 page). Split: sureshmantha, G7, 28 Nov 20:51.
Changed by TSAI's ruling of 30 Nov (G7, 8:57 AM), summarised in the next section.

How to read it: one row per brief item. "Merged" means on lab `main`; "open" means a PR waiting for review or a
lead OK; "pending" means no PR yet. Every row names its evidence (a PR, a log or a file), as the brief asks.
Merge status as of **2 Dec, 07:00 IST** (lab main `110730e9`). Post new PRs in G7 and this list is updated.
Rows D4 (hang), D5 and C1 updated 1 Dec, 17:30 IST, for merges after that (pradeep-kumar-gs).
Rows D3, D4 (hang), D4 (Muon + AdamW) and the main-run kill drill updated 2 Dec, 21:30 IST (lab main `d8b31175`), for
merges after 07:00 IST (sureshmantha). Merge times below are IST.

## TSAI's ruling, 30 Nov

| Ruling | What it means for this list | Evidence |
|---|---|---|
| The multi-GPU jobs will not run: the 8-GPU NCCL baseline (#982) and the failure test (#1001); the bandwidth floor is dropped | D6 and C4 rest on the merged procedure and pass criteria, not on job results | #982, #1001 merged |
| On any failure, the whole job restarts from the last good checkpoint | No partial restart; the restart path is the one #899 and #1020 test | #899, #1020 |
| Test 1, 1 GPU: kill at a random step and resume (same next batch, same loss, no lost or repeated steps) | Covered by #1020's restart request: `jobs/2026-11-29-restart-gpu.md`, 1 GPU, 30 min, Muon. CPU rehearsal PASS (kill after step 142, restored from step 125, 200/200 steps bit-equal, `check-out` PASS). **GPU PASS** on a free GPU (TSAI, G7 30 Nov 17:37: student GPU proofs run on free GPUs), lab main `1e998c5b`, torch 2.14.1+cu130: SIGKILL after step 142, restarted from COMPLETE checkpoint step 125, steps 1-200 `loss_ntp` and `loss_mtp` bit-equal, data ids equal, 17 steps redone, 1 restart, `check-out` PASS, 31.3 s; PASS line and `result.json` on #1020. Second 1-GPU run on a free GPU, same code, command and kill seed, so a repeat of the first run and not new evidence; committed as `jobs/2026-11-30-restart-gpu.log` (pradeep-kumar-gs, #1121): same numbers, 27.6 s | #1020 merged; **GPU PASS** (1 run, plus 1 repeat with the same seed) |
| Test 2, 1 GPU: a hang caught by the watchdog | `jobs/2026-11-30-hang-watchdog-gpu.log` (GPU rerun; on main in #1080's merge commit `ab97933d`): `restart_test.py --hang`, 1 GPU, Muon, torch 2.14.1+cu130: hang after step 60, watchdog exit 75 after 20.0 s with no step (cause `hang_watchdog`), restarted from COMPLETE checkpoint step 50, steps 1-200 bit-equal, data ids equal, `check-out` PASS. CPU rehearsal: `jobs/2026-11-30-hang-watchdog-cpu.log` | #1080 merged; **GPU PASS** |
| Both as short 1-GPU job requests with PASS lines in the PR, by Tue 1 Dec midnight IST | Both done: GPU PASS lines on #1020 and #1080 | #1020, #1080 |
| No longer needed | #1020's 2-GPU restore request (2 GPUs → 2) and the FSDP idle-expert case. TSAI: "A 2-GPU case is not needed: any failure restarts the whole job, so the 1-GPU test covers it" | G7, 30 Nov 17:37 (TSAI) |

## Design tasks from TSAI (do first)

| # | Brief item | Owner | Evidence | Status |
|---|---|---|---|---|
| D1 | Memory budget, 25B to 150B, Adam and Muon, 4k and 8k, with and without recompute | sureshmantha | #944 (`docs/memory_budget_lab5.md`) | merged |
| D2 | Fit more: every published way to fit a bigger model on the same node | sureshmantha | #944 | merged |
| D3 | Dashboard feed: system metrics every 10 s into Team 8's dashboard, real run data | uz9ai (backup millermuttu) | #992 (feed, sample `results/dashboard_feed/dryrun4-sys.jsonl`), #997 (Grafana panels for Team 8, `teams/08-monitoring/grafana/private_v1.json`) | #997 merged (1 Dec; follow-up #1155 merged); #992 merged 2 Dec, 07:44 (`5e9dc6c0`). Not needed for the brief: #1235 (start the sampler from `mainrun.sbatch`, open) and #1177 (H-25 staleness alert, draft) |
| D4 | Resume: random-step kill, same next batch and loss, same and other world size, scalars and Muon momentum checked | pradeep-kumar-gs + pratik-2025 | #899 (kill at a random step with Muon, 3 seeds; resume 2→1, 1→2, 2→4; scalar checks; peak-LR bug fixed), #945 (parameters never updated, e.g. idle experts), #955 (#899 follow-ups), #976 (#945 conditions), #1002 (any team's loader through the Checkpointer; reshard drill request 2 GPUs → 1), #1020 (1-GPU restart request = TSAI's test 1), #1160 (three Checkpointer fixes from Team 7's review of Team 10's SFT restore: an earlier failed upload is reported, a torch KeyError on optimizer load exits 78 instead of retrying, "no usable checkpoint" names the last cause; T40–T42). Another team on the same path: Team 10's SFT trainer restarts through the Checkpointer, 1-GPU kill/resume PASS (#1151) | all merged; #1020 GPU PASS (free GPU, 30 Nov) |
| D4 | Hang caught by the watchdog (TSAI, 30 Nov) | pradeep-kumar-gs (GPU run millermuttu) | #1080 (as above, merged); follow-up from sureshmantha's review: `supervisor.py` holds with exit 78 after 3 `hang_watchdog` exits in a row with no new commit (millermuttu, #1107); outside heartbeat, TSAI on #1080: the supervisor SIGKILLs a trainer whose heartbeat file is stale and counts it as a hang, catching hangs the watchdog cannot see (#1161); from sureshmantha's review of #1161: the whole process tree is killed (torchrun workers too) and the run holds (78) if one survives, a stop deadline after SIGTERM, one heartbeat file per rank (#1188); 1-GPU SIGSTOP run: heartbeat SIGKILL after 10 s, restarted from step 50, 200 of 200 steps bit-equal, `check-out` PASS (`jobs/2026-12-02-heartbeat-sigstop-gpu.log`, #1211; a single process, so the torchrun tree kill is tested on CPU only, #1188) | #1080 merged; GPU PASS; #1107 merged (30 Nov); #1161 merged (1 Dec); #1188 merged 2 Dec, 00:04 (`83acb368`); #1211 merged 2 Dec, 19:46 (`9b25ed41`), GPU PASS |
| D4 | Muon + AdamW resume evidence | murthyap63-a11y | #1073 (`results/muon_adamw_resume_evidence.json`, runbook notes); overlaps #899 (Muon and hybrid Muon/AdamW, T32) and #1020 | open, changes requested by sureshmantha; not needed for the brief: Muon + AdamW resume is covered by #899 (T32) and #1020 (GPU PASS, Muon) |
| D4 | Every growth stage gets its own kill and resume test | pradeep-kumar-gs | the tests take the stage config as input (#899) | waiting for TSAI to name the growth stages (open question 1) |
| D5 | Waste and cost: cost per million tokens (H100 80GB and B200, bf16, on-demand and spot, TSAI 29 Nov), restart cost, job time caps, storage streaming, CPU capacity | smitasasindran (restart side pradeep-kumar-gs) | #900 (restart cost 0.117 / 0.026 node-hours, commit spacing 671 s, time-cap drill), #950 (`--signal=B:USR1@300` in `mainrun.sbatch`), #1091 (time-cap drills rerun on main after #950: 0 steps lost with the line, TIMEOUT and 2,888 lost without; `restart_cost_lab5.md` §3 updated), #1145 (TSAI's #1091 points: why the two arms use 11 and 7 min caps; one `--nodes` in the drill), #1162 (TSAI on #1091: `signal_lead.py` checks that the largest checkpoint's save fits in 70% of the `--signal` lead), #1050 (`docs/data_capacity_lab5.md`): cost per million real tokens, dry run 2 shape (176M parameters, 1 GPU, not the production model), on-demand / spot: H100 80GB $0.60 / $0.38, B200 $1.36 / $0.71; restart cost per 8-GPU node, unplanned / planned: H100 $3.55 / $0.79, B200 $7.99 / $1.78 (on-demand); GPU price per 8-GPU node-hour, on-demand / spot: H100 80GB $30.32 / $19.04, B200 $68.32 / $35.68 (TSAI's per-node rule) | #900, #950, #1091, #1145, #1162 merged; #1050 merged as `a27e51a5` (1 Dec) |
| D6 | Health: node checks (dcgmi, NCCL) and a failure test with pass criteria | millermuttu | #982 (`health/lab5_procedure.md`, H1–H4 and F1–F6), #1001 (failure test F1–F3) | merged; the jobs will not run and the bandwidth floor is dropped (ruling, 30 Nov) |

## Core tasks

| # | Brief item | Owner | Evidence | Status |
|---|---|---|---|---|
| C1 | Resume guarantee: `loader_contract.py` on Team 6's loader, "data position restored after restart: yes or no" with batch hashes | pradeep-kumar-gs + pratik-2025 | Team 6's loader checked through the Checkpointer with #1002 (contract, SIGKILL + restart AdamW and Muon, restore 2→1 and 2→2: pass on CPU after Team 6's fix in #991, merged as `f9a9a31d`). #949 (Team 6's loader contract tests) merged. #1006 (Team 05: Team 6's loader as `train_week2.py`'s batch source; `add_skip` pass-through, `WORLD_SIZE` = 1 guard, a skip on the old batch stream exits 78). `CheckpointProgress`, the trainer's wrapper, run through the contract on main and on #1006: fails as expected (no `next()`, no top-level `"manifest"`), comment on #949 | **yes** on CPU with synthetic shards, and on 1 GPU with the tiny model's seeded stream (#1020, free GPU); #1006 merged (30 Nov, 22:51 IST); `CheckpointProgress` needs the loader's `"manifest"` at the top level of its state (Team 05) |
| C2 | Storage streaming and shard listing (2^26 tokens per shard) | smitasasindran | #1050, measured on corpus-v1: the formula undercounts, 55 shards by formula against 103 written (validation alone 1 against 33); 13.6 GiB of token payload. Full supply: at least 105,513 shards, 28.3 TB of token payload only (no index, docs parquet or working text) | #1050 merged as `a27e51a5` (1 Dec) |
| C3 | CPU capacity for download, dedup hashing and tokenizing | smitasasindran | #1050: corpus-v1 took 6.8 h, the shard stage 3.6 h of it with one writer. Full supply: 89,598 core-hours, a linear estimate at corpus-v1's rates; 54% of it is MinHash, which does not fit one machine's memory at full supply as built, so it is not a schedule; 40,992 core-hours without MinHash. Download 11.37 TB stored, sized datasets only (74% of tokens) | #1050 merged as `a27e51a5` (1 Dec) |
| C4 | Health checks and the failure test: procedure and pass criteria | millermuttu | #982, #1001 (as D6) | merged; jobs will not run (ruling) |

## Rules from the brief

| Rule | Owner | Evidence | Status |
|---|---|---|---|
| Muon (a): do not hard-code AdamW | millermuttu | #981 (test trainer and `restore_time.py` take `--optim muon`) | merged |
| Muon (b): save and restore the Muon momentum buffers | pradeep-kumar-gs | #899 (restore checks Muon `buf`), #945 (idle experts without `buf`) | merged |
| Muon (c): report the optimizer's share of step time | millermuttu | #981 (`opt_s`, `opt_share` on every `train.step` event) | merged |
| Reply within 2 hours, name the evidence owner | pratik-2025 | G7, 28 Nov 12:03 | done |

## Main-run readiness and carry-over from Gate 4

| Item | Owner | Evidence | Status |
|---|---|---|---|
| Main-run launcher | uz9ai | #820 | merged |
| Main-run checklist (what the main-run command must contain) | uz9ai | #819 (`docs/mainrun_command_checklist.md`, updated 30 Nov) | draft |
| `sacct` job accounting | uz9ai | #956 | merged |
| Reshard drill before restarting on fewer GPUs (TSAI rule, 29 Nov) | pradeep-kumar-gs | #1002: `jobs/2026-11-29-reshard-drill.md`, 2 GPUs → 1, tiny MoE, Muon; `check-request` and CPU rehearsal pass | merged; likely not needed: TSAI, 30 Nov 17:37, "any failure restarts the whole job"; confirmed by pradeep-kumar-gs: no reshard run needed while that rule holds |
| Kill drill and pins on the main run (dry run 2 ran without the kill) | smitasasindran (handed over by pratik-2025, G7 30 Nov) | #738, #756, #743, #828 merged (they name `dryrun2-1234`; `check_drill.py` in #828 runs the checks); #1134: one job request re-pointing them to the main run, for both launch paths (Slurm requeue, or a restart by hand on the shared GPU box), lead-approved 2 Dec; and a rehearsal of its exact commands on `train_week2.py` (one GPU, smoke mode, restart by hand, 1 Dec): restore at the step `latest.json` named (23), redone steps 24 to 34 bit-equal with the same token and byte counts, pins [0, 23] both under `"protected"` (`jobs/mainrun_drill_rehearsal/test-log.md`, `evidence/check_drill.txt`) | #1134 merged 2 Dec, 15:49 (`26bf1d76`): request and rehearsal done. The kill on the main run waits for the main run to start and for TSAI's run ID and go-ahead (open questions 2 and 4) |

## Open questions to TSAI

1. What are the growth stages? (millermuttu and pradeep-kumar-gs, G7 28 Nov.) Each one gets its own kill and resume test.
2. The main run ID, for the pins and the drill.
3. `train_week2.py` is single-process and `mainrun.sbatch` allows one task, so the main-run model cannot reshard yet. Until it does, a failed node means the run waits. Is that the accepted plan for the main run? (pradeep-kumar-gs, 29 Nov.) That is why the reshard drill runs on the tiny model.
4. After the 30 Nov ruling and the two 1-GPU passes (#1020, #1080), do you still want a deliberate kill on the main run, and does the main run use Slurm (`mainrun.sbatch`) or `queue_runner.sh`? (smitasasindran and sureshmantha on #1134, 1 Dec.)
