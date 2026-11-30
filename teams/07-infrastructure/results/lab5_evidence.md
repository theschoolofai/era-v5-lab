# Team 07 (Infrastructure): Lab 5 evidence list

Owner of this list: Pratik Mukherjee (pratik-2025). Due: **Wed 2 Dec 2026, 7:00 AM IST.**
Brief: TSAI's Team 7 briefing of 28 Nov (G7 group and the Capstone Lab 5 page). Split: Suresh, G7, 28 Nov 20:51.

How to read it: one row per brief item. "Merged" means on lab `main`; "open" means a PR waiting for review or a
lead OK; "pending" means no PR yet. Every row names its evidence (a PR, a log or a file), as the brief asks.
Merge status as of **29 Nov, 19:45 IST** (lab main `a296076f`). Post new PRs in G7 and this list is updated.

## Design tasks from TSAI (do first)

| # | Brief item | Owner | Evidence | Status |
|---|---|---|---|---|
| D1 | Memory budget, 25B to 150B, Adam and Muon, 4k and 8k, with and without recompute | Suresh | #944 (`docs/memory_budget_lab5.md`) | open |
| D2 | Fit more: every published way to fit a bigger model on the same node | Suresh | #944 | open |
| D3 | Dashboard feed: system metrics every 10 s into Team 8's dashboard, real run data | Max (backup Mallikarjun) | #992 (feed, sample `results/dashboard_feed/dryrun4-sys.jsonl`), #997 (panels for Team 8) | #992 and #997 draft; Team 8's answers pending (CAP, 29 Nov) |
| D4 | Resume: random-step kill, same next batch and loss, same and other world size, scalars and Muon momentum checked | Pradeep + Pratik | #899 (kill at a random step with Muon, 3 seeds; resume 2→1, 1→2, 2→4; scalar checks; peak-LR bug fixed), #945 (parameters never updated, e.g. idle experts), #955 (#899 follow-ups), #976 (#945 conditions), #1002 (any team's loader through the Checkpointer; the contract requires the same `next_batch_id()` on every rank; reshard drill request: restore on a **different** world size, 2 GPUs → 1), #1020 (job requests: 1-GPU restart with Muon, restore on the **same** world size, 2 GPUs → 2; both logs are CPU rehearsals; 1-GPU run of the kill command on lab main `1e998c5b`: PASS, SIGKILL after step 142, restored from step 125, 200/200 bit-equal, `jobs/2026-11-30-restart-gpu.log`). TSAI's 30 Nov ruling: the failure model is a whole-job restart, tested on 1 GPU; #1080 (hang: the step watchdog ends a stalled run, exit 75, and the whole job restarts; 1-GPU run PASS) | #899, #945, #955, #976 (`aace3d09`), #1002 (`f776b89c`), #1020 (`c8b875e0`) merged; #1080 merged (30 Nov); 1-GPU kill run PASS 30 Nov (`2026-11-30-restart-gpu.log`), 1-GPU hang run PASS (#1080) |
| D4 | Every growth stage gets its own kill and resume test | Pradeep | the tests take the stage config as input (#899) | waiting for TSAI to name the growth stages (asked in G7, 28 Nov) |
| D5 | Waste and cost: cost per million tokens (H100 80GB and B200, bf16, on-demand and spot, TSAI 29 Nov), restart cost, job time caps, storage streaming, CPU capacity | Smita (restart side Pradeep) | #900 (restart cost 0.117 / 0.026 node-hours, commit spacing 671 s, time-cap drill), #950 (`--signal=B:USR1@300` in `mainrun.sbatch`), #1091 (time-cap drills rerun on main after #950: 0 steps lost with the line, TIMEOUT and 2,888 lost without; `restart_cost_lab5.md` §3 updated); cost, streaming and CPU tables: no PR yet | #900, #950, #1091 merged; cost tables pending (Smita, on sample v0 until corpus-v1 ends) |
| D6 | Health: node checks (dcgmi, NCCL) and a failure test with pass criteria | Mallikarjun | #982 (`health/lab5_procedure.md`, H1–H4 and F1–F6), #1001 (failure test F1–F3 request). TSAI's 30 Nov ruling: the 8-GPU baseline and failure jobs will not run and the bandwidth floor is dropped; the failure test is a 1-GPU kill (#1020) and a 1-GPU hang (#1080, F3 marked cancelled there) | #982, #1001 merged (jobs cancelled by the ruling); #1080 merged (30 Nov); 1-GPU kill and hang runs PASS (see D4) |

## Core tasks

| # | Brief item | Owner | Evidence | Status |
|---|---|---|---|---|
| C1 | Resume guarantee: `loader_contract.py` on Team 6's loader, "data position restored after restart: yes or no" with batch hashes | Pradeep + Pratik | Team 6's #991 checked through the Checkpointer with #1002 (contract, SIGKILL + restart AdamW and Muon, restore 2→1 and 2→2: pass on CPU after Team 6's fix `d2f9b4e9`; Pradeep's comment on #991). #1006 (Team 05: Team 6's loader as `train_week2.py`'s batch source), reviewed by Team 7, both requested changes in at `6fd7aea6` (`add_skip` pass-through for rollback, `WORLD_SIZE` = 1 guard): this is what makes the "yes" hold on the main trainer, not only on the tiny model. `CheckpointProgress`, the trainer's wrapper, run through the contract on main and on #1006: fails as expected (no `next()`, no top-level `"manifest"`), comment on #949 | **yes** on CPU with synthetic shards, and on 1 GPU with the tiny model (`jobs/2026-11-30-restart-gpu.log`: same next batch ids and losses after a SIGKILL); #1006 open; `CheckpointProgress` needs the loader's `"manifest"` at the top level of its state (Team 05) |
| C2 | Storage streaming and shard listing (2^26 tokens per shard) | Smita | no PR yet; finding: the formula undercounts (17 by formula, 48 written on the 1.13B-token rehearsal) | pending |
| C3 | CPU capacity for download, dedup hashing and tokenizing | Smita | no PR yet | pending |
| C4 | Health checks and the failure test: procedure and pass criteria | Mallikarjun | #982, #1001, #1080 (as D6) | as D6 |

## Rules from the brief

| Rule | Owner | Evidence | Status |
|---|---|---|---|
| Muon (a): do not hard-code AdamW | Mallikarjun | #981 (test trainer and `restore_time.py` take `--optim muon`) | open |
| Muon (b): save and restore the Muon momentum buffers | Pradeep | #899 (restore checks Muon `buf`), #945 (idle experts without `buf`) | merged |
| Muon (c): report the optimizer's share of step time | Mallikarjun | #981 (`opt_s`, `opt_share` on every `train.step` event) | open |
| Reply within 2 hours, name the evidence owner | Pratik | G7, 28 Nov 12:03 | done |

## Main-run readiness and carry-over from Gate 4

| Item | Owner | Evidence | Status |
|---|---|---|---|
| Main-run launcher | Max | #820 | merged |
| Main-run checklist (what the main-run command must contain) | Max | #819 | draft |
| `sacct` job accounting | Max | #956 | open, ready for review |
| Reshard drill before restarting on fewer GPUs (TSAI rule, 29 Nov) | Pradeep | #1002: `jobs/2026-11-29-reshard-drill.md`, 2 GPUs → 1, tiny MoE, Muon; `check-request` and CPU rehearsal pass | lead approval pending. 8 → 4 and 8 → 7 dropped: TSAI's 30 Nov ruling runs no multi-GPU jobs. Main-run model blocked (open question 3) |
| Kill drill and pins on the main run (dry run 2 ran without the kill) | Pratik + Pradeep | #738, #756, #743, #828 merged (they name `dryrun2-1234`) | re-point to the main run ID when it is announced |

## Open questions to TSAI

1. What are the growth stages? (Mallikarjun and Pradeep, G7 28 Nov.) Each one gets its own kill and resume test.
2. The main run ID, for the pins and the drill.
3. `train_week2.py` is single-process and `mainrun.sbatch` allows one task, so the main-run model cannot reshard yet. Until it does, a failed node means the run waits. Is that the accepted plan for the main run? (Pradeep, 29 Nov.) That is why the reshard drill runs on the tiny model.
