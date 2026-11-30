# eval-mini on Team 10's post-training checkpoints of dry run 2, batch 2: the RL model

Batch 2 of the post-training scoring job. Batch 1 (`2026-11-26-eval-post-training-dry-run-2-batch-1.md`) scores dry
run 2's final commit and Team 10's three SFT arms; it has the background and the full notes. This request scores
Team 10's RL model, trained after Deletion Tuning, with the same commands, on the same slot type, in the same dtype,
so that it compares with batch 1's base. Its Tier A rows are the "RL model scores" the CAP plan sheet has Team 10
waiting for (`eval_schedule.md` section 1). The queue rules cap a request at 60 minutes, so the job is two requests.

```text
Team:            09-evaluation
Owner:           Team 9 lead (rahulni). Lab rule 3 (Lab 3 briefing): no person names in the lab repo.
Lead approval:   rahulni (Team 9 lead). The GPU slot is for TSAI to approve in this PR.
Question:        Scored with the same command, slot type, dtype and item set as batch 1, how do the eval-mini scores (Tier A freeze set, Tier B diagnostics) change from dry run 2's final commit (scored in batch 1) to Team 10's RL model trained after Deletion Tuning?
Script:          teams/09-evaluation/harness_lab/run_lab_ckpt.py (on main, #376) with --scorer lm_eval_lab:team5, then teams/08-monitoring/clickhouse/load_jsonl.py. Before the kept folder: teams/10-post-training/capstone/keep_weights.py check (on main, #778).
Command:         For the one row of the table below:
                 python teams/10-post-training/capstone/keep_weights.py check --run-dir <KEEP_T7>/g10-rl-final --model-spec ./out/dryrun2-1234/model.json   (it must print "ok": true. A folder it refuses is not scored: see Stops)
                 timeout --kill-after=30 570 python teams/09-evaluation/harness_lab/run_lab_ckpt.py --run-dir <KEEP_T7>/g10-rl-final --out ./out/post-training/g10-rl-final.json --device cuda --scorer lm_eval_lab:team5 --model-config ./out/dryrun2-1234/manifest.json --derived-from dryrun2-1234 --tokenizer ./inputs/tokenizer.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --tier AB --hf-home ./inputs/hf --offline
                 timeout 30 python teams/08-monitoring/clickhouse/load_jsonl.py ./out/post-training/g10-rl-final.json --run-id g10-rl-final:step-<N>:post-training --url <ClickHouse URL>
                 This batch runs after Team 10's DT-then-RL job. --derived-from dryrun2-1234: the weights come from dry run 2, but the store run_id is the folder's own, so the run-manifest check (#827) refuses it without it (harness_lab/logs/run_manifest_check.log, cases 13 and 14). `timeout` is coreutils' (in every Debian and Ubuntu image).
Config:          teams/09-evaluation/harness_lab/eval_lab_v1.yaml; items from teams/09-evaluation/harness_code_indic/eval_mini_v0_spec.json (sha256 94de47d2…)
Inputs:          (1) <KEEP_T7>/g10-rl-final: capstone/rl_job_v1.py --keep-weights-dir (#634), from Team 10's DT-then-RL job (teams/10-post-training/jobs/2026-11-17-dt-then-rl-code.md). A Team 7 run folder with one commit of plain weights and G10_MODEL_CONFIG.json, the model config the weights were saved with. Read only, as a local or mounted path on the eval slot.
                 (2) ./out/dryrun2-1234/manifest.json and model.json: the same read-only copies as batch 1. The scorer builds the model from the manifest's config.model; keep_weights.py check compares model.json with the folder's saved config.
                 (3) ./inputs/tokenizer.json (p1536, sha256 e6b93a93…25a64b) and teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz (file sha256 e19a6cae…39b0), as batch 1.
                 (4) ./inputs/hf: the Hugging Face cache of batch 1 (#549, #707), placed in this job's folder only and deleted after the job (eval_firewall.md section 3, rule 4).
Hardware:        1 GPU  (native bf16, on the eval slot, not a training node: eval_firewall.md section 3, rule 4. The same slot type and dtype as batch 1: forgetting.py refuses rows scored in different dtypes.)
Packages:        as batch 1 (#707, #549): torch >= 2.14.1, lm_eval 0.4.13, datasets 5.1.0, tokenizers 0.23.3, safetensors, pyyaml.
Max time:        20  (Estimate about 6 minutes: one checkpoint, about 330 s with --tier AB, from batch 1's numbers (#549 on this slot, plus Team 7's export). The KAS head's scoring time on the slot is not measured. With the timeouts below the batch takes at most 10.5 minutes.)
Stops:           The scorer is stopped after 570 s (SIGTERM, then SIGKILL 30 s later) and the load after 30 s, so the row takes at most 630 s, inside Max time. Exit codes:
                 - keep_weights.py check: 0, score the folder. 1 (REFUSED): the folder is not scored or loaded, and the message goes to Team 9 and Team 10.
                 - run_lab_ckpt.py: 0, the file is written. 1, one of its checks stopped it (weights hash, run manifest, model config, export probe bits, record check). 124, it ran past 570 s and was stopped. 137, it was killed 30 s after that. On 1, 124 or 137 nothing is written (the file is written last) and the load is skipped. No retry in this run.
                 - load_jsonl.py: not 0 (124 past 30 s), the file is kept and loaded later.
                 The exit codes come back with the logs. A failed run is sent again in a new request (Run ID ending -02); after two failures it goes back to Team 9 (JOB_REQUEST.md rule 5).
Precision:       bf16
Measures:        per task: acc and acc_norm, stderr, items scored; the pooled freeze-set accuracy (guard); the scorer's time per phase; the keep_weights.py check result; the exit codes.
Expected result: at or near chance, like the base in batch 1 (dry run 1 after 1,221 steps, #549: ARC-Challenge acc_norm 23.4, HellaSwag acc_norm 29.0). Tier A's pooled freeze set inside 22.2 to 27.8 (eval_lab_v1.yaml guard floor). Base and RL model should differ only by noise (about 2 points stderr at chance), so "no forgetting seen" is the expected reading, and it shows little at this scale. A pooled Tier A below the 22.2 floor is reported at once.
Outputs:         out/post-training/g10-rl-final.json (one eval-mini v1 file, 16 records, about 19 KB), out/post-training/g10-rl-final.log and g10-rl-final.check.log. Well under 50 MB. Rows in ClickHouse eval_mini under run_id g10-rl-final:step-<N>:post-training (no ":tier-a:", so the lag alarm never counts them).
Test log:        teams/09-evaluation/harness_lab/logs/post_training_scoring_test.log, as batch 1: g10-rl-final is one of the four kept folders there (check ok, REFUSED with bias_gamma 0; run_lab_ckpt.py --tier AB exit 0, 16 records). Section 9 (29 Nov): the timeout prefixes, a refused folder skipped, and a scorer past its limit stopped with exit 124 and no file. Not covered: a GPU, bf16, the full item counts and the KAS head's time.
Run ID:          g9-eval-post-training-dry-run-2-batch-2-20261126-01  (queue_rules_v1.md R5 with g9-: the file's short name and date. It names this job; the ClickHouse label stays g10-rl-final:step-<N>:post-training.)
Devices:         1
```

## The checkpoint

| `<NAME>` | `<RUN_DIR>` | `<STEP>` | Made by |
|---|---|---|---|
| `g10-rl-final` | `<KEEP_T7>/g10-rl-final` | none (latest.json) | Team 10's DT-then-RL |

`<N>` in the run_id is the step the file's records give (`checkpoint.step`).

## Notes

- What Team 10 does with the file, and the network and firewall steps: batch 1, sections "What Team 10 does with the
  files" and "Network and firewall". The same rules apply here. Before the results come back:
  `python teams/09-evaluation/decontam/canary_scan.py out out/post-training/*.log <job logs> --lab-only` must exit 0.
- Not known yet: when TSAI runs Team 10's DT-then-RL job, where `<KEEP_T7>` is on the eval slot, and the ClickHouse
  URL (without one, skip `load_jsonl.py`; the file loads later).
