# eval-mini on Team 10's post-training checkpoints of dry run 2, batch 1: the base and the three SFT arms

`eval_schedule.md` section 14, item 7: "Which SFT and RL checkpoints come to Team 9, and when". Team 10's lead answered
in the CAP G group (23 Nov): Team 10 starts from dry run 2's final commit and keeps three SFT arms (Full FT, LoRA,
Deletion Tuning) and the RL model after DT as Team 7 run folders for Team 9's reader. The CAP plan sheet has Team 10
waiting for "RL model scores" from Team 9 by 27 Nov (`eval_schedule.md` section 1). For the forgetting check
(`eval_schedule.md` section 8), TSAI confirmed in the 10 Post-training group (21 Nov): "Team 9 scores ARC/HellaSwag on
base + after-SFT, you run held-out bpb only." Team 10's `sft/tests/forgetting.py` compares two reports only if they
used the same metric, item count and few-shot count, so all five checkpoints are scored with one command, on one slot
type, in one dtype. The queue rules cap a request at 60 minutes, so this is two requests: this one (the base and the
three SFT arms) and batch 2 (the RL model, `2026-11-26-eval-post-training-dry-run-2-batch-2.md`), with the same
commands.

```text
Team:            09-evaluation
Owner:           Team 9 lead (rahulni). Lab rule 3 (Lab 3 briefing): no person names in the lab repo.
Lead approval:   rahulni (Team 9 lead). The GPU slot is for TSAI to approve in this PR.
Question:        Scored with one command, slot, dtype and item set, how do the eval-mini scores (Tier A freeze set, Tier B diagnostics) change from dry run 2's final commit to each of Team 10's three SFT arms (Full FT, LoRA, Deletion Tuning), so that Team 10's forgetting.py can compare base and after?
Script:          teams/09-evaluation/harness_lab/run_lab_ckpt.py (on main, #376; the store path and lm_eval_lab:team5 used by #549 and #707) with --scorer lm_eval_lab:team5, then teams/08-monitoring/clickhouse/load_jsonl.py. Before each kept folder: teams/10-post-training/capstone/keep_weights.py check (on main, #778).
Command:         For each row of the table below (<NAME>, <RUN_DIR>, <STEP>), in order:
                 python teams/10-post-training/capstone/keep_weights.py check --run-dir <RUN_DIR> --model-spec ./out/dryrun2-1234/model.json   (kept folders only; it must print "ok": true. A folder it refuses is not scored: see Stops)
                 timeout --kill-after=30 570 python teams/09-evaluation/harness_lab/run_lab_ckpt.py --run-dir <RUN_DIR> <STEP> --out ./out/post-training/<NAME>.json --device cuda --scorer lm_eval_lab:team5 --model-config ./out/dryrun2-1234/manifest.json --tokenizer ./inputs/tokenizer.json --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --tier AB --hf-home ./inputs/hf --offline
                 timeout 30 python teams/08-monitoring/clickhouse/load_jsonl.py ./out/post-training/<NAME>.json --run-id <NAME>:step-<N>:post-training --url <ClickHouse URL>
                 --tier AB scores Tier A and Tier B in one process, after one export. This batch runs as soon as Team 10's SFT comparison job is done. `timeout` is coreutils' (in every Debian and Ubuntu image).
                 For the three Team 10 rows (g10-dr2-full, g10-dr2-lora, g10-dr2-dt), add --derived-from dryrun2-1234 after --model-config. Not for the base row. Their weights come from dry run 2, but their store run_id is their own, so the run-manifest check (#827) refuses them without it (harness_lab/logs/run_manifest_check.log, cases 13 and 14).
Config:          teams/09-evaluation/harness_lab/eval_lab_v1.yaml; items from teams/09-evaluation/harness_code_indic/eval_mini_v0_spec.json (sha256 94de47d2…)
Inputs:          (1) <BASE_RUN_DIR>: dry run 2's Team 7 store folder, /shared/ckpt/dryrun2-1234 (#720; the same folder as #707), read only. The commit is the one Team 10 starts from: summary.json "steps": 1,221 (dry run 2 completed; run record #869).
                 (2) <KEEP_T7>/g10-dr2-full, g10-dr2-lora, g10-dr2-dt: Team 10's SFT comparison job (teams/10-post-training/jobs/2026-11-26-g10-dryrun2-dt-vs-fft.md, --keep-weights-dir keep_t7/ --keep-weights-arms full,lora,dt). Each is a Team 7 run folder with one commit of plain weights (LoRA merged and DT baked first: keep_weights.save_run_folder refuses adapter or mask keys) and G10_MODEL_CONFIG.json, the model config the weights were saved with. Read only, as a local or mounted path on the eval slot: the reader reads latest.json and commits.jsonl from disk.
                 (3) ./out/dryrun2-1234/manifest.json and summary.json: dry run 2's own files, read-only copies as for #707. The scorer builds every model from this manifest's config.model; Team 10 builds its arms from the same run, and keep_weights.py check refuses a folder whose saved config differs (head_mode, moe settings including bias_gamma, vocab_size, n_layer, n_embd, ke_max_pos). ./out/dryrun2-1234/model.json is that manifest's config.model as its own JSON. The model is dry run 2's, with the head its manifest names: #787, "dryrun2.yaml on main sets model.head_mode: kas_v2 (#717)".
                 (4) ./inputs/tokenizer.json, the frozen p1536 (sha256 e6b93a93…25a64b), and teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz (file sha256 e19a6cae…39b0), as #707.
                 (5) ./inputs/hf: the Hugging Face cache of #549 (datasets and revisions in #707), placed in this job's folder only and deleted after the job (eval_firewall.md section 3, rule 4).
Hardware:        1 GPU  (native bf16, on the eval slot, not a training node: eval_firewall.md section 3, rule 4. One model loaded at a time. Batch 2 runs on the same slot type in the same dtype: forgetting.py refuses rows scored in different dtypes.)
Packages:        as #707 (#549): torch >= 2.14.1, lm_eval 0.4.13, datasets 5.1.0, tokenizers 0.23.3, safetensors, pyyaml.
Max time:        45  (Estimate about 22 minutes. Per checkpoint, from #549 on this slot (bf16): Tier A 168.8 s, Tier B 112.3 s; Team 7's export adds 38.5 to 46.8 s (T4, #707). With --tier AB that is about 330 s per checkpoint, 4 checkpoints. Those times are for the dense head; the KAS head's scoring time on the slot is not measured, so the limit leaves about twice the estimate. With the timeouts below the batch takes at most 42 minutes.)
Stops:           Per checkpoint, the scorer is stopped after 570 s (SIGTERM, then SIGKILL 30 s later) and the load after 30 s. One row takes at most 630 s, so the 4 rows take at most 42 minutes, inside Max time. Exit codes, per row:
                 - keep_weights.py check: 0, score the folder. 1 (REFUSED): the folder is not scored or loaded, the message goes to Team 9 and Team 10, and the next row runs.
                 - run_lab_ckpt.py: 0, the file is written. 1, one of its checks stopped it (weights hash, run manifest, model config, export probe bits, record check). 124, it ran past 570 s and was stopped. 137, it was killed 30 s after that. On 1, 124 or 137 nothing is written (the file is written last), the load is skipped, and the next row runs. No retry in this run.
                 - load_jsonl.py: not 0 (124 past 30 s), the file is kept and loaded later.
                 Each row's exit codes come back with the logs. A row that failed is sent again in a new request (Run ID ending -02); after two failures it goes back to Team 9 (JOB_REQUEST.md rule 5). If the base row fails, the three arms are still scored: their Tier A rows stand, and the forgetting comparison waits for the base.
Precision:       bf16
Measures:        per checkpoint and task: acc and acc_norm, stderr, items scored; the pooled freeze-set accuracy (guard); the scorer's time per phase. Per kept folder: the keep_weights.py check result. Per row: the exit codes.
Expected result: all four at or near chance, as dry run 1 after 1,221 steps (#549: ARC-Challenge acc_norm 23.4, HellaSwag acc_norm 29.0, every task at or near chance). Tier A's pooled freeze set inside 22.2 to 27.8 (eval_lab_v1.yaml guard floor; eval_schedule.md section 7). Before and after should differ only by noise: at chance, an ARC-Challenge or HellaSwag score has a stderr of about 2 points at 500 or 400 items. So "no forgetting seen" is the expected reading at this scale, and it shows little: a model at chance has nothing to lose. A pooled Tier A below the 22.2 floor is reported at once.
Outputs:         out/post-training/<NAME>.json: one eval-mini v1 file per checkpoint (16 records: 5 Tier A, 11 Tier B; about 19 KB), and each command's output as out/post-training/<NAME>.log (and <NAME>.check.log for the check). Well under 50 MB. Rows in ClickHouse eval_mini under run_id <NAME>:step-<N>:post-training. The label has no ":tier-a:", so the lag alarm (teams/08-monitoring/alarms/eval_lag.py), which follows Tier A rows of training runs, never counts them.
Test log:        (1) teams/09-evaluation/harness_lab/logs/post_training_scoring_test.log (26 Nov, laptop CPU, main 821c82ad). Dry run 2's arm (dryrun2.yaml: KAS V2 head, bias_gamma 0.001; 2 layers instead of 8 for CPU) as a Team 7 store under run id dryrun2-1234 (harness_lab/tests/make_lab_store.py), and four kept folders, g10-dr2-full, -lora, -dt and g10-rl-final, written by Team 10's own keep_weights.save_run_folder. These commands with --device cpu --limit 2:
                 - keep_weights.py check: ok on all 4 folders. REFUSED with bias_gamma 0, and with the map in a manifest's shape ({"config": {"model": ...}}, read as head_mode dense_untied).
                 - run_lab_ckpt.py --tier AB: exit 0 on all 5, 16 records each, "probe loss bits equal the saved ones" at export, and model_revision equal to the MANIFEST.json sha256 that Team 10's save reports. This is the first lm-eval scoring of a KAS-head model and the first --tier AB run.
                 - Section 9 (29 Nov): the timeout prefixes. A refused folder is skipped and the next row is scored (exit 1, then 0); a scorer past its limit is stopped with exit 124 and writes no file.
                 - One online run filled ./inputs/hf at the same 6 dataset revisions as #707.
                 - Canary scan 0 hits and fingerprint check (v2) 0 flagged, on the outputs and the logs.
                 - Team 10's watcher_rows_to_report.py on these files: refused as written (two metrics per task), converted with only the primary rows, and forgetting.py read the result.
                 - Existing tests pass: harness_lab 75 passed, 1 skipped (POSIX only); Team 10's converter and forgetting.py tests 92 passed.
                 Not covered: a GPU, bf16, the full item counts and the KAS head's time.
                 (2) Team 10's capstone/test_keep_weights_real_model.py: LoRA merged and DT baked, saved with keep_weights, exported with Team 7's export_safetensors, and loaded strictly into a fresh model.
                 (3) On main: logs/watcher_gpu_test.log (the store path on a T4) and logs/watcher_dry_run_2_rehearsal.log (#707).
Run ID:          g9-eval-post-training-dry-run-2-batch-1-20261126-01  (queue_rules_v1.md R5 with g9-: the file's short name and date. It names this job; the ClickHouse labels stay <NAME>:step-<N>:post-training.)
Devices:         1
```

## The four checkpoints

| `<NAME>` | `<RUN_DIR>` | `<STEP>` | Made by |
|---|---|---|---|
| `dryrun2-1234` | `<BASE_RUN_DIR>` | `--step <summary.json steps>` | Team 5's dry run 2 (#720) |
| `g10-dr2-full` | `<KEEP_T7>/g10-dr2-full` | none (latest.json) | Team 10's SFT comparison |
| `g10-dr2-lora` | `<KEEP_T7>/g10-dr2-lora` | none | Team 10's SFT comparison |
| `g10-dr2-dt` | `<KEEP_T7>/g10-dr2-dt` | none | Team 10's SFT comparison |

`<N>` in the run_id is the step the file's records give (`checkpoint.step`). The base is scored here, not taken from
#707: #707's Tier B scores every 10th commit, which may be none in dry run 2 (9 commits, #869), and its Tier C
covers only the pinned steps. Team 10's `forgetting.py` needs base and after scored the same way. Batch 2's RL model
is compared with this base.

## What Team 10 does with the files

- `capstone/watcher_rows_to_report.py` turns a file into the fraction block that `forgetting.py` reads (value and
  stderr divided by 100). Each file has both `acc` and `acc_norm` for `arc_challenge` and `hellaswag`, so the
  converter must keep the primary metric, `acc_norm` (records with `primary: true`). Team 10's own spec asks for the
  "primary metric with stderr" (`sft/eval_v1.md`).
- Bits per byte: `evaluate.py --metrics forget --dtype auto` on a native-bf16 GPU, so the report's `compute_dtype` is
  `bfloat16`, like these rows. `forgetting.py` refuses benchmark rows and bits per byte scored in different dtypes.
- The Tier A rows (MMLU and the four MILU languages) of batch 2 are the RL model scores the plan sheet asks for.
  `forgetting.py` reads only `arc_challenge` and `hellaswag`.

## Network and firewall (eval_firewall.md, section 3)

- With `--offline` the scorer needs no network. The only network use is the ClickHouse URL TSAI gives. Without one,
  skip `load_jsonl.py`; the files load later.
- Rule 4: the datasets in `./inputs/hf` are eval files, placed in this job's folder only and deleted when it ends.
- Rule 5: scores only. No `log_samples`, no item text in `out/` or in the logs. Before the results come back:
  `python teams/09-evaluation/decontam/canary_scan.py out out/post-training/*.log <job logs> --lab-only` must exit 0.
  The `.log` files are named one by one: given a folder, `canary_scan.py` reads only its `.parquet`, `.jsonl`, `.json`,
  `.txt` and `.md` files.
- The job only reads the store and the kept folders. It never writes to them or deletes from them. Team 10's SFT
  comparison job reads no benchmark items (its "Eval firewall" note): only this Team 9 job scores the kept weights.

## Not known yet

- When TSAI runs Team 10's two jobs (`teams/10-post-training/jobs/2026-11-26-g10-dryrun2-dt-vs-fft.md`, then
  `jobs/2026-11-17-dt-then-rl-code.md`). This batch waits for the first, batch 2 for the second. Team 10's status of
  28 Nov: TSAI first stages the inputs (`jobs/2026-11-28-g10-dryrun2-staging-recipe.md`) and fixes the Docker runner.
- TSAI: where `<KEEP_T7>` is on the eval slot (local or mounted), the copies at `./out/dryrun2-1234/` (manifest.json,
  summary.json, model.json), and the ClickHouse URL.

The three Team 10 changes this job asked for are on `main` (#861): `--keep-weights-dir keep_t7/` on the DT-then-RL job,
the converter reading only the `primary: true` rows, and `keep_weights.py check` reading `config.model` from a run
manifest. The job still passes `model.json` to check (it reads the same map either way).
