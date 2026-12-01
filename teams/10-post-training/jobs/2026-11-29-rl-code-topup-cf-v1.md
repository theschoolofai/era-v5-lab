# Job request: proposed RL code top-up, rebuild and store

**Not for training yet.** Step 1 was rebuilt on 30 November (broken-exponent rule with bounds in words, more read
exclusions, Rahul's 477-ID list `e2c5720b...`). **It replaces the 29 November files, which should not be stored.** The job
rebuilds the 1,000 verified tasks from pinned bytes so TSAI holds the stored files for Step 3 (Team 9's `0`-flagged check
on the stored pool file). Only after Step 3 clears may these tasks enter RL training. Report:
`../results/rl_code_topup_cf_v1.md`.

The word "codeforces" here names rows of a training source (`deepmind/code_contests`, `source` 2). The job reads no
benchmark file, so a hit of the firewall search on this request comes from that name.

```
Team:            10-post-training
Owner:           RaviNaik / saitej123
Lead approval:   saitej123 (30 Nov 2026: reviewed #206 rebuild with LOST_POWER + 56 read exclusions; approved for Step 2 TSAI storage ONLY of 402956d1... / 65f3a345... — do NOT store 29 Nov ee7140b0...; NOT for training until Team 9 Step 3 stored-pool check passes)
Question:        Does a rebuild from the pinned parquets and the id list give the task and pool sha256 recorded in teams/10-post-training/rl-data/manifests/rl_code_topup_cf_v1.json, so TSAI can store both files for Team 9's check?
Script:          teams/10-post-training/rl-data/build_code_topup.py (in this PR; subcommand build)
Command:         python teams/10-post-training/rl-data/build_code_topup.py build --code-contests ROOT/code_contests/data --ids ROOT/rl-code-topup-cf-v1.ids.txt --manifest teams/10-post-training/rl-data/manifests/rl_code_topup_cf_v1.json --out-dir out/run
Config:          teams/10-post-training/rl-data/manifests/rl_code_topup_cf_v1.json (id list and output sha256); teams/10-post-training/rl-data/rebuild_v1/pins_v1.json (the 39 parquets by name and sha256)
Inputs:          deepmind/code_contests @ 802411c3010cb00d1b05bad57ca77365a3c699d6, the 39 train parquets (7.5 GB), the same files as the RL data v1 request;
                 ROOT/rl-code-topup-cf-v1.ids.txt (1,000 task ids in pool order, file sha256 d84acf080b30e367f9ec451cb6998d12bc006b5a71486bdbd9eac59614d44389; the manifest's ids_sha256 76272e8f221719fe1134301d3506f59b1152d1592b23b249a6476dca4ac6594b is over the sorted ids), private, held outside Git for TSAI storage;
                 also store ROOT/cf_benchmark_ids.txt (477 Codeforces/LiveCodeBench benchmark problem IDs, sha256 e2c5720b75ebfce85e1ac1dbe2e22265189eda5bc15e55130cc609f5603c3881) alongside the pool.
                 The script refuses a parquet that differs from its pin or a list with other ids; a changed order fails the output check. No network or key is needed once ROOT is staged.
Hardware:        CPU, 2 cores, 4 GB RAM (peak measured about 1 GB), 8 GB disk (7.5 GB inputs, 7 MB outputs)
Max time:        10 minutes
Precision:       not used
Measures:        sha256 of the two output files
Expected result: the last line ends with "ok": true and shows rl-code-topup-cf-v1.tasks.jsonl 65f3a3451ddd2b27... and rl-code-topup-cf-v1.pool.jsonl 402956d183adc24f...
Outputs:         To TSAI storage only: the files in out/run (they hold problem text and tests, so they do not come back to the repo). Back to the repo: the last log line.
Test log:        teams/10-post-training/jobs/2026-11-29-rl-code-topup-cf-v1.log (rebuilt 30 Nov; build gave the recorded files; a second full verify chose 3 other tasks because of timeouts)
```
