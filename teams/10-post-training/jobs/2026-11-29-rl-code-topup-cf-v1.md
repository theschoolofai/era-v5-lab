# Job request: proposed RL code top-up, rebuild and store

**Not for training yet.** Step 1 (rebuild with `BROKEN_EXPONENT` + Rahul's 477-ID benchmark exclusion list `e2c5720b...`)
is done and lead-approved for Step 2 (TSAI storage). The job rebuilds the 1,000 verified tasks from pinned bytes so TSAI
holds the stored files for Step 3 (Team 9's `0`-flagged check on the stored pool file). Only after Step 3 clears may
these tasks enter RL training. Report: `../results/rl_code_topup_cf_v1.md`.

The word "codeforces" here names rows of a training source (`deepmind/code_contests`, `source` 2). The job reads no
benchmark file, so a hit of the firewall search on this request comes from that name.

```
Team:            10-post-training
Owner:           RaviNaik / saitej123
Lead approval:   saitej123 (29 Nov 2026: Step 1 rebuild complete with BROKEN_EXPONENT + 477-ID benchmark exclusion; approved for Step 2 TSAI storage only; NOT for training until Team 9 Step 3 stored-pool check passes)
Question:        Does a rebuild from the pinned parquets and the id list give the task and pool sha256 recorded in teams/10-post-training/rl-data/manifests/rl_code_topup_cf_v1.json, so TSAI can store both files for Team 9's check?
Script:          teams/10-post-training/rl-data/build_code_topup.py (in this PR; subcommand build)
Command:         python teams/10-post-training/rl-data/build_code_topup.py build --code-contests ROOT/code_contests/data --ids ROOT/rl-code-topup-cf-v1.ids.txt --manifest teams/10-post-training/rl-data/manifests/rl_code_topup_cf_v1.json --out-dir out/run
Config:          teams/10-post-training/rl-data/manifests/rl_code_topup_cf_v1.json (id list and output sha256); teams/10-post-training/rl-data/rebuild_v1/pins_v1.json (the 39 parquets by name and sha256)
Inputs:          deepmind/code_contests @ 802411c3010cb00d1b05bad57ca77365a3c699d6, the 39 train parquets (7.5 GB), the same files as the RL data v1 request;
                 ROOT/rl-code-topup-cf-v1.ids.txt (1,000 task ids in pool order, file sha256 200b460e71a8fdc4e70d8f7f283cfc0bf9954180d96254794425de6fd4590588; the manifest's ids_sha256 f6f01c2151a5e15ed1b2750217da492ec3f15f2606d2c4e43f10228a0d692637 is over the sorted ids), private, held outside Git for TSAI storage;
                 also store ROOT/cf_benchmark_ids.txt (477 Codeforces/LiveCodeBench benchmark problem IDs, sha256 e2c5720b75ebfce85e1ac1dbe2e22265189eda5bc15e55130cc609f5603c3881) alongside the pool.
                 The script refuses a parquet that differs from its pin or a list with other ids; a changed order fails the output check. No network or key is needed once ROOT is staged.
Hardware:        CPU, 2 cores, 4 GB RAM (peak measured about 1 GB), 8 GB disk (7.5 GB inputs, 7 MB outputs)
Max time:        10 minutes
Precision:       not used
Measures:        sha256 of the two output files
Expected result: the last line ends with "ok": true and shows rl-code-topup-cf-v1.tasks.jsonl d8a8aed0e42f8259... and rl-code-topup-cf-v1.pool.jsonl ee7140b00c3c0b09...
Outputs:         To TSAI storage only: the files in out/run (they hold problem text and tests, so they do not come back to the repo). Back to the repo: the last log line.
Test log:        teams/10-post-training/jobs/2026-11-29-rl-code-topup-cf-v1.log (rebuilt 29 Nov with BROKEN_EXPONENT + 477-ID exclusion; build verified deterministic)
```
