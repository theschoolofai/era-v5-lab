# D3 evidence: freeze before tokenizing (29 Nov 2026)

Evidence for `pipeline/freeze_before_tokenize_v1.md` and `pipeline/freeze_check.py`. Reports hold hashes, counts and
pinned values only, never document text. Every report here is from the hardened gate at this PR's head (after the
lead's review and TSAI's second pass on #1029), run on main `f7a893b1`.

```bash
# before tokenizing: the job's own config (it names the tokenizer and the pack table)
python -I teams/01-data-a/pipeline/freeze_check.py --run-config teams/01-data-a/jobs/logs/2026-11-29-d3-freeze/job/run.json --out out/freeze/job.json
# after sharding: the same, plus the shard folder
python -I teams/01-data-a/pipeline/freeze_check.py --run-config <run.json> --manifests <run>/shards --out out/freeze/manifests.json
```

| File | What |
|---|---|
| `job/run.json`, `job/pack_metadata.json` | a corpus-v1-shaped job config (shard stage: p1536, `dataset_version` corpus-v1, `split` all, fraction 1.0, seed 20261101, and this folder's pack table) and the job's pack table, built from `approved_inputs.json` as `prepare_run.py` builds it |
| `job_freeze_report.json` | the full report of the gate on it: PASS, `freeze_sha256` `2f1831ba…` |
| `runs_summary.json` | every run, one entry each (pass/fail per item, the first failed checks, the report's sha256): the job config three times (byte-identical reports) and with the inputs as flags; the repository default pack table (FAIL item 4, the licence-source finding); the 1% trial config (refused); the committed example shard (FAIL); the proof config before tokenizing and on both shard folders (PASS, 93 of 93 manifest checks) |
| `g3_verify_release_linux.log` | G3's `release/verify_release.py` on p1536 (Linux): PASS (its transformers check skipped there; it passes in `proof/`) |

## The sample proof (`proof/`)

Run from the repository root on Windows 11 in the project `.venv` (it needs torch), 29 Nov 11:00 IST, on the
`g1-ke2-r3` tree (`17c271fb`: main `aaa711b9` plus KE2's R3 files, which the run does not read). `proof.sh`, `run.json`
and the pack table are kept exactly as they ran, from a draft folder (`out/d3_draft/`): to rerun from the repository,
put the three files in `out/d3_draft/proof/`, or replace `out/d3_draft/proof/` with this folder in `proof.sh` and
`run.json` and the draft's `freeze_check.py` with `teams/01-data-a/pipeline/freeze_check.py`. The input is the 1%
slice of sample v0 (`pipeline/local_trial/slice_sample.py`, seed 20261128, slice manifest `3701eeb5…`). On a Windows
checkout `spec_v1_1/clean.py` has to be in LF for `clean_job.py`'s pin check (its blob is the committed one); see the
note's findings.

| File | What |
|---|---|
| `proof.log` | the whole run: the gate, G3's check, the pipeline (14,450 → 14,092 docs, 86 shards, 48 train and 38 validation; reconcile passes: 14,057 in shards, 35 `secret`), the shard stage a second time (517 of 517 files byte-identical), the manifest check on both folders, `verify_shards.py` (0 problems). The gate in it is the first version; its checks were run again with the hardened gate (below) |
| `freeze_manifests.json` | the hardened gate, `--manifests` on the run's shard folder: PASS, 93 of 93 checks (summary settings, every part finished, all 38 packs covered, 86 manifests present, none extra or malformed, every one on the freeze) |
| `g3_verify_release_windows.log` | G3's check in the `.venv`: sums match in LF form; structure, roles, 13 round trips, transformers: ok |
| `run.json`, `pack_metadata.json`, `minhash_overlap_4w.json`, `proof.sh` | the run's inputs (`minhash_overlap_4w.json` is `dedup/minhash_overlap.json` with `workers` 4, nothing else changed) |
