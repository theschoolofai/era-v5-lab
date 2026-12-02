# #1049 point 3: the whole-pipeline 1% rerun of the candidate cleaner

Point 3 of the review asks for the two checks #948 gave its cleaner pin: both cleaners' `clean()` on all 1,444,766
documents of tokenizer sample v0, and the whole-pipeline 1% rerun on #898's slice. The first is in
patilvijay23/era-v5-lab#96 (2 documents differ, both keep to fix with one `<EMAIL>` tag). This is the second: the pipeline
on the slice twice, at the same commit, once with the approved cleaner and once with the candidate. Both run configs are
D2's `run_baseline.json` (`jobs/2026-11-28-d2-b3-sample-1pct/`) with only the comment, `run_id` and the clean settings
they name changed.

## Commands (from the repository root)

```bash
mkdir -p out/f1-baseline && git show 46ef97fb:teams/01-data-a/spec_v1_1/clean.py > out/f1-baseline/clean.py
python3 -I teams/01-data-a/pipeline/local_trial/slice_sample.py --manifest teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json --sample <the 86 raw parts> --out inputs/sample_1pct
/usr/bin/time -l python3 -I teams/01-data-a/pipeline/run_pipeline.py --config teams/01-data-a/jobs/2026-12-02-f1-1pct-rerun/run_baseline.json > baseline.run.log 2>&1
/usr/bin/time -l python3 -I teams/01-data-a/pipeline/run_pipeline.py --config teams/01-data-a/jobs/2026-12-02-f1-1pct-rerun/run_candidate.json > candidate.run.log 2>&1
python3 -I teams/01-data-a/shards/verify_shards.py --out out/pipeline/f1-1pct-baseline/shards --manifest out/pipeline/f1-1pct-baseline/pipeline_manifest.json --tokenizer inputs/sample_1pct/tokenizer.json
python3 -I teams/01-data-a/shards/verify_shards.py --out out/pipeline/f1-1pct-candidate/shards --manifest out/pipeline/f1-1pct-candidate/pipeline_manifest.json --tokenizer inputs/sample_1pct/tokenizer.json
python3 -I teams/01-data-a/jobs/2026-12-02-f1-1pct-rerun/compare_runs.py out/pipeline/f1-1pct-baseline out/pipeline/f1-1pct-candidate --out compare_baseline_candidate.json
```

The first line writes the approved cleaner from #948's merge (`46ef97fb`), because on this branch
`spec_v1_1/clean.py` is the candidate. `clean_baseline.json` names that copy; `clean_candidate.json` names the branch's
own `clean.py`. Both are `pipeline/clean.json` with only `clean`, `clean_sha256` and the comment changed.

| Input | sha256 |
|---|---|
| code | #1049's head `f194a12a` (patilvijay23/era-v5-lab#96 and main merged); the next head, `54d4fe9f`, changes one README line only, and the cleaner stays `82f31e3c` |
| baseline cleaner | `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10` (approved pin) |
| candidate cleaner | `82f31e3c15f0bd96b708b1555fbaa9a3b8447c000582cf109c116128436aadd8` |
| slice manifest (seed 20261128, 86 parts, 14,450 rows) | `0b1a3e4305e5eaef10d2254835ad325dd92f5cffdc5d1ba3b26cf06117722bb1` |
| `inputs/sample_1pct/tokenizer.json`, D2's test tokenizer (`any_tokenizer`, so the shards are `test`) | `01d968a7970b029c071b29f060abf6104b66168dedf2ff3b1a0290a545739fff` |

## Result

| Stage | Baseline s | Candidate s | Rows (the same in both runs) |
|---|---:|---:|---|
| clean | 10.8 | 8.9 | 14,450 read, 344 dropped, 14,106 kept |
| overlap (MinHash) | 20.6 | 17.1 | same `overlap_matches.csv` and `overlap_docs.parquet` sha256 |
| dedup | 1.1 | 0.9 | 0 removed |
| apply | 0.1 | 0.1 | |
| F2 | 30.6 | 29.7 | 14 dropped, 14,092 kept |
| survivor_loss | 0.3 | 0.3 | |
| ledger | 0.8 | 0.8 | 3,675 fixed by the cleaner |
| shards | 130.6 | 124.3 | 48 train shards; 13,913 documents in shards, 35 left out as secrets, 144 held-out not sharded |
| reconcile | 0.5 | 0.5 | |
| **wall** (`time -l`) | **196.0** | **183.1** | |

- **Checks:** 54 of 54 pass in each run. (`pipeline_manifest.json` lists every check twice, under its stage and in a
  top-level list; this counts each once.) `verify_shards.py`: 0 problems in both.
- **The runs used the cleaners they were meant to,** by their own records: the baseline's `clean/job_summary.json` and
  `cleaning_pipeline.json` name `out/f1-baseline/clean.py`, `b9e78f73`, the candidate's name `spec_v1_1/clean.py`,
  `82f31e3c`, and each shard manifest carries its run's pin. Both started cold (`resumed: false`, 0 parts kept;
  overlap "0 reused from work/") at `f194a12a`, with the same Python 3.12.10 and package versions. Neither log has an
  error, warning or refusal.
- **Every data file is byte-identical** between the two runs (`compare_runs.py`, `compare_baseline_candidate.json`).
  For each file that differs, the JSON records the differing fields (`different`, and each folder's
  `differing_fields_all_files`):

| Folder | Identical | Different, and why |
|---|---:|---|
| clean | 175, including all 86 cleaned parts | 86 part reports and `job_state.json`, `job_summary.json`: `clean_path`, `clean_sha256`, `config_sha256` (the pin) and `seconds`, `started`, `ended`, `wall_seconds`, `peak_rss_mib` |
| deduped | 86 parts | `apply_dedup_summary.json`: `cleaned`, `path` (the run folder) |
| final | 86 parts | 86 `.f2.json` part reports and two `f2_summary.json`: `input` (the run folder), `seconds` |
| shards | 144: the `.bin`, `.idx.npy` and `docs.parquet` of all 48 shards | 48 `dump.md`: only their table rows for `cleaning_pipeline.json` and the shard's `quality_report.json`, whose hashes follow the fields below |
| shard JSON | 96 manifests and quality reports, equal once `run_id`, `cleaning_pipeline_sha256` and `quality_report_sha256` are set aside | `cleaning_pipeline.json`: `clean_py_sha256`; `shards_summary.json`: `cleaning_pipeline_sha256`, `run_id`, `seconds`, `peak_rss_mb` |

- **The two documents the candidate changes are not in the slice:** `24eb58a1f92356ad` (math-megamath) and
  `5dd37a7b373fd211` (sci-finepdfs) are in none of its 86 parts. So the expected result is identical data, which is
  what the runs show; their one-tag change is measured by #96's full-sample comparison.
- **Against D2's 29 Nov rerun on the same approved cleaner** (code `1932baae`, `jobs/logs/2026-11-29-d2-b3-sample-1pct-b9e78f73/`),
  the baseline run here has identical cleaned, deduped and final parts and identical shard payloads, and 54 of 54 checks
  in both (`compare_d2_rerun_baseline.json`). Code merged to main since 29 Nov does not change this run's data. The
  shard metadata does differ, in fields main changed since: `license_source` (the licence table), `created_by` (the
  writer's version), `code_sha256`, besides the run name, cleaner path and timings.

`pipeline_manifest.json` records local paths, so it is not committed; sha256 as written: baseline
`20220bb6ac50965e904855c9a8fd16d7150d3254846e49298d8cee5a2653a20e`, candidate
`5b48624c41736e6deb2d1d2e41ac787a07e27177c9bad072eab2b594467bdd91`.

## Speed

- One laptop, CPU only. Wall time 196.0 s (baseline) and 183.1 s (candidate); maximum resident set size 0.97 GB in
  both (`time -l`). The shard stage, one writer, is two thirds of the time.
- The two runs ran one after the other, the candidate second, with the input files already in the system's cache (the
  overlap's first step took 16.6 s, then 11.6 s). Their times are therefore not a comparison of the cleaners;
  #96's point 4 has that, on 19,000 documents.
- No pipeline code changed. `compare_runs.py` hashes files and reads JSON; it has no loop over documents. No GPU code,
  so there is no sync check.

## Tests

The pipeline's tests at this head (`f194a12a`, the code both runs used):

```
python3 -I -m pytest teams/01-data-a/pipeline/tests -q --disable-warnings -p no:cacheprovider
...
849 passed, 2 skipped, 7 warnings in 321.26s (0:05:21)
```

`compare_runs.py` is a check script for this folder, with no tests of its own.

## Files

In `jobs/logs/2026-12-02-f1-1pct-rerun/`: `baseline.run.log`, `candidate.run.log` (the pipeline's output and
`time -l`), `baseline.verify.txt`, `candidate.verify.txt`, `tests.txt`, `compare_baseline_candidate.json` and
`compare_d2_rerun_baseline.json` (paths relative to the run folder, the differing fields of each differing file, checks,
stage seconds and totals; no document text).

## Not covered

- The p1536 tokenizer: these are D2's settings (`any_tokenizer`), the same in both runs, so the comparison holds; the
  shards are `test`.
- H3 and the leak stage: off, as in D2.
- A whole-pipeline run on the full sample, which would carry the two changed documents through F2 and the shards.
