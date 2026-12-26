# T01: check_shard.py checks a streamed shard's F2 set, and knows the v1.3 to v1.5 cleaners (15 Dec 2026)

On main `47b0d28a`, `audit/check_shard.py` FAILs every shard of a streamed run on rows that are not defects:
- "decontam_set_sha256 is F2 v2": the auditor allows only F2 v2 (`2826a3b8…`, `spec_v1/run_f2.py`, the batch run's
  set). A streamed run names `f2_part.py`'s set, F2 v3.2 (`6d579bdf…`), or, without F2 (TSAI's decision of 4 Dec),
  an empty set, with `"f2": "not run by decision"` in its `cleaning_pipeline.json` (`shards/provenance.py`,
  `streaming_record()`). `shards/verify_shards.py` already checks it this way (`f2_set`, lines 320-324 and 671-672).
- "no empty or placeholder values": the same empty `decontam_set_sha256` of a run without F2.
- "cleaning_pipeline clean.py is a clean.py in this checkout": the auditor knows only `spec_v1_1/clean.py` and
  `spec_v1/clean.py`. `pipeline/clean.json` and the run of record's `cfg/clean.json` pin `spec_v1_5/clean.py`
  (`caabce25…`), so a shard cleaned with it FAILs; so does one cleaned with `spec_v1_3` or `spec_v1_4`.

## What changed, against main `47b0d28a`

- `teams/01-data-a/audit/check_shard.py`:
  - `CLEAN_PYS` is every `teams/01-data-a/spec_v1*/clean.py` in the checkout (v1.5, v1.4, v1.3, v1.1, v1), newest first;
  - two constants, `F2_V32_SHA256` (`f2_part.SET_SHA256`) and `F2_NOT_RUN` (`provenance.F2_NOT_RUN`); a test checks
    them, and `F2_V2_SHA256`, against the pipeline's files. The auditor still imports nothing from `shards/` or
    `pipeline/`;
  - `cleaning_pipeline.json` is read before the manifest rows (it was read in section 2 only). A record with
    `"mode": "streaming"` is a streamed run; with `"f2": "not run by decision"` as well, a run without F2;
  - the F2 row by run: a batch shard keeps "decontam_set_sha256 is F2 v2", unchanged; a streamed shard gets
    "decontam_set_sha256 is F2 v3.2: a streamed run with F2", or, without F2, "decontam_set_sha256 is empty: a streamed
    run without F2 (not run by decision)";
  - without `cleaning_pipeline.json` (a single-shard bundle may leave it out) the run is unknown. A shard that names
    F2 v3.2 or an empty set gets "decontam_set_sha256 (no cleaning_pipeline.json: batch or streamed unknown)", NOT
    CHECKED; one that names another set FAILs that row; one that names v2 keeps the batch row (only `run_f2.py` names
    v2). On main such a streamed shard FAILed "decontam_set_sha256 is F2 v2" (Team 1 review of #2090);
  - "no empty or placeholder values" accepts an empty `decontam_set_sha256` only in a streamed run without F2, or
    without the record.
- `teams/01-data-a/tests/audit/test_check_shard.py`: 17 new tests. A streamed shard passes with F2 v3.2 and without F2
  (2); a streamed shard that names another set FAILs the F2 row only (4: F2 with an empty set or v2, no F2 with v3.2 or
  v2); a batch shard still needs v2, even with the no-F2 mark in its record (3); the three F2 values are the pipeline's
  (1); the cleaner `pipeline/clean.json` and the run of record pin passes the clean.py row (2). `write_streamed` now
  writes the F2 set the writer writes (v3.2, or empty without F2), not v2. Without the record (5): v3.2 and an empty set
  are NOT CHECKED, also in a folder audit, where only the missing file FAILs; another set FAILs; v2 PASSes the batch row.
- `teams/01-data-a/tests/audit/test_check_dictionary_shard.py`: the streamed dictionary shard's record and manifest
  name F2 v3.2, as the writer's do.

## Runs

| What | Result | Time |
|---|---|---|
| the three changed test files ([`run.txt`](run.txt)) | 154 passed | 14.37 s |
| all `tests/audit` ([`tests.txt`](tests.txt)) | 305 passed, 1 failed | 21.11 s |
| all `tests/audit` on main ([`tests_main.txt`](tests_main.txt)) | 288 passed, 1 failed (the same test) | 20.81 s |
| this change's tests with main's `check_shard.py` ([`new_tests_on_main.txt`](new_tests_on_main.txt)) | 21 failed, 133 passed | 15.95 s |
| the 5 no-record tests with `check_shard.py` at `d7b7bc2c` ([`new_tests_on_d7b7bc2c.txt`](new_tests_on_d7b7bc2c.txt)) | 4 failed, 1 passed (v2) | 0.80 s |
| the no-record change undone, two ways ([`mutants.txt`](mutants.txt)) | the new test fails each time | |
| this `check_shard.py` on 16 real streamed parts and 3 of them without the record, one process each ([`e2e_run.log`](e2e_run.log)) | the F2 rows PASS on all 16, and are NOT CHECKED on the 3; 1 FAIL left on 5 parts, 2 on 11 and on the 3 (below) | 0.62 to 0.86 s a part |
| main's and this `check_shard.py`, alternating, twice each ([`compare_main.txt`](compare_main.txt)) | batch shards: no status changes (below); streamed parts: 3 or 4 FAIL on main, 1 here; without the record: 3 or 4 FAIL on main, 2 here | the same within noise |

- The failing test in both `tests/audit` runs is
  `test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet` (2 changed blocks in the sheet, the test
  expects 3). This change does not touch it.
- On main's script, 21 tests fail: the 7 existing streamed-record tests, now that their record names the writer's F2
  set; 13 of the 17 new tests (the 3 batch tests and the no-record v2 test pass on main, as they should); and the
  streamed dictionary test, which stops on main for the missing `F2_V32_SHA256`.
- The 16 streamed parts ([`scripts/streamed_parts.sh`](scripts/streamed_parts.sh)): 2 from a dry run with F2 v3.2, 3
  from v13 runs without F2 (cleaner v1.3, `5136c82d`), 11 from the new packs' run without F2 (an interim cleaner build,
  `3d3a5c2a`). Every F2 row and every "no empty or placeholder values" row PASSes. The v13 parts' clean.py row PASSes
  (`spec_v1_3/clean.py`). The FAIL rows left are not this change's: every part FAILs "all template fields present"
  (its manifests are from before PA-005, without `programming_language` and `translation_provenance`), and the new
  packs' 11 parts FAIL the clean.py row (`3d3a5c2a` is not a `clean.py` in this checkout).
- Batch shards ([`scripts/compare_main.sh`](scripts/compare_main.sh), [`scripts/diff_rows.py`](scripts/diff_rows.py)):
  corpus-v1 `en-fineweb-edu-train` (5) and the 1% sample (80) give the same rows from both scripts; the 1% run with
  hash-only dedup (48) differs only in the clean.py row's expected text, which now lists five cleaners (the row FAILs on
  both: `b9e78f73` is not in the checkout). Each script gives the same JSON on both of its runs.
- On the two streamed parts in the comparison, the F2 v2 row FAILs on main and the new F2 row PASSes here; the
  clean.py row goes from FAIL to PASS; on the part without F2, "no empty or placeholder values" goes from FAIL to PASS.
- Without the record ([`scripts/no_record_folders.sh`](scripts/no_record_folders.sh): links to a part's files, all but
  `cleaning_pipeline.json`): on 3 parts (F2 v3.2, a v13 part without F2, a new pack's part without F2) the F2 v2 row
  FAILs on main and the no-record row is NOT CHECKED here; on the 2 without F2, "no empty or placeholder values" goes
  from FAIL to PASS. The 2 FAILs left are "all template fields present" (as above) and "cleaning_pipeline_sha256" (the
  file is missing, and folder mode needs every file). corpus-v1 `en-fineweb-edu-train` has no record either: its shards
  name v2 and keep the batch row, PASS on both scripts.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, numpy 2.4.3, pyarrow 23.0.1). The shard folders were
on the laptop already; nothing was downloaded or written to them.

## Speed

- The change reads `cleaning_pipeline.json` once, earlier than before, and adds no pass over the ids; the times above
  are the same within noise.
- **No Python loops over rows, documents, tokens or pairs:** yes. The added loops are in tests, over a shard's check
  rows and a record's keys.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt), [`scripts/grep_audit.sh`](scripts/grep_audit.sh)), on the 123
  non-blank added lines: no host-device sync calls, no torch, no loops over tokens or experts. The five `for` hits are
  the test loops above.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest teams/01-data-a/tests/audit/test_check_shard.py teams/01-data-a/tests/audit/test_check_dictionary_shard.py teams/01-data-a/tests/audit/test_check_dictionary_shard_writer.py -q -rfs --durations=5 -p no:cacheprovider
    python3 -m pytest teams/01-data-a/tests/audit -q -rfs -p no:cacheprovider
    teams/01-data-a/jobs/logs/2026-12-15-check-shard-f2-rows/scripts/grep_audit.sh
    teams/01-data-a/jobs/logs/2026-12-15-check-shard-f2-rows/scripts/streamed_parts.sh <out folder> <name>=<part folder> ...
    teams/01-data-a/jobs/logs/2026-12-15-check-shard-f2-rows/scripts/no_record_folders.sh <no-record folder> <name>=<part folder> ...
    teams/01-data-a/jobs/logs/2026-12-15-check-shard-f2-rows/scripts/compare_main.sh <main checkout> <out folder> <name>=<shard folder> ...

## Not covered

- A batch run with `pipeline/f2_part.py` as its F2 stage (`"f2": {"script": …}` in its config) records v3.2; its
  shards still FAIL the batch F2 row, as on main.
- The clean.py row compares with the cleaners in the checkout. A pin move rebuilds `spec_v1_5/clean.py`, and a shard
  cleaned with the earlier build then FAILs that row, as the new packs' parts do here.
- No part of the run of record was audited: nothing was downloaded (TSAI's hold).
- The CUDA sync check (TODO on CUDA).
