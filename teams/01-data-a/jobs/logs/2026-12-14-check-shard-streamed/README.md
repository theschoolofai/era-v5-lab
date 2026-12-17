# T01: check_shard.py audits streamed shards (14 Dec 2026)

A streamed part's `cleaning_pipeline.json` is `provenance.streaming_record()`'s record: `"mode": "streaming"`, and a
`dedup` of `overlap`, `dedup` and `apply`, all "deferred to the global drop list" (or all "minhash_disabled" when the
cleaner config has `"minhash": false`), with an empty `drop_list_sha256`. On main, `check_shard.py` read every `dedup` as
the batch record (#56):
- line 153, `(d.get("overlap") or {}).get("code_sha256")`, raised `AttributeError: 'str' object has no attribute 'get'`, so
  no streamed shard could be audited;
- line 152, just before it, FAILed "dedup record has remove list, overlap and settings" on every streamed shard, because
  the record has no `remove_list_sha256`, `remove_list_rows` or `settings`. Fixing line 153 alone would leave that FAIL.

## What changed, against main `83af1b61`

- `teams/01-data-a/audit/check_shard.py`:
  - two constants, `STREAMED_DEDUP` (the streamed record's four keys) and `STREAMED_STATES` (provenance.py's `DEFERRED`
    and `MINHASH_DISABLED`; a test checks they are the same);
  - a `dedup` in a record with `"mode": "streaming"` gets one row, "streamed dedup record: all deferred, or all MinHash
    off, no drop list". It PASSes when `overlap`, `dedup` and `apply` are all one of the two states and
    `drop_list_sha256` is `""`. The batch record's two rows are not given for it;
  - a batch record keeps its two rows. One whose `overlap` is a record, as every batch run writes, gets the same rows as
    on main. An `overlap` that is not a record now counts as missing: "dedup record has remove list, overlap and
    settings" FAILs (main raised on a string, and passed `""`, `[]`, `0` or `false`), and the code_sha256 row says "no
    overlap record" instead of "adopted, not run by the pipeline".
- `teams/01-data-a/tests/audit/test_check_shard.py`: 9 new tests in the dedup section, with a `write_streamed` helper. Both
  states pass. Five other shapes FAIL the streamed row only: two states, an unknown state, a drop list named, no
  `apply`, an `overlap` record. A batch record with a string `overlap` FAILs without stopping. `STREAMED_STATES` is
  provenance.py's two states. The other tests are unchanged.

## Runs

One laptop, CPU. Python 3.12.10, numpy 2.4.3, pyarrow 23.0.1, pytest 9.1.1.

| Run | Result | Time |
|---|---|---:|
| the 9 new tests on main's `check_shard.py`: an export of `83af1b61` with the new test file ([`before.txt`](before.txt)) | 9 failed: 7 raise the AttributeError, 1 gets the batch rows, 1 finds no `STREAMED_STATES` | 0.90 s |
| `test_check_shard.py` ([`run.txt`](run.txt)) | 59 passed, 1 failed (the rollover test, below) | 10.49 s |
| main's audit tests, on a checkout of `83af1b61`'s `check_shard.py` and tests ([`tests_main.txt`](tests_main.txt)) | 201 passed, 2 failed | 14.36 s |
| every audit test ([`tests.txt`](tests.txt)) | 210 passed, 2 failed (the same two) | 14.43 s |
| #2008's tests (`3693a56f`) with this `check_shard.py` ([`tests_2008.txt`](tests_2008.txt)) | 39 passed | 4.01 s |
| this change on #2002's head `71b69c12` ([`on_2002.txt`](on_2002.txt), [`scripts/on_2002.sh`](scripts/on_2002.sh)) | applies without a conflict; `test_check_shard.py` 78 passed, 1 failed (below) | 10.55 s |
| main's and this `check_shard.py`, alternating, twice each ([`compare_main.txt`](compare_main.txt)) | batch shards: the same JSON and stdout on all 133 (corpus-v1 `en-fineweb-edu-train`, 5; the 1% sample, 80; a 1% run with hash-only dedup, whose `overlap` is the `exact_hash` record, 48). The v13 streamed part: main stops with the AttributeError; this one runs to the end | corpus-v1 4.62 to 4.89 s, both; 1% sample 0.44 to 0.81 s, both; hash-only 1.03 to 1.25 s, both; v13 part 0.22 s (main, stopped), 0.67 s |
| this `check_shard.py` on the v13 streamed part ([`e2e_run.log`](e2e_run.log)) | 63 PASS, 3 FAIL, 1 NOT CHECKED; the streamed dedup row PASSes (`--verbose` prints every row) | 0.85 s |

The two tests that fail on main, with or without this change:
- `test_check_shard.py::test_a_real_rollover_run_passes`: the writer's manifests have `programming_language` and
  `translation_provenance` (PA-005), which main's template does not have. #2002 adds them. On #2002's head it fails only
  on the two rows an export that is not a git checkout fails (`created_by`, empty values).
- `test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet`: 2 changed blocks in the sheet, the test
  expects 3.

The v13 part's 3 FAILs are not the dedup record, and this change leaves them:
- "decontam_set_sha256 is F2 v2": `check_shard.py` pins F2 v2 (`2826a3b8…`), and the streamed writer pins F2 v3.2
  (`6d579bdf…`, `f2_part.SET_SHA256`), so every streamed shard FAILs this row: with an empty set from a run without F2
  (TSAI's decision of 4 Dec), as here, and with v3.2 from a run with F2.
- "no empty or placeholder values": the same empty `decontam_set_sha256`.
- "cleaning_pipeline clean.py is a clean.py in this checkout": the part was cleaned with `5136c82d` (cleaner v1.3), which
  is no longer a `clean.py` in this checkout.

## Speed

- The change adds one row per shard, from the record already read. No pass over the ids changes, and the times above are
  the same within noise.
- **No Python loops over rows, documents, tokens or pairs:** yes. The new loops are over the four keys of a `dedup`
  record, and in tests over a shard's check rows.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt), [`scripts/grep_audit.sh`](scripts/grep_audit.sh)), on the 55
  non-blank added lines: no host-device sync calls, no torch, no loops over tokens or experts. Every `for` is one of the
  loops above.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest teams/01-data-a/tests/audit/test_check_shard.py -q -rfs -p no:cacheprovider
    python3 -m pytest teams/01-data-a/tests/audit -q -rfs -p no:cacheprovider
    teams/01-data-a/jobs/logs/2026-12-14-check-shard-streamed/scripts/grep_audit.sh
    teams/01-data-a/jobs/logs/2026-12-14-check-shard-streamed/scripts/on_2002.sh <new out folder>
    teams/01-data-a/jobs/logs/2026-12-14-check-shard-streamed/scripts/compare_main.sh <main checkout> <out folder> corpus_v1=<shard folder> sample_1pct=<shard folder> hash_1pct=<shard folder> v13_store=<part folder>
    python3 -I teams/01-data-a/audit/check_shard.py <v13 streamed part folder> --expect-tokenizer p1536 --specials-from teams/03-tokenizer/release/tokenizer.json --allow-no-header-sha --verbose --json <out folder>/v13.json

## Not covered

- `check_shard.py`'s F2 rows: every streamed shard FAILs "decontam_set_sha256 is F2 v2" (F2 v3.2, or no F2), and one
  from a run without F2 also FAILs "no empty or placeholder values". Those checks sit next to #2002's change, so this PR
  leaves them.
- The only real streamed part on disk has `dedup` deferred. "minhash_disabled" is tested on made-up records only.
- The CUDA sync check (TODO on CUDA).
