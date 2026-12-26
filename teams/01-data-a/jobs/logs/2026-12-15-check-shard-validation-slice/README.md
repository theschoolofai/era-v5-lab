# T01: check_shard.py passes a sliced validation shard's left-out row (15 Dec 2026)

With `--validation-fraction` below 1 (B4's slice), the writer counts a held-out document outside the slice as
`not_in_slice` in the quality report's `left_out`. It never lists it in `left_out_docs`, since at scale that would be most
of every held-out part; `validation_slice` in the report records the fraction, seed and rule (`shards/shard_writer.py`,
lines 22-28 and 649-659). `audit/check_shard.py`'s row `left_out counts = left_out_docs lists` compared the two as they
are, so every sliced validation shard FAILed it. Production runs use fraction 1, so only sliced runs are hit.

What changed:
- `teams/01-data-a/audit/check_shard.py`: the row leaves `not_in_slice` out of the counts it compares when the report
  has `validation_slice`. A `not_in_slice` count with no list still FAILs in a report without `validation_slice`, and a
  sliced report that lists them FAILs (the writer never lists them). The row
  `rows_read - first_row = docs_in_shard + left out` is unchanged and keeps counting them. `check_dictionary_shard.py`
  runs `check_shard.run_checks`, so a sliced dictionary shard gets the same row.
- `teams/01-data-a/tests/audit/test_check_shard.py`: 4 new tests.
  - One runs the real `run_shards.py --split all --validation-fraction 0.5`, which leaves 2 of the 3 held-out documents
    out of the slice.
  - Three use a made-up report: a sliced count passes; a count without `validation_slice` fails; a list of them fails.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, numpy 2.4.3), on main at `33f1b039` with the change.

| Run | Result | Time |
|---|---|---:|
| the new tests on main's code ([`tests.txt`](tests.txt)) | 3 of the 4 new tests fail: main FAILs the row on the real sliced shard and on the made-up one, and passes a sliced report that lists them | 19.08 s |
| `teams/01-data-a/tests/audit`, main's code and this branch, in a copy without `.git` ([`tests.txt`](tests.txt)) | main 287 passed, 2 failed; this branch 291 passed, the same 2 failed | 18.47 s; 26.46 s |
| `teams/01-data-a/tests/audit` in a git checkout of this branch ([`tests.txt`](tests.txt), section 5) | 292 passed, 1 failed (the medicine-sheet test below) | 28.81 s |
| end to end: `check_shard.py` on 277 real shards in 4 folders ([`real_shards.txt`](real_shards.txt)) | printed output and `--json` output byte for byte the same on main's code and this branch; the row passes on all 197 shards with a quality report | see Speed |

The 2 failures in the copy are not this change's:
- `test_a_real_rollover_run_passes` needs a git checkout: the writer's `created_by` is `git rev-parse HEAD`. In a git
  checkout of main, and of this branch, it passes ([`tests.txt`](tests.txt), sections 4 and 5).
- `test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet` expects 3 diff blocks when the code-go
  report's cards are swapped into `specv1_1.md`, and finds 2. It does not load the shard auditor, and it fails the same
  way in a git checkout of main (section 4). Its count predates #767, which put DA-A6-004's code into the sheet.

No real shard on this laptop was written with a fraction below 1; the sliced case is the real writer's output in the
test above.

## Speed

| Stage | Time |
|---|---:|
| `check_shard.py` on 63 shards, 249,891,963 tokens, warm, alternating ([`real_shards.txt`](real_shards.txt)) | main 5.60 s and 5.10 s; this branch 5.33 s and 5.29 s |

- **No Python loops over rows, documents, tokens or pairs:** yes. The row builds one small dict per shard from its
  quality report.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): no hits.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/tests/audit/test_check_shard.py
    /usr/bin/time -p python3 -m pytest -q -p no:cacheprovider -rs teams/01-data-a/tests/audit
    /usr/bin/time -p python3 -I -B teams/01-data-a/audit/check_shard.py FOLDER --json OUT.json

## Not covered

- No sliced shard of a real run: none is on this laptop, and TSAI's hold of 8 Dec stops shard runs.
- `run_map_checks` on a sliced `--split all` run: its numbering row FAILs every held-out part on main (#2137 fixes
  that), so the new real-writer test checks the shard's rows only.
