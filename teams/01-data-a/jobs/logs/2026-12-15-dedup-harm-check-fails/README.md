# T01: the pipeline stops when dedup's harm check fails (pipeline audit of 15 Dec, gap 7) (15 Dec 2026)

On main `33f1b039`, `dedup/dedup.py`'s `harm_check()` writes `"status": "fail"` to `dedup_summary.json` when the remove
list deletes gold documents, and `main()` prints `harm check: fail` and returns 0. `pipeline/run_pipeline.py`'s
`counts_dedup` never reads `harm_check`, so a batch run whose dedup removes gold documents finishes green. The stream
has no dedup: this is the batch path only.

## What changed, against main `33f1b039`

- `teams/01-data-a/pipeline/run_pipeline.py`:
  - `harm_failure(summary)`: why dedup's harm check stops the run, or None;
  - `counts_dedup`: the check "dedup removed no gold document". A `fail` stops the run at dedup, before apply, and the
    message names the removed gold IDs. The stage's counts record `harm_check` (the status);
  - a resume after dedup reads the recorded `dedup_summary.json` again, next to the H3 remove-setting check;
  - the docstring's CHECKS section.
- `teams/01-data-a/pipeline/tests/test_run_pipeline.py`: 3 new tests (6 cases), built from `dedup.py`'s own
  `harm_check()`; the fixture's summary now has the `harm_check` dedup.py writes with `gold_dirs: []` (`not_run`).
- `teams/01-data-a/pipeline/README.md`: the dedup rows of the checks table and the check list, the manifest example,
  the `test_run_pipeline.py` row, and the test counts (699 and 252 on main; 1133 and 305 on this branch).

| `harm_check.status` | The run |
|---|---|
| `fail` (gold removed) | stops at dedup |
| `pass` | goes on |
| `not_testable` (no gold ID in the input) | goes on, recorded |
| `not_run` (no `gold_dirs`) | goes on, recorded |
| absent (every dedup.py summary since 10 Nov has one) | goes on, recorded as `null` |

`dedup.py` is unchanged: `dedup/run_h3_harm.sh` runs it under `set -euo pipefail` and reports the harm check with
`h3_harm_check.py` afterwards, so `dedup.py` must still exit 0 on a `fail`.

## Runs

One laptop, CPU only, Python 3.12.10, PyArrow 23.0.1.

| What | Result | Time |
|---|---|---|
| pipeline and dedup tests on this branch ([`tests.txt`](tests.txt)) | 1716 passed, 11 skipped | 696.57 s |
| the same on main ([`tests_main.txt`](tests_main.txt)) | 1710 passed, 11 skipped | 676.46 s |
| this branch's `test_run_pipeline.py` with main's `run_pipeline.py` ([`new_tests_on_main.txt`](new_tests_on_main.txt)) | 6 failed (the 6 new cases), 297 passed, 2 skipped | 201.37 s |
| the fix undone, four ways ([`mutants.txt`](mutants.txt)) | the new tests fail each time | |
| main's and this `run_pipeline.py` up to dedup on the 1% sample, as run and with a gold fail ([`e2e_run.log`](e2e_run.log)) | as run: the same digests, counts and totals, plus the new check (`not_testable`); fail: main exits 0, this branch exits 1 | 0.43 to 0.53 s a run |

- Mutants ([`scripts/mutants.py`](scripts/mutants.py)): no check in `counts_dedup` (5 of 6 new cases fail), no resume
  check (1), `harm_failure` never fails (2), the status not recorded (5).
- The 1% sample: the run folder of an earlier full run of `sample-1pct-p1536` (commit `36af1ee6`; 14,106 documents,
  86 parts), its clean, overlap and dedup folders adopted. Its dedup gave `not_testable` (no gold ID in the sample).
- The gold fail case ([`scripts/plant_gold_case.py`](scripts/plant_gold_case.py)): main's `dedup.py`, which this
  branch does not change, rerun on the same overlap with the run's own dedup config, except that `sci-finepdfs` is not
  licence-usable and a gold folder lists the first `doc_id` of its train part. Rule 1 removes the 57 train documents
  of the pack, the planted one among them: `harm check: fail`, exit 0. Main's runner records that dedup and exits 0;
  this branch's stops: `check failed: dedup removed no gold document: harm check fail: the remove list deletes 1 gold
  document(s), sci-finepdfs:c5d32fcabd89172b`, exit 1, and its manifest records clean and overlap only.
- Every run starts with a new run folder, so its own empty hash cache; the operating system's file cache was warm. Stage times are 0.2 s (clean), 0.1 s (overlap) and
  under 0.05 s (dedup) on both. The runs stop at dedup (`"to": "dedup"`): the stages after it are unchanged, and no
  shard is written (TSAI's hold of 8 Dec).
- Static audit ([`grep_audit.txt`](grep_audit.txt)): no hits in `run_pipeline.py`'s 24 added lines; in the tests, two
  generator expressions over a run's recorded stages and checks. No GPU code: no CUDA sync check applies.

## To rerun

```bash
python3 -m pytest -q -p no:cacheprovider teams/01-data-a/pipeline/tests teams/01-data-a/dedup/tests
zsh teams/01-data-a/jobs/logs/2026-12-15-dedup-harm-check-fails/scripts/e2e.sh <main tree> <this checkout> <a sample-1pct run folder> <scratch folder>
```

`<main tree>` is `git archive 33f1b039 teams/01-data-a` unpacked; the run folder needs `clean/`, `overlap/`, `dedup/`
and `cfg/dedup.json`.

## Not done

- Gap 7's second half: a pack missing from `licence_usable` (with `default_licence_usable: false`, as in `dedup.json`)
  loses its whole train split with only a printed note. That is a policy call for the Data A lead; nothing here
  changes it.
