# T01: the run's shards_written total counts shard files, not parts (pipeline audit of 15 Dec, gap 8) (15 Dec 2026)

On main `33f1b039`, `pipeline/run_pipeline.py` sets the run manifest's `totals.shards_written` from the shard stage's
`counts.written`. `shards/run_shards.py` counts parts there (the parts with status `written`); the shard files are its
`counts.shards`. A part that holds more than the stage's `tokens` rolls over into more shards, so the total was short:
the 19 Nov 3-pack run records `shards_written` 4 where its shard summary counts 90 shards.

## What changed, against main `33f1b039`

- `teams/01-data-a/pipeline/run_pipeline.py`: `totals["shards_written"]` takes `counts.shards`; the docstring's MANIFEST
  section says so. The shard stage's own counts are unchanged.
- `teams/01-data-a/pipeline/tests/fake_run_shards.py`: `FAKE_SHARDS_PER_PART`, so the test stand-in can write more than
  one shard for a part (default 1: the same shards and summary as before).
- `teams/01-data-a/pipeline/tests/test_run_pipeline.py`: `test_shards_written_counts_the_shard_files_not_the_parts` (2
  written parts of 3 shards each give 6).
- `teams/01-data-a/shards/tests/test_pipeline_shards.py`: `test_shards_written_counts_the_shard_files_when_a_part_rolls_over`:
  the real `run_shards.py` and `shard_writer.py` through the runner, with `tokens` 40, roll one part of 6 documents over
  into 6 shards; `shards_written` is 6 (main records 1).
- `teams/01-data-a/pipeline/README.md`: the totals paragraph and the manifest example.

## Runs

One laptop, CPU only, Python 3.12.10, PyArrow 23.0.1. Each test folder runs in its own pytest process
([`scripts/suite.sh`](scripts/suite.sh)). The tests that pertain to #1990 are left out: `test_finish_data_a.py`,
`test_leak_check.py` and the 9 leak-stage tests in `test_run_pipeline.py` (`-k "not leak"`).

| What | Result | Time |
|---|---|---|
| `pipeline/tests` on this branch ([`tests.txt`](tests.txt)) | 1053 passed, 9 skipped, 9 deselected | 395.97 s |
| `shards/tests` on this branch | 729 passed, 4 skipped | 1211.90 s |
| `pipeline/tests` on main ([`tests_main.txt`](tests_main.txt)) | 1052 passed, 9 skipped, 9 deselected | 359.38 s |
| `shards/tests` on main | 728 passed, 4 skipped | 1152.97 s |
| this branch's `test_run_pipeline.py` and `fake_run_shards.py` with main's `run_pipeline.py` ([`new_test_on_main.txt`](new_test_on_main.txt)) | 1 failed (the new test: `2 == 6`), 288 passed, 2 skipped, 9 deselected | 199.07 s |
| this branch's `test_pipeline_shards.py` with main's `run_pipeline.py` ([`real_writer_test_on_main.txt`](real_writer_test_on_main.txt)) | 1 failed (the new test: `1 == 6`), 5 passed | 47.65 s |
| `shards_written` by both rules from the run manifests recorded on main ([`recompute.txt`](recompute.txt)) | only the 3-pack run changes: 4 by main's rule, 90 by this branch's | |

- [`scripts/recompute_totals.py`](scripts/recompute_totals.py) reads each manifest's recorded shard counts with
  `git show 33f1b039:<file>`; nothing is re-run. In the other five runs each written part made one shard, so both rules
  give the same number.
- No shard run on real data (TSAI's hold of 8 Dec): the real writer ran only on the new test's 6 synthetic documents,
  and the recorded manifests stand in for real data.
- Static audit ([`grep_audit.txt`](grep_audit.txt)): no loop or host-device sync is added to `run_pipeline.py`'s code;
  the loop in the test stand-in writes its dummy shard files. No GPU code: no CUDA sync check applies.

## To rerun

```bash
zsh teams/01-data-a/jobs/logs/2026-12-15-shards-written-total/scripts/suite.sh .
python3 -I teams/01-data-a/jobs/logs/2026-12-15-shards-written-total/scripts/recompute_totals.py 33f1b039 $(git grep -l '"shards_written"' 33f1b039 -- 'teams/01-data-a/jobs/logs/**/*.json' | sed 's/^33f1b039://')
```

## Not done

- Gap 8's other two items (`"from": "leak"` skips the inventory check points; `prepare_run.py` has no leak stage) are
  next to #1990, which TSAI decides.
