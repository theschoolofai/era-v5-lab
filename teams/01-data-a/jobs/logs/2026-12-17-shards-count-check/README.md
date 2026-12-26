# T01: the shard stage checks counts.shards, so shards_written is never a silent null (17 Dec 2026)

The Data A lead's follow-up on this PR: check `counts.shards` explicitly, instead of recording
`shards_written: null` when it is missing.

## What changed, on this PR (`75340a9c`)

- `teams/01-data-a/pipeline/run_pipeline.py`:
  - `listed_shards(summary)`: the shards the written parts of a `shards_summary.json` list (`run_shards.py` lists a
    part's shards under `shards`; an entry that is itself one shard has a `shard_id`);
  - `stage_shards`: the check "shards: counts.shards is the number of shards the written parts list". A summary
    without `counts.shards`, or with a count its parts do not list, stops the shard stage;
  - a resume past the shard stage stops when the recorded shard counts have no `shards` ("rerun from shards"), and
    `write()` reads `counts.shards` directly, so `totals.shards_written` is never null;
  - the docstring's CHECKS section.
- `teams/01-data-a/pipeline/tests/test_run_pipeline.py`: 2 new tests (3 cases). The three made-up shard-stage records
  of the drop and reconcile tests give `"shards": 2`, one shard per written part, as `write_shards` writes them.
- `teams/01-data-a/pipeline/tests/fake_run_shards.py`: `FAKE_SHARDS_COUNT` leaves `counts.shards` out (`missing`) or
  sets it to a number.
- `teams/01-data-a/pipeline/README.md`: the shards rows of the checks table and the check list, the manifest example,
  and a troubleshooting row. The test counts are left as they are: #2143 changes those lines, and whichever of the two
  merges second adds the other's new tests.

| `shards_summary.json` | The run |
|---|---|
| `counts.shards` = the shards its written parts list | goes on; `totals.shards_written` is that number |
| `counts.shards` missing, or another number | stops at the shard stage |
| a resume past a shard record without `counts.shards` | stops: rerun from shards |

## The check on real shard summaries (`real_summaries.txt`)

No shard is written for this (TSAI's hold). `scripts/check_real_summaries.py` reads every `shards_summary.json` of the
earlier runs kept with the Data A work: 12 batch pipeline runs of the 1% sample, and 33 streamed parts (11 of the
non-Parquet packs, 22 of the stream v1.3 store runs), and compares `counts.shards` with `listed_shards()`:

```text
python3 -I teams/01-data-a/jobs/logs/2026-12-17-shards-count-check/scripts/check_real_summaries.py <this PR with the commit> <runs folder>
45 summaries, 45 pass, 0 fail
```

The largest is the 1% sample run's: `counts.shards 86, listed 86, parts 86, written 86`. `run_shards.py` writes
`counts.shards` as the shards of its written parts (`count()`), so the default shard script passes.

## Speed

- Hardware: one laptop, CPU.
- The check reads the summary the shard stage already loads; `listed_shards` is one pass over its parts (86 in the 1%
  sample run), as `check_shards_for_drop` already makes. No Python loops over rows, documents, tokens or pairs: yes
  (`grep_audit.txt`).
- CUDA sync check: not applicable (no GPU code).
- `check_real_summaries.py` reads the 45 summaries in about a second.

## Tests (`tests.txt`, `new_tests_on_pr.txt`)

```text
python3 -m pytest -q -p no:cacheprovider teams/01-data-a/pipeline/tests teams/01-data-a/dedup/tests --ignore=teams/01-data-a/pipeline/tests/test_finish_data_a.py -k "not leak"
```

- With this commit: 1650 passed, 9 skipped, 9 deselected (536 s). `test_run_pipeline.py` alone: 301 passed, 2 skipped.
- On `75340a9c` with this commit's test file: the 3 new cases fail (`DID NOT RAISE`).
- With #2143 and #2168 merged, each with its 17 Dec commit (they merge without a conflict): `test_run_pipeline.py`
  316 passed, 2 skipped.
- `test_finish_data_a.py` and the leak tests are left out while #1990 is on hold.

## Not done

- No run reaches the shard stage for this commit: shard runs wait on TSAI's hold. The unit tests cover the stage with
  the stand-in shard writer, and the real summaries above pass the new check.
