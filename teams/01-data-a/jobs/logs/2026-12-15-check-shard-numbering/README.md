# The shard auditors' map check: held-out validation shards and a streamed part's block (15 Dec 2026)

`audit/check_shard.py`'s map check (folder mode) expected a pack's shards to be numbered `<pack>-<split folder>-000000`
onward. `run_shards.py` names a `heldout/` part's shards `<pack>-validation-<n>`, and a streamed part's shards start at
its block (`--first-shard`, kept in the summary's `settings`). The map check now follows the writer and checks the block
size (`--max-shards`). `audit/check_dictionary_shard.py` uses the same map check.

One laptop, CPU. Main is `33f1b039`.

## Files

| File | What it holds |
|---|---|
| [`tests.txt`](tests.txt) | both auditors' test files, cold, in a checkout of this branch: 143 passed in 30.36 s; main's: 136 passed |
| [`split_names.txt`](split_names.txt) | the test that `check_shard.SHARD_SPLIT` (a copy, so the auditor does not import the writer) is `shard_writer.SHARD_SPLIT`, in an export of this branch: it passes, and fails when the writer's `heldout` maps to anything but `validation` |
| [`new_tests_on_main_auditor.txt`](new_tests_on_main_auditor.txt) | the first 6 new tests with main's `check_shard.py`: 6 failed. Run in an export of main `2cc9ca14`, whose auditor, its tests, `run_shards.py` and `shard_writer.py` are the same as `33f1b039`'s. Temporary paths are shortened to `TMP/` and repository-relative paths |
| [`real_summaries.py`](real_summaries.py) | the numbering and block rows of the map check, with main's auditor and with this branch's, on every `shards_summary.json` committed on main outside `tests/` (34). It reads the summaries only, so it runs the map check with `subset=True` (most shard files are not committed) |
| [`real_summaries.txt`](real_summaries.txt) | its output: 149 numbering FAILs on main, 0 on this branch |

## Results

| Summary | Numbering FAILs, main | This branch |
|---|---:|---:|
| `jobs/results/2026-11-19-first-training` | 33 | 0 |
| `jobs/logs/2026-12-02-sample-1pct-p1536` | 38 | 0 |
| `jobs/logs/2026-11-28-b4-validation-shards`, `validation-all` and `validation-slice10` | 38 + 38 | 0 |
| `jobs/logs/2026-12-04-shard-block-control-rerun`, part 00001 (`first_shard` 64), `control` and `post-merge/control` | 1 + 1 | 0 |
| the other 28 | 0 | 0 |

Every other map row is the same with main's auditor and with this branch's, on all 34 summaries. The real
`run_shards.py` run of the new test, with `--split all --first-shard 64 --max-shards 64`, writes `pk-a-train-000064` to
`000069` and `pk-a-validation-000064` to `000066`: main's auditor FAILs both the train and the held-out numbering rows,
this branch's none.

The new block row ("no more shards than its block") is tested on a synthetic summary only: the writer itself stops a part
that would overfill its block, so the row guards a summary that does not match its shards.

## A written part that lists no shard (commit 4)

A summary that lists a pack's only part as `written` with an empty `shards` list stopped the map check with an `IndexError`: the
numbering row printed the first and last of the pack's shard ids when the list it had was empty. `run_shards.py` lists such a
part as `empty` or `all_left_out`, so only a broken or edited summary does this; it now gets FAIL rows (`has a shard`, `every
shard is listed in the summary`) and exit 1, with no exception. `tests.txt`: the new test fails before commit 4 and passes with it.

## Speed

The map check builds one list of shard ids per pack, as before; nothing loops over documents or tokens. No GPU code.
`real_summaries.py` on all 34 summaries, both auditors: 0.41 s wall.

## Commands

From the repository root:

```bash
python3 -m pytest -q -p no:cacheprovider teams/01-data-a/tests/audit/test_check_shard.py teams/01-data-a/tests/audit/test_check_dictionary_shard.py
```

`MAIN` is a checkout or export of main, `BRANCH` a checkout of this branch:

```bash
python3 -I -B teams/01-data-a/jobs/logs/2026-12-15-check-shard-numbering/real_summaries.py "$MAIN" "$BRANCH"
```
