# verify_shards.py checks the summary entry of a part with no shard (26 Dec 2026)

#2263 made `verify_shards.py` pass a folder that holds no shard when its `shards_summary.json` lists every part as `empty` or
`all_left_out`: the folder of a streamed part that the cleaner or F2 emptied, which the finish checks. The decision read only
the statuses. Team 12's review of #2413 found that an `empty` entry listing a shard that is not on disk, or counting docs 3
and tokens 9, passed, and that a summary whose `parts` is a list, or whose counts are `null`, stopped `verify()` with an
`AttributeError`.

`verify()` now checks:
- every part listed `empty` or `all_left_out`, in any folder, is `run_shards.py`'s `no_shard_entry`: `shards` `[]`, `docs`
  and `tokens` 0, `truncated` false, `rows_read` = `rows_in_part` (whole numbers), 0 rows for `empty` and some for
  `all_left_out`; its `left_out_docs` lists the docs left out under each of the writer's five reasons (`shard_writer.LEFT_OUT`:
  a doc_id, or for `special` and `oversize` an object with its doc_id), its `left_out` counts each list, plus `not_in_slice`
  for a sliced part, and those make up every row of the part;
- a folder with no shard counts 0 shards, 0 truncated parts and each status as many times as its parts have it, all whole
  numbers (`true` and `1.0` equal 1 in Python);
- a summary that is not an object, or whose `parts`, `counts`, `settings`, entries or shard entries are not objects, is a
  problem, never an exception: the folder is then checked as one with no summary. `main()` reads the settings only from an
  object.

These are the checks the auditors make on such a folder (#2413). The entry's shape has been `no_shard_entry`'s since 29 Nov
(#952), and the statuses and reasons since 20 Nov (#599), so a folder of the run of record meets them. Of the 34 summaries in
the repository, none lists an `empty` or `all_left_out` part, and all 34 pass the shape check.

One laptop, CPU, Python 3.12, on a copy of main `203e229c`.

| File | What |
|---|---|
| `verify_shards_tests.txt` | `shards/tests/test_verify_shards.py` and the new `test_verify_shards_no_shard_summary.py`, with the fix: 95 passed; the new file alone, 40 passed |
| `new_tests_on_main.txt` | the new tests on main's `verify_shards.py`: 34 failed, 6 passed |
| `mutants.txt` | each check of the fix removed or weakened in turn (19): every mutant fails 1 to 20 of the 40 new tests |
| `other_tests.txt` | the other 36 test files that reach `verify_shards.py` or `run_shards.py`, each run alone, with the fix: 2043 passed, 9 skipped; 1 failure and 1 error, the same with main's `verify_shards.py` |
| `end_to_end.txt` | the command line on the two folders the real writer made (`empty`, `all_left_out`) and on two changed copies, with main and with the fix, 3 cold runs each |
| `scale.txt` | the new checks on a summary of 10,000 `all_left_out` parts, and on one part of 1,000,000 left-out rows |
| `grep_audit.txt` | the speed rule's grep audit on the 98 added lines (not counting blank ones): no loop over documents, rows or tokens |
| `merge_check.txt` | `git merge-file` with each open PR that edits the changed files (#2116, #2359, #2391): no conflict |

```
python3 -I -m pytest -q teams/01-data-a/shards/tests/test_verify_shards_no_shard_summary.py
40 passed in 30.70s
```

On the command line (`end_to_end.txt`):

| Folder | main | with the fix |
|---|---|---|
| the writer's, one part F2 emptied (`empty`) | 0 problems, exit 0 | 0 problems, exit 0 |
| the writer's, one part whose 3 documents have no text (`all_left_out`) | 0 problems, exit 0 | 0 problems, exit 0 |
| the first, its entry listing a shard not on disk, docs 2, tokens 9 | 0 problems, exit 0 | 1 problem (`shards [...], not []`), exit 1 |
| the first, its summary's `parts` a list | `AttributeError`, exit 1 | 3 problems (`the summary's parts is list, not an object`), exit 1 |

Wall time on the two writer folders, 3 cold runs each: 0.78 to 0.85 s with main, 0.80 to 0.93 s with the fix; the single
runs above them in the log took 0.84 to 1.05 s, so the difference is within the spread of runs. At scale (`scale.txt`): 68 ms for 10,000 parts, 35 ms for a part of 1,000,000 left-out rows.

#2263's test that relabelled the emptied part `all_left_out` now uses only `empty`: a part with no rows listed
`all_left_out` is a contradiction, and the new tests build a real `all_left_out` part with the writer.

The CUDA sync check does not apply: `verify_shards.py` runs on the CPU and imports no torch.
