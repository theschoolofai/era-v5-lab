# The shard auditors pass a part folder with no shard (24 Dec 2026)

`audit/check_shard.py` and `audit/check_dictionary_shard.py`, in folder mode, stopped with `no shard manifest` on a part folder
that holds no shard. That is the folder of a part with no rows (`empty`) or whose rows the writer all left out (`all_left_out`):
`run_shards.py` writes no shard for it and counts it done. #2263 made `verify_shards.py` pass such a folder, since the finish's
sample is fixed before the stream (the first part of each pack), and a sampled part that the cleaner or F2 emptied failed the
finish on a complete folder. The runbook's independent audit (step 8) runs the auditor on the same sampled part, so it failed there.

The auditors now pass the folder when all of these hold:
- no shard file is in it (`.bin`, `.idx.npy`, `.docs.parquet`, `.quality_report.json`);
- no JSON file is in it but `shards_summary.json` and `cleaning_pipeline.json`;
- its summary is the one `run_shards.py` writes for such parts (commit 2, from the Data A lead's review):
  - at least one part, and every part is `no_shard_entry`'s: `empty` or `all_left_out`, `shards` `[]`, `docs` and `tokens` 0,
    `truncated` false, `rows_read` = `rows_in_part` (whole numbers), 0 rows for `empty` and some for `all_left_out`;
  - its `left_out_docs` lists the docs the writer left out under each of its five reasons (`shard_writer.LEFT_OUT`): a doc_id,
    or for `special` and `oversize` an object with its doc_id; its `left_out` counts each list, plus `not_in_slice` for a
    sliced part (counted, not listed); and those make up every row of the part (commit 3, from the lead's second review);
  - counts with `shards` 0 and `truncated` 0.

Then only the map is checked, on the summary object the decision was made on: the summary is read once (commit 2). Every other
folder with no shard manifest is refused with the reason, for example `no shard manifest in <folder> (counts.shards 1, not 0)`.
A malformed summary (counts `null`, an entry that is not an object, a count that is a string or a bool) is refused the same way,
never with an exception. Every status count in the summary's `counts` is a whole number in the map's counts check, for a run with
shards too: `true` and `1.0` equal 1 in Python, so the check passed them before (commit 3).

One laptop, CPU, Python 3.12, on a copy of main `36a13496`.

| File | What |
|---|---|
| `new_tests.txt` | `tests/audit/test_check_shard_no_shard_part.py` with the three commits: 142 passed |
| `new_tests_on_commit2.txt` | the same tests on commit 2 (`d52d5547`): 61 failed (the counts that are `true` or a float, the `left_out` and `left_out_docs` refusals, an empty part that lists a doc, the reasons test), 81 passed |
| `new_tests_on_commit1.txt` | the same tests on commit 1 (`b5c4ff90`): 91 failed, 51 passed |
| `new_tests_on_main.txt` | the same tests on main: 84 failed, 58 passed |
| `audit_suite_fix.txt`, `audit_suite_main.txt` | `tests/audit/` with the three commits: 478 passed, 2 failed; on main: 336 passed, the same 2 failed |
| `combined_with_2359_and_2090.txt` | main with #2359 (head `32abb41e`) and this PR merged: `tests/audit/` and `shards/tests/test_verify_shards_role.py`, 637 passed; main with #2090 and this PR merged: `tests/audit/`, 495 passed; the same 2 failed in each |
| `mutants.txt`, `mutants_commit3.txt` | each check of commit 2 (14) and of commit 3 (16) removed or weakened in turn: every mutant fails 2 to 46 of the new tests |
| `grep_audit.txt` | the speed rule's grep audit on commit 2's and commit 3's added lines: the hits are loops over field names and the five reasons; a reason's left-out docs are read by `map()` and `set()`, with no Python loop over them |
| `timing.txt` | `check_dictionary_shard.py` on the emptied folder, with commit 3: 0.11 to 0.12 s |
| `merge_check.txt` | `git merge-file` of the two files with each open PR that edits them (#2090, #2137, #2141, #2227, #2359 at `32abb41e`): no conflict |
| `rehearsal_audit_with_fix.txt` | the runbook's audit block on a local rehearsal store of the per-pack finish, with commit 3, on main and on top of #2090 |

The 2 failures in `tests/audit/` are the same with and without the fix:
- `test_check_shard.py::test_a_real_rollover_run_passes` needs a git checkout (`created_by`), which the copy is not; it passes in one;
- `test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet` fails on main itself: #767 put DA-A6-004's code
  into the sheet before the test merged, so the swap's diff has 2 hunks, not the 3 it counts. #2109 fixes the test.

```
python3 -I -m pytest -q teams/01-data-a/tests/audit/test_check_shard_no_shard_part.py
142 passed in 8.77s
```

In the rehearsal, the cleaner emptied `pk-a`'s sampled part. The auditor exits 0 on its upload folder (map: 5 PASS, 0 FAIL,
1 NOT CHECKED, `run_shards verified the folder`, which a streamed part's summary leaves `null`). Before the fix it stopped with
`no shard manifest`, with and without #2090. The tests' `all_left_out` folder is made by the real writer, from documents that
encode to no tokens.

The CUDA sync check does not apply: the auditors run on the CPU and import no torch.
