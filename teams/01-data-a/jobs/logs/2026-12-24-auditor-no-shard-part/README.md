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
  - counts with `shards` 0 and `truncated` 0.

Then only the map is checked, on the summary object the decision was made on: the summary is read once (commit 2). Every other
folder with no shard manifest is refused with the reason, for example `no shard manifest in <folder> (counts.shards 1, not 0)`.
A malformed summary (counts `null`, an entry that is not an object, a count that is a string or a bool) is refused the same way,
never with an exception.

One laptop, CPU, Python 3.12, on a copy of main `36a13496`.

| File | What |
|---|---|
| `new_tests.txt` | `tests/audit/test_check_shard_no_shard_part.py` with both commits: 65 passed |
| `new_tests_on_commit1.txt` | the same tests on commit 1 (`b5c4ff90`): 30 failed (the contradictions, the malformed summaries, `all_left_out` with no rows, the single read), 35 passed |
| `new_tests_on_main.txt` | the same tests on main: 9 failed (the folders that must pass, the JSON, the single read, the lists test), 56 passed (every refusal: main refuses them all) |
| `audit_suite_fix.txt`, `audit_suite_main.txt` | `tests/audit/` with both commits: 401 passed, 2 failed; on main: 336 passed, the same 2 failed |
| `combined_with_2359_and_2090.txt` | main with #2359 and this PR merged: `tests/audit/` and `shards/tests/test_verify_shards_role.py`, 557 passed; main with #2090 and this PR merged: `tests/audit/`, 418 passed; the same 2 failed in each |
| `mutants.txt` | each of the 14 checks removed in turn: every mutant fails 2 to 8 of the new tests |
| `grep_audit.txt` | the speed rule's grep audit on commit 2's added lines: one hit, a loop over the two field names `docs` and `tokens` |
| `timing.txt` | `check_dictionary_shard.py` on the emptied folder: 0.10 to 0.15 s |
| `merge_check.txt` | `git merge-file` of the two files with each open PR that edits them (#2090, #2137, #2141, #2227, #2359): no conflict |
| `rehearsal_audit_with_fix.txt` | the runbook's audit block on a local rehearsal store of the per-pack finish, on main and on top of #2090 |

The 2 failures in `tests/audit/` are the same with and without the fix, and both need a git checkout, which the copy is not:
- `test_check_shard.py::test_a_real_rollover_run_passes` (`created_by`);
- `test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet` (a git diff).

```
python3 -I -m pytest -q teams/01-data-a/tests/audit/test_check_shard_no_shard_part.py
65 passed in 6.05s
```

In the rehearsal, the cleaner emptied `pk-a`'s sampled part. The auditor exits 0 on its upload folder (map: 5 PASS, 0 FAIL,
1 NOT CHECKED, `run_shards verified the folder`, which a streamed part's summary leaves `null`). Before the fix it stopped with
`no shard manifest`, with and without #2090. The tests' `all_left_out` folder is made by the real writer, from documents that
encode to no tokens.

The CUDA sync check does not apply: the auditors run on the CPU and import no torch.
