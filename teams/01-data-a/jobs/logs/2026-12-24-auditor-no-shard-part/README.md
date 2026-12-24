# The shard auditors pass a part folder with no shard (24 Dec 2026)

`audit/check_shard.py` and `audit/check_dictionary_shard.py`, in folder mode, stopped with `no shard manifest` on a part folder
that holds no shard. That is the folder of a part with no rows (`empty`) or whose rows the writer all left out (`all_left_out`):
`run_shards.py` writes no shard for it and counts it done. #2263 made `verify_shards.py` pass such a folder, since the finish's
sample is fixed before the stream (the first part of each pack), and a sampled part that the cleaner or F2 emptied failed the
finish on a complete folder. The runbook's independent audit (step 8) runs the auditor on the same sampled part, so it failed there.

The auditors now pass the folder on the same condition as #2263:
- no shard file is in it (`.bin`, `.idx.npy`, `.docs.parquet`, `.quality_report.json`);
- no JSON file is in it but `shards_summary.json` and `cleaning_pipeline.json`;
- the summary lists at least one part, and every part as `empty` or `all_left_out`.

Then only the map is checked: the run-level rows of `shards_summary.json` (no failed or skipped part, the counts, no problems,
the record's sha256). Every other folder with no shard manifest is refused, as before.

One laptop, CPU, Python 3.12, on a copy of main `36a13496`.

| File | What |
|---|---|
| `new_tests.txt` | `tests/audit/test_check_shard_no_shard_part.py` with the fix: 27 passed |
| `new_tests_on_main.txt` | the same tests on main: 7 failed (the 6 cases that must pass, and the lists test), 20 passed (the refusals) |
| `audit_suite_fix.txt`, `audit_suite_main.txt` | `tests/audit/` with the fix: 363 passed, 2 failed; on main: 336 passed, the same 2 failed |
| `mutants.txt` | each condition removed in turn: every mutant fails 2 to 6 of the new tests |
| `grep_audit.txt` | the speed rule's grep audit on the added lines: no hits; the two loops added go over the folder's own files and the summary's parts |
| `timing.txt` | `check_dictionary_shard.py` on the emptied folder: 0.11 s |
| `merge_check.txt` | `git merge-file` of the two files with each open PR that edits them: #2090, #2137 and #2141 merge cleanly; #2359 has the same conflicts with or without the fix |
| `rehearsal_audit_with_fix.txt` | the runbook's audit block on a local rehearsal store of the per-pack finish, with this fix, on main and on top of #2090 |

The 2 failures in `tests/audit/` are the same with and without the fix, and both need a git checkout, which the copy is not:
- `test_check_shard.py::test_a_real_rollover_run_passes` (`created_by`);
- `test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet` (a git diff).

```
python3 -I -m pytest -q teams/01-data-a/tests/audit/test_check_shard_no_shard_part.py
27 passed in 3.38s
```

In the rehearsal, the cleaner emptied `pk-a`'s sampled part. The auditor now exits 0 on its upload folder (map: 5 PASS, 0 FAIL,
1 NOT CHECKED, `run_shards verified the folder`, which a streamed part's summary leaves `null`). Before the fix it stopped with
`no shard manifest`, with and without #2090.

The CUDA sync check does not apply: the auditors run on the CPU and import no torch.
