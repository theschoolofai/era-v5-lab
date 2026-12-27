# The shard auditor reports a manifest with a missing or malformed field, and does not stop on it (26 Dec 2026)

`audit/check_shard.py` read some manifest fields directly. A manifest with no `payload_uri` stopped it with
`KeyError: 'payload_uri'` (Team 12's review of #2413), and `check_dictionary_shard.py` raised the same error on a
tokenizer shard. The same held for these fields when missing or null:
- `index_uri`, `quality_report_uri`, `sample_metadata_uri` (KeyError, or TypeError when null);
- `payload_bytes`, `cleaning_pipeline_sha256`, `decontam_set_sha256` (KeyError);
- `doc_count` and `token_count` (TypeError in the index checks).

A file name that was a number or a list was a TypeError, and an empty one made the auditor hash the folder itself
(IsADirectoryError). A quality report with no `rows_read` was a KeyError in the `.docs.parquet` checks. In folder mode,
one such manifest stopped the audit of every other shard in the folder.
On a dictionary shard, `check_dictionary_shard.py` (the runbook's audit) caught the error, but as one FAIL row in place
of all of `check_shard.py`'s rows: 5 rows instead of 49 for a shard with no `payload_uri`.

Now:
- a missing or null field FAILs in the rows that already name it ("all template fields present", "no empty or
  placeholder values"); a file name that is not a non-empty string FAILs as "`<key>` is a file name";
- the checks that need the field are NOT CHECKED ("the manifest names no .bin", "the manifest names no file
  (`<key>`)") or FAIL (`doc_count` and `token_count` in the index checks), never PASS;
- a manifest that is not a JSON object is one FAIL row;
- the other files of the shard are still checked, and a folder audit goes on to its other shards.

A valid shard gives the same rows as before.

One laptop, CPU, Python 3.12, on a copy of main `203e229c`.

| File | What |
|---|---|
| `new_tests.txt` | `tests/audit/test_check_shard_manifest_fields.py` with the fix: 29 passed |
| `new_tests_on_main.txt` | the same tests on main: 26 failed (25 with an exception: 12 KeyError, 11 TypeError, 1 IsADirectoryError, 1 AttributeError; on a dictionary shard, check_shard.py's part stopped with KeyError), 3 passed |
| `mutants.txt` | each change of the fix removed or weakened in turn (12): every mutant fails 1 to 3 of the 29 tests |
| `audit_suite.txt` | `tests/audit/` with the fix: 382 passed, 2 failed; main gives 353 passed and the same 2 |
| `merge_check.txt` | `git merge-file` with #2137, #2141, #2413 and #2359: no conflict; `tests/audit/` with each of them merged in passes, with the same 2 failures |
| `end_to_end.txt` | folder mode on a 1% sample run's 86 shards, main and fix, 3 cold runs each; and the same folder with one manifest's `payload_uri` removed |
| `grep_audit.txt` | the speed rule's grep audit on the 43 added lines: the only loops are over the four file-name fields |

```
python3 -I -m pytest -q teams/01-data-a/tests/audit/test_check_shard_manifest_fields.py
29 passed in 0.87s
```

End to end (`end_to_end.txt`): on the 1% sample run's shard folder, main and the fix give identical JSON reports (86
shards: 4,849 PASS, 296 FAIL, 173 NOT CHECKED). The FAILs come from the age of that run (29 Nov): the template fields
added since, a `clean.py` build no longer in the checkout, headers written before R5, and the held-out numbering that
#2137 fixes. Wall time: 1.26 to 1.39 s on main, 1.27 to 1.29 s with the fix. With `payload_uri` removed from one
manifest, main stops with `KeyError: 'payload_uri'`, and the fix audits all 86 shards and names the field.

The two failures in `tests/audit/` are the same with and without the fix:
- `test_check_shard.py::test_a_real_rollover_run_passes` needs a git checkout (`created_by`), which the copy is not;
- `test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet` fails on main itself; #2109 fixes it.

The CUDA sync check does not apply: the auditor runs on the CPU and imports no torch.
