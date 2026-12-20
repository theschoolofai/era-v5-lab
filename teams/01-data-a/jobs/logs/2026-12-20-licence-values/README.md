# The release check refuses a licence that holds no licence (Data A lead on #2169)

Under the release profile (`--require-lineage`), `verify_shards.lineage_problems` checked only that a required attribute's key was
in `source_attrs`. A licence of `null`, `""` or only white space passed for all four sources that require one: the three Nemotron
Specialized sources and commitpackft. The commit adds `TEXT_ATTRS = ("license",)`. A required attribute in it must be a text with a
visible character: not null, not a non-text value, not empty, and not only white space (Unicode spaces too) or invisible format
marks (zero-width space, word joiner, BOM, soft hyphen).

The rule covers `license` only. The other required attributes keep the key check, because some may be empty: `source_parent` is
null for a repository with no parent, and `detected_licenses` may be an empty list. `license_type` (stack-v3, swallow-code) is
not covered: no real rows of those packs were at hand.

## End to end, on today's main

`e2e_licence_values.py` runs on main `4b0e5aa5` with this branch's three files, before the fix (`e2e_before.log`) and after it
(`e2e_after.log`), on four cases of a bad licence:
- **Nemotron Specialized:** the first rows of one subset of each source (137 real rows) are converted with `general_to_part_v1`,
  laid out as a stream worker leaves them, and run through the real `run_shards.py --require-lineage`.
- **commitpackft:** the 500-row `cadj-commits` sample of `../2026-12-16-starcoder-lineage` (sha256 `ce7aba1b…`; 11 distinct real
  licences, among them `unknown`) goes through `shard_writer.source_lineage` and the release check's lineage step. Its text is
  built from file contents the part does not keep, so it cannot be converted again.

| Licence of every row | Before, each Nemotron pack | After, each Nemotron pack | Before, commitpackft | After, commitpackft |
|---|---|---|---|---|
| as the source is | exit 0 | exit 0 | no problem | no problem |
| `null` | exit 0 | exit 1 | no problem | `license is not a non-empty text` |
| `""` | exit 0 | exit 1 | no problem | refused |
| `"   "` | exit 0 | exit 1 | no problem | refused |
| U+200B (zero-width space) | exit 0 | exit 1 | no problem | refused |

## Real licences are not refused

`real_licences_all_subsets.py` reads the first rows of every subset of the three Nemotron Specialized sources (15 subsets, 717
rows) and runs the new rule on them: no subset has a problem (`real_licences_all_subsets.log`). Their licences: `cc-by-4.0`,
`cc-by-sa-4.0,gfdl` and `cc-by-4.0, additional information: MIT`.

## Tests

`test_v3_pa001_a_required_licence_is_a_non_empty_text`, one case per source. It accepts five real or near-real licences and refuses
14 bad values. It fails on all four sources before the fix, and the four weakened versions of the check in `mutation.txt` all fail it.

On main `4b0e5aa5` without and with this branch's three files (one laptop, CPU; `tests.txt`). The finish and leak tests
(`test_finish_data_a.py`, `test_leak_check.py`) are left out, as Team 1 holds them until #1990 is settled:

| Suite | main | main with this branch |
|---|---|---|
| `teams/01-data-a/shards/tests` | 739 passed, 4 skipped | 756 passed, 4 skipped (the 17 tests #2169 adds, 4 of them this commit's) |
| `teams/01-data-a/pipeline/tests` | 1061 passed, 9 skipped | 1061 passed, 9 skipped |
| the 21 other test files that import the shard code (Teams 1, 2, 3, 5, 6, 8, 9, 12), each run on its own | same result | same result |

In the last row, two results are the same with and without this branch: `test_check_shard.py::test_a_real_rollover_run_passes`
fails on main too, and Team 8's `test_adapt_stream_composition.py` needs the `clickhouse` package, which was not installed.

## Speed

The check runs inside the existing per-row loop of `lineage_problems`; the commit adds no loop, and only a compiled regular
expression search per row of a licence source. `timing_lineage_problems.py`, 100,000 rows (`timing.txt`):

best of 3, 0.533 s and 0.534 s before, 0.561 s and 0.559 s after (+5%, about 0.03 s per 100,000 rows).

CUDA sync check: not applicable (no device code).
