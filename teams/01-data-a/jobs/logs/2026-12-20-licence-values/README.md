# The release check refuses a licence that holds no licence (Data A lead on #2169)

Under the release profile (`--require-lineage`), `verify_shards.lineage_problems` checked only that a required attribute's key was
in `source_attrs`. So a licence that holds no licence passed for all four sources that require one: the three Nemotron Specialized
sources and commitpackft. That covers `null`, `""`, white space, or a character that is not text.

A required attribute in the new `TEXT_ATTRS = ("license",)` must be visible text (`_visible_text`). That means a text with at least
one character that:
- is a letter, digit, punctuation mark or symbol (Unicode categories L, N, P, S);
- does not render blank: the Hangul fillers U+115F, U+1160, U+3164, U+FFA0 and the braille blank U+2800 are letters or a symbol
  that draw nothing.

So white space, control and format characters (NUL, the Arabic letter mark U+061C, a zero-width space, a BOM) and combining marks
alone (U+034F) are not a licence.

A printable ASCII character (`!` to `~`) is always such a character, so a real licence is answered by one regular-expression
search. The scan by category runs only for a text without one. Over all 1,112,064 code points and 200,000 random mixed texts, the
check gives the same answer as the scan by category alone.

The rule covers `license` only. The other required attributes keep the key check, because some may be empty: `source_parent` is
null for a repository with no parent, and `detected_licenses` may be an empty list. `license_type` (stack-v3, swallow-code) is
not covered: no real rows of those packs were at hand.

## End to end, on today's main

`e2e_licence_values.py` runs on main `4b0e5aa5` with this branch's files in three states: no value check (`e2e_before.log`,
`f3a58e62`), the first regex (`e2e_regex.log`, `90a0c951`), and this commit (`e2e_after.log`).
- **Nemotron Specialized:** the first rows of one subset of each source (137 real rows) are converted with `general_to_part_v1`,
  laid out as a stream worker leaves them, and run through the real `run_shards.py --require-lineage`.
- **commitpackft:** the 500-row `cadj-commits` sample of `../2026-12-16-starcoder-lineage` (sha256 `ce7aba1b…`, 11 distinct real
  licences, among them `unknown`) goes through `shard_writer.source_lineage` and the release check's lineage step. Its text is built
  from file contents the part does not keep, so it cannot be converted again.

| Licence of every row | No value check | First regex | This commit |
|---|---|---|---|
| as the source is | passes | passes | passes |
| `null`, `""`, `"   "`, U+200B | passes | refused | refused |
| U+0000 (NUL), U+061C, U+034F | passes | passes | refused |
| U+3164 (Hangul filler) | passes | passes | refused |

Passes means each Nemotron pack's `run_shards.py` exits 0 and commitpackft's lineage check reports no problem. Refused means exit 1
for each pack, and `license is not a non-empty text` for commitpackft.

## Real licences are not refused

`real_licences_all_subsets.py` reads the first rows of every subset of the three Nemotron Specialized sources (15 subsets, 717 rows)
and runs the rule on them. No subset has a problem (`real_licences_all_subsets.log`). Their licences are:
- `cc-by-4.0`;
- `cc-by-sa-4.0,gfdl`;
- `cc-by-4.0, additional information: MIT`.

## Tests

`test_v3_pa001_a_required_licence_is_a_non_empty_text` has one case per source. It accepts 6 real or near-real licences and
refuses 22 values: null, non-text values, white space, format characters, NUL, U+061C, U+034F, the Hangul fillers and the braille
blank. It fails on all four sources without the check. The six weakened versions of the check in `mutation.txt` all fail it,
including the first regex.

On main `4b0e5aa5` without and with this branch's files (one laptop, CPU; `tests.txt`). The finish and leak tests
(`test_finish_data_a.py`, `test_leak_check.py`) are left out, as Team 1 holds them until #1990 is settled:

| Suite | main | main with this branch |
|---|---|---|
| `teams/01-data-a/shards/tests` | 739 passed, 4 skipped | 756 passed, 4 skipped (the 17 tests #2169 adds) |
| `teams/01-data-a/pipeline/tests` | 1061 passed, 9 skipped | 1061 passed, 9 skipped |

The 21 other test files that import the shard code (Teams 1, 2, 3, 5, 6, 8, 9, 12) gave the same results as on main with the first
value check (`90a0c951`). They do not reach a licence value and were not run again for this commit.

## Speed

The check runs inside the existing per-row loop of `lineage_problems`; the commit adds no loop over rows. `timing_lineage_problems.py`,
100,000 rows, best of 3 (`timing.txt`):

| No value check | First regex | This commit |
|---|---|---|
| 0.523 s, 0.529 s | 0.552 s, 0.553 s | 0.564 s, 0.574 s |

CUDA sync check: not applicable (no device code).
