# Gold refresh for #1779: the second reader's four decisions (12 Dec 2026)

Item 2 of [#1779](https://github.com/theschoolofai/era-v5-lab/issues/1779) raised four gold documents that cleaner v1.5
changes. Team 1's second reader, who is not a gold reader of these documents and did not raise them, read all four on
11 Dec ([#1779 comment](https://github.com/theschoolofai/era-v5-lab/issues/1779#issuecomment-7622393996)). The Data A
lead asked for each decision to go into `gold_notes.csv` at the next gold refresh, and for the harm tests of both packs
to run again. This folder holds that run.

## What changes

| File | Change |
|---|---|
| `gold/gold_notes.csv` | 4 rows, one per decision: math-finemath `2d328b828fa97706` kept; sci-finepdfs `4b958ac1f45443b5` removed (C7), `920855df51f37db8` removed (C8), `d0a0a41263e845f5` removed (C8) |
| `gold/sci-finepdfs_gold.csv` | the 3 removed documents leave the gold set: 202 to 199 rows. The other rows are byte for byte the same (CRLF kept). |
| `gold/gold_manifest.csv` | `gold_notes.py --record` for the two packs, run before the removal: 56 math-finemath and 178 sci-finepdfs documents that were in the gold files but not in the manifest (they joined the gold sets on 31 Oct and 1 Nov). Without them the check could not see `4b958ac1f45443b5` leave. The tool dates the new rows 2026-12-12, the day they were recorded. |
| `gold/math-finemath_gold.csv` | unchanged: its one document is kept |

## The three removed documents

Each was in the gold set because its two gold readers (`jssunil`, `patilvijay23`) labelled it clean. In the second-reader
check of cleaner v1.5 (#1752), the sci-finepdfs reader (`TEJASKUMAR-REDDY-J`, 9 Dec) found each one not clean apart from
the cleaner's change: `doc_clean` is `no` on rows 1, 3 and 4 of the
[sheet](https://github.com/aneeshads/era-v5-lab/issues/2#issuecomment-7558010043). That reader says the reading was
AI-assisted. Team 1's second reader (`aneeshads`, 11 Dec) read the whole texts and agreed. The reasons in
`gold_notes.csv` cite lines of the gold text.

[`check_removed_docs.py`](check_removed_docs.py) checks those lines on the pack text. It first checks that each text's
sha256 starts with its `doc_id`. 11 of 11 checks pass ([`check_removed_docs.log`](check_removed_docs.log)). The script
checks the facts the reasons cite; whether they make a document unfit for gold is the readers' judgment.

| Document | Code | What the lines show |
|---|---|---|
| `4b958ac1f45443b5` | C7 | references [37] to [93] are missing (line 244 is [36], line 246 is [94]); three figures are only captions ending in `(image-url)` (lines 120, 126, 154); the article history appears twice (lines 10 to 14 and 18 to 22); `\textsuperscript` or `\textbf` is left on 11 lines |
| `920855df51f37db8` | C8 | the two columns of Results and Discussion are spliced: sentences break off and go on with another point inside lines 59 and 63; line 67 stops mid-sentence, and line 69 starts in lower case |
| `d0a0a41263e845f5` | C8 | the structure drawings are lost: bare structure labels at lines 19 and 21, and a LaTeX align block of atom labels only at lines 179 to 192; line 230 cuts "concentration" into `concentra6.34`; in the appendix table the Fat column gives 0.11 for a row named 15% fat (line 322) and 0.01 for one named 1.4% fat (line 325) |

## Gold harm

Every rule of the pack alone and `clean()` on the gold documents, with main's `harmtest/harm_test.py` (`4dcc04bf…`): the
per-pack loop of [`2026-12-07-v15-preflight/harm_v1_4_v1_5.py`](../2026-12-07-v15-preflight/harm_v1_4_v1_5.py), for these
two packs only ([`gold_refresh_harm.py`](gold_refresh_harm.py)). Cleaner: main's `spec_v1_5/clean.py` (`caabce25…`).

| Pack | Gold documents | Limit | `clean()` on main's gold | `clean()` on this PR's gold | Rules alone not passing |
|---|---:|---:|---|---|---|
| math-finemath | 86 | 1 | 1 changed, 1 dropped: FAIL | the same: FAIL | none, before and after |
| sci-finepdfs | 202 to 199 | 2 to 1 | 4 changed, 1 dropped: FAIL | 1 changed, 1 dropped: FAIL | `DA-C7-004` (3 documents) before; none after |

- **math-finemath:** the refresh changes nothing. The two documents are `2d328b828fa97706` (`DA-A8-001`) and
  `0f119a596e8b7f63` (dropped by `DA-C9-003`), as #1763 recorded.
- **sci-finepdfs:** with 199 rows the limit falls from 2 documents to 1. No rule alone fails at the new limit. `clean()`
  still affects 2 documents: `eb6ad9726f2d7ddd` (`DA-C7-004`, a gold contradiction listed in `specv1_3.md`) and
  `b6fd81dbf90b0d17` (dropped by `DA-C7-005`; #1779 item 1 narrows that rule so that it keeps this document).
- **With #1779's cleaner change:** on this gold, the cleaner of `aneeshads/g1-c7-005-narrowed` (`5bd81fdd…`, not on main)
  passes sci-finepdfs: `clean()` changes 1 document (`eb6ad9726f2d7ddd`), limit 1
  ([`harm_c7_005_branch.log`](harm_c7_005_branch.log)). math-finemath is the same as on main.

## The gold-notes check

[`gold_notes_check.txt`](gold_notes_check.txt): math-finemath passes before and after. sci-finepdfs reports the same 2
problems before and after: `192aba9b7f84e8ca` and `eee25e81417bc1b7` left the gold set on 31 Oct (`880258f7`) with no
note. This PR adds no note for them, because the reason is for that gold update's readers to give. The refresh adds no
problem.

## Tests

```
python3 -I teams/01-data-a/tests/tools/test_gold_notes.py
```

9 tests, OK ([`tests.txt`](tests.txt)). No test reads the team's real gold files.

## Runs

All from the repository root, on one laptop, CPU only. `PACKS` is the folder with the sample packs `math-finemath.parquet`
(`99aec0d9…`) and `sci-finepdfs.parquet` (`5a3228b7…`), the files of the v1.5 preflight's `input_packs.sha256`.

```
/usr/bin/time -p python3 -I -B teams/01-data-a/jobs/logs/2026-12-12-gold-refresh-1779/gold_refresh_harm.py --repo . --cleaner teams/01-data-a/spec_v1_5/clean.py --gold-dir teams/01-data-a/gold --pack math-finemath="$PACKS/math-finemath.parquet" --pack sci-finepdfs="$PACKS/sci-finepdfs.parquet" --out out/harm_refreshed.json
```

| Run | Wall time (`real`) | Log |
|---|---:|---|
| main's cleaner, main's gold | 2.47 s | [`harm_main.log`](harm_main.log) |
| main's cleaner, this PR's gold | 2.10 s | [`harm_refreshed.log`](harm_refreshed.log) |
| `g1-c7-005-narrowed` cleaner, this PR's gold | 2.01 s | [`harm_c7_005_branch.log`](harm_c7_005_branch.log) |

The line check, on the sci-finepdfs pack only (1.16 s, [`check_removed_docs.log`](check_removed_docs.log)):

```
/usr/bin/time -p python3 -I -B teams/01-data-a/jobs/logs/2026-12-12-gold-refresh-1779/check_removed_docs.py --pack "$PACKS/sci-finepdfs.parquet"
```

## Files

| File | What it is |
|---|---|
| [`gold_refresh_harm.py`](gold_refresh_harm.py) | the harm run above; IDs and counts only |
| [`harm_main.log`](harm_main.log), [`harm_refreshed.log`](harm_refreshed.log), [`harm_c7_005_branch.log`](harm_c7_005_branch.log) | the three runs |
| [`check_removed_docs.py`](check_removed_docs.py), [`check_removed_docs.log`](check_removed_docs.log) | the line check of the three removed documents; IDs, line numbers and PASS or FAIL only |
| [`gold_notes_check.txt`](gold_notes_check.txt) | `gold_notes.py` on both packs, before and after |
| [`tests.txt`](tests.txt) | the test run |
