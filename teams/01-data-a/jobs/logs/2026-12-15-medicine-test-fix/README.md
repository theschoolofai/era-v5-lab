# The medicine replacement test checks the swap byte for byte (15 Dec)

`tests/audit/test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet` swaps the two code-go medicines
(`DA-A6-004` for `DA-A6-001`, `DA-E4-011` for `DA-E4-005`) into `spec_v1_1/sheets/specv1_1.md` with
`audit/medicine_replacement_check.py`. It then asserted that the diff of the sheet has exactly 3 hunks ("all inside the two
cards"). On main it fails with `assert 2 == 3`.

## Why it fails

The count of hunks depends on how far apart the changes inside a card are, not on whether they stay inside the cards.

| Commit | Sheet sha256 | Changed lines of the swap (old sheet) | Hunks | Test |
|---|---|---|---|---|
| `57557cc6`, the test's own commit (22 Nov, on #845's branch) | `fa5df1ce` | 884, 908 (card 1); 1940, 1946 (card 2) | 3 | 8 passed |
| `cbbd2664`, #845 merged (27 Nov) | `8b5835ef` | 921, 923 (card 1); 1981, 1987 (card 2) | 2 | `assert 2 == 3` |
| `e4eb028a`, main today | `0c70fd57` | 921, 923 (card 1); 1981, 1987 (card 2) | 2 | `assert 2 == 3` |

#767 (merged 24 Nov, into #845's branch on 25 Nov) put `DA-A6-004`'s code into the `DA-A6-001` card of the sheet. The swap
now only adds two comments to that card (three lines), two lines apart, so they fall in one hunk. Every changed line is still
inside the two cards (lines 906 to 960 and 1954 to 2020 on main), and both cards change. The checker, the code-go report and
the test file are the same on all three commits.

The count also passes a broken swap: with main's test, a changed heading outside the cards and an added newline at the end of
the sheet both pass, because each adds the third hunk it counts (`breaks.txt`).

## The fix (this test file only)

The hunk count is replaced by two checks, each with a message that says what went wrong:

- the sheet with the code of the two cards cut out is the same before and after the swap, byte for byte;
- each of the two cards holds the report's code (`card_problems`): every line of it, in order, except four. `RULE_ID` is the
  replaced rule's, `STATUS` is the replaced card's, the `REPLACES` line is gone, and `SPEC_PACKS` holds the report card's set,
  written out. A failure names the card and what is wrong.

A check that the card only changed would pass a swap that adds a line to the report's code, and would fail once the sheet
already holds a medicine in full. A check against an expected copy built with the checker's own replacements would fail on a
correct report: a card whose `STATUS` is not `PROPOSAL`, or whose `SPEC_PACKS` is computed from a `SCOPE`. Two more tests, on
the made-up cards, check `card_problems` itself: it takes a computed `SPEC_PACKS` and a `STATUS` of `ADOPTED`, and it finds an
added line, a kept new ID, a kept `REPLACES` line and an unswapped card.

`import re` is dropped (it was used only by the count). The sheet and the checker are not changed. A separate commit
(`31706fd6`) updates the text of the code-go report: `DA-A6-004` is marked as adopted through #767. Its code blocks, which
the tests read, are unchanged.

## Evidence

| File | What |
|---|---|
| `history.txt` | main's test and this branch's, on the files of `57557cc6`, `cbbd2664` and `e4eb028a` |
| `breaks.py`, `breaks.txt` | the unbroken copy, six deliberate breaks of the swap and two correct changes of the code-go report, each in a temporary copy; a break counts as caught only when pytest exits 1. For each failure the log gives the line of the test that failed and the message it reported |
| `tests.txt` | `teams/01-data-a/tests/audit` and the medicine test alone (verbose): the fix in a checkout, then main and the fix in an export |
| `grep_audit.txt` | the speed rule's static grep on the changed file |

`breaks.py`, by version of the test (9 cases: the unbroken copy and the two report changes must pass, the six breaks fail):

| Test | As expected | Wrong on |
|---|---|---|
| this branch (checkout and export) | 9 of 9 | none |
| `2a3d2f6b` (the card against an expected copy) | 7 of 9 | both report changes fail |
| `32968cf0` (the card only changed) | 8 of 9 | a line added to the report's code passes |
| main (the hunk count) | 5 of 9 | fails the unbroken copy and the `STATUS` change; passes a changed heading and an added newline |

Main's row is the count of hunks, so it tells nothing about the breaks it fails. It passes the computed `SPEC_PACKS` only
because the added `SCOPE` line makes a third hunk.

## Commit 4 (smitasasindran's review of `7ddcf5a4`)

`card_problems`' `rest` dropped every line that starts with one of the four card names, and `value()` reads only the first
`NAME = "..."` line, so a second `STATUS` or `RULE_ID` line in a card passed. `rest` now keeps each card line in its place as
its name, and drops only `REPLACES`: a card must carry the same card lines as the report's, in the same places, once each.
The checker's `in_place` edits those lines where they stand, so a correct swap passes. The card-check test on the made-up
cards gains two cases, a second `STATUS` line and a second `RULE_ID` line (it fails on `7ddcf5a4`'s `rest`), and `breaks.py`
adds a seventh break, a second `STATUS` line added to the card ([`breaks.txt`](breaks.txt), [`tests.txt`](tests.txt); exports of `7ddcf5a4`):

| Test | the medicine test | `breaks.py`, 10 cases |
|---|---|---|
| `7ddcf5a4` | 10 passed | 9 of 10: the second `STATUS` line passes |
| this commit | 10 passed | 10 of 10 (5.22 s) |

`teams/01-data-a/tests/audit` with this commit: 290 passed; the one failure, the rollover test of `check_shard.py`, is the
export's (no `.git`, so an empty `created_by`), not this file's.

## Speed and tests

One laptop, CPU. Tests only; no pipeline code changes. Each run with an empty bytecode cache (a new `PYTHONPYCACHEPREFIX`
folder), its output saved to the logs here. Main and the fix are compared on an export of main `e4eb028a`, the fix being this
branch's test file and code-go report; the fix is also run in a checkout of this branch.

| Run | main (export) | with the fix (export) | with the fix (checkout) |
|---|---|---|---|
| `python3 -m pytest teams/01-data-a/tests/audit -q -rfE --tb=line -p no:cacheprovider` | 2 failed, 287 passed in 27.37 s | 1 failed, 290 passed in 24.22 s | 291 passed in 31.49 s |
| the medicine test alone | 1 failed, 7 passed in 0.50 s | 10 passed in 0.41 s | 10 passed in 0.45 s |
| `python3 teams/01-data-a/jobs/logs/2026-12-15-medicine-test-fix/breaks.py` | 5 of 9 as expected, exit 1, 12.25 s | 9 of 9 as expected, exit 0, 10.96 s | 9 of 9 as expected, exit 0, 11.11 s |

The differences in time are run-to-run noise: the audit tests used 22.4 to 22.6 s of user CPU time in all three. The change
adds no measurable time.

The export's other failure, `test_check_shard.py::test_a_real_rollover_run_passes`, is the same on main and with the fix: its
manifest check reports `created_by is a full git commit hash` and `no empty or placeholder values`, as the export has no `.git`.
It passes in the checkout.

No Python loop over rows, documents or tokens: the new loops run over a card's lines, the report's two cards, the made-up
cards, and the sheet before and after the swap, inside the test. No GPU code, so there is no CUDA sync check.
