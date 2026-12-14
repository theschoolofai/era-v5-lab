# T01: two failing-first tests of the pinned cleaner (13 Dec 2026)

The clean job fails the whole part when `clean()` raises (`teams/01-data-a/pipeline/clean_job.py`, it writes
`failure.json` and stops), and the stream ends a stage that makes no progress for 1,800 s
(`teams/02-data-b/pipeline/stream_v1.py`). Every retry meets the same document, so the part is lost. Cleaner v1.5 has
one document of each kind (#1952).

What changed: two new files in `teams/01-data-a/pipeline/tests/`. Both load the cleaner that
`teams/01-data-a/pipeline/clean.json` pins and check its sha256 in `setUpClass`, so they follow the pin. Each failing
test is marked `@unittest.expectedFailure`; its controls are not.
- `test_pinned_cleaner_no_raise.py`: Telugu documents of 200 or more words, none over 2 characters (300 two-digit
  numbers; the 43 Telugu letters, 7 times), on `ind-te-fw2` and `ind-te-sangraha-s`. `DB-D4-012` computes `max()` over
  the words longer than 2 characters, finds none, and raises `ValueError`. Controls: the same documents with one word
  of 6 characters, and the first 199 numbers.
- `test_pinned_cleaner_go_header_time.py`: a Go file with 1,500 blank lines after `package main`, on `code-go`, run in a
  child process with a 30 s deadline. `DA-E1-001`'s `^\s*(?://|/\*|\*)?\s*` backtracks over the run of blank lines.
  Control: the same file with 100 blank lines.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1), on main at `0863fad3` with the two files.

| Run | Result | Time |
|---|---|---:|
| the 2 new files ([`run.txt`](run.txt)) | 2 passed (the controls), 2 xfailed | 30.55 s |
| each marked test called directly ([`messages.txt`](messages.txt)) | Telugu: `clean()` raised on 4 of 4 documents; Go: still running after 30 s, the control took 0.2 s | |
| the 2 new files with the two one-line fixes below, pinned in `clean.json` ([`flip.txt`](flip.txt)) | 2 unexpected successes, 2 passed | 0.88 s |
| `teams/01-data-a/pipeline/tests` ([`tests.txt`](tests.txt)) | 1098 passed, 11 skipped, 2 xfailed, 0 failed | 515.75 s |

The fixes in [`flip.txt`](flip.txt) are #1952's suggestions, not part of this change:
`max(..., default=0)` in `DB-D4-012`, and `[ \t]*` in place of both `\s*` in `DA-E1-001`. When the pin moves to a
cleaner with them, both marked tests become unexpected successes (failures in pytest), so that change removes the marks.

## Speed

| Stage | Time |
|---|---:|
| the Go test on main: its child process runs until the 30 s deadline | 30 s |
| both files with the fixes ([`flip.txt`](flip.txt)) | 0.88 s |

- **No Python loops over rows, documents, tokens or pairs:** yes. No pipeline code changes. The tests loop over their
  own documents (5 Telugu texts on 2 packs, 2 Go files) and, in a setup check, over each document's adjacent words.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): no sync hits; the two loops above.
- **Sync check:** not applicable, no GPU code. TODO on CUDA: not run.
