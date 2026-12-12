# Clean stage: two exact fast paths in cleaner v1.5 (12 Dec 2026)

Team 1 measured where the clean stage spends its time with MinHash off, the setting of the run of record (#1582). Two rules
were a large share of the stage on their packs. Both spend it on a per-character Python loop that cannot change the result on
almost every document. Each now skips that loop when a check made in C proves the result in advance. The
cleaned text, the actions and the rule counts are the same bytes as before.

## Where the time goes

Wall time per rule, cleaner only (`rule_times.py`), cleaner pin `caabce25`, 4,000 documents of each sample part, Windows
laptop, one process. Mean of two runs.

| Pack | Clean time | Largest rule | Its share |
|---|---|---|---|
| en-dclm | 9.4 s | DA-D3-003 | 17% |
| ind-hi-fw2 | 9.1 s | DB-A6-019 | 39% |
| sci-finepdfs | 56.7 s | shared F1 (`f1_rule.py`) | 38% |
| code-python | 4.6 s | shared F1 (`f1_rule.py`) | 41% |
| math-finemath | 20.5 s | DA-C1-001 | 21% |

## The two changes

**DA-D3-003** (en-dclm, en-fineweb-edu, en-nemotroncc, en-nemotroncc-synth) drops a line when more than half of its letters
are non-Latin. It looked up every letter of every non-ASCII line, and in English text almost every line with a curly quote
or a dash is non-ASCII. A non-Latin letter is a non-ASCII character. So a line with N non-ASCII characters and A ASCII
letters has at most N non-Latin letters, among at least A plus that many letters. More than half needs more than A, so a
line with N ≤ A is never dropped. Both counts are made in C (`str.encode`, `bytes.translate`). The loop now runs only on
the lines this cannot settle.

**DB-A6-019** (ind-hi-fw2, ind-hi-sangraha-s) drops a document with a word that mixes Latin and Cyrillic letters. It looked
up the Unicode name of every character of every word. A word can hold a Cyrillic letter only if the text has one. The rule
now first searches the text once for any character whose Unicode name starts with CYRILLIC, the same test the loop makes.
When there is none, it returns False, as the loop would. The character class is built once per process, from the same
`unicodedata` the loop reads, in about 0.3 s.

## Same result

| Check | Result |
|---|---|
| `process_part` (run-of-record settings) on 20,000 rows of 8 packs, 2 runs each, old and new cleaner | output part and report (timing fields removed): same sha256 on every pack |
| Both rules, old and new, on every document of every sample part of the 6 packs they run on (`rule_equivalence.py`) | 0 of 449,269 documents differ: DA-D3-003 on 426,508 (it changes 1,168 of them), DB-A6-019 on 22,761 (it drops 26) |
| `spec_v1_5/tests/test_fast_paths.py`: hand-made edge cases, 30,000 random texts from nine scripts, every Cyrillic character | pass |

## Speed

Clean time per pack, cleaner only, same 4,000 documents, mean of two runs:

| Pack | Before | After | Faster |
|---|---|---|---|
| en-dclm | 9.4 s | 7.6 s | 1.24x |
| en-nemotroncc | 7.9 s | 6.7 s | 1.18x |
| ind-hi-fw2 | 9.1 s | 6.4 s | 1.43x |

The two rules alone, on every sample document of their packs (`rule_equivalence.py`): DA-D3-003 78.7 s to 9.1 s (8.6x), DB-A6-019 28.4 s to 4.7 s (6.1x). On Linux (Python 3.12.15, one run, `smitasasindran`'s check on #1849) the same two runs gave 7.2x and 2.7x. Packs where
neither rule runs do not change. With `process_part` the whole stage was 1.19x on en-dclm and 1.16x to 1.20x on the two
Hindi packs. The laptop's noise there is about ±20%: a control pack moved 0.81x. So read the cleaner-only numbers above. A Linux rerun of `bench_clean.py` gives the stage numbers for the job request.

## Not done

The shared F1 rule is the largest cost on code and science packs. Its prose regexes start with a lookbehind or `\b`, so
Python's regex engine tries a match at every position. A gate on the phone pattern's required `\d{3}[ .-]\d{4}` skips
about 60% of sci-finepdfs documents. It saves only about 5% of that pack's clean time. The street-word gate passes 98% of
documents. A real speed-up there needs the patterns rewritten, which is a larger change with its own review.

## Commands

```
python rule_times.py <clean.py> <slice.parquet> ...
python bench_clean.py <repo> <sample root> <out> --rows 20000 --packs en-dclm,...
python rule_equivalence.py <old clean.py> <new clean.py> <part.parquet> ...
python -m pytest teams/01-data-a/spec_v1_5/tests/test_fast_paths.py
```
