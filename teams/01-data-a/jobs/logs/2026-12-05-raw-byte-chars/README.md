# Raw-byte characters and the cleaner (#1444, point 2), 5 Dec 2026

#1444 (finding 4) found that the characters p1536 can only write as raw bytes are mostly text-quality problems,
not words:
- the zero-width space `U+200B`;
- `U+202F` in Nepali;
- C1 controls (`U+0080`–`U+009F`) from Windows-1252 text;
- Vedic signs in Sanskrit.

Whether the cleaner strips or maps them is Team 1's and TSAI's call. This folder measures them, before and after cleaner
v1.3, and asks TSAI how to treat each one. No cleaner, pipeline or pack-table file changes here.

## Inputs

| Input | Pin |
|---|---|
| Tokenizer sample v0: 38 packs, 86 parts, 1,444,766 documents | the parts of `teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json` (sha256 `7fd647c8…`), each part matched by sha256 |
| Gold sets | `teams/01-data-a/gold/*_gold.csv` and `teams/02-data-b/gold/*_gold.csv`, read against the week-1 pack files `<pack>.parquet` that the harm tests read (`spec_v1_3/scripts/run_current_harm.py --packs`) |
| Nepali | FineWeb-2 `data/npi_Deva/train/000_00000.parquet` at `af9c1333` (row groups 0 and 1748 of 3,496, read by HTTP range); IndicCorpV2 `data/ne.txt` at `2d7285e6` (eight 1 MiB ranges, cut to whole lines). These are `ind-ne-fw2` and `ind-ne-indiccorp` in `source_list_v1_files*.csv` |
| New IndicCorp packs | IndicCorpV2 at `2d7285e6`, the files `source_list_v1_files.csv` lists: `pa.txt`, `ne.txt`, `as.txt`, `mai.txt`, `gom.txt`, `bd.txt` (brx), eight 1 MiB ranges each, cut to whole lines (one `gom.txt` range lies inside a line longer than 1 MiB and is read on to 2 MiB); `dg.txt` (doi), the whole file (1.4 MB) |
| Cleaner v1.3 | `teams/01-data-a/spec_v1_3/clean.py`, sha256 `5136c82d1fdd663f…`. The runs loaded a copy with the same sha256. On sample v0's 38 packs, v1.4 (#1450) gives byte-identical output |
| Code | main `26d9855d`; scripts `count_raw_byte_chars.py` (`c2a8eb27…`), `count_after_clean.py` (`5df4f6b6…`), `c1_vedic_gold.py` (`e9e352eb…`), `gold_exposure.py` (`75cc4cd8…`), `nepali_sample.py` (`5a943375…`), `nepali_nnbsp_context.py` (`6c8ba310…`), `zwsp_contexts.py` (`84658fcd…`), `range_read.py` (`3267684a…`), `joiner_trace.py` (`53ba9a31…`) |

**Range reads.** `nepali_sample.py`, `nepali_nnbsp_context.py` and `zwsp_contexts.py` read the HTTP ranges through
`range_read.py`, as in #1491:
- every answer must give the file's size as the source list's bytes, and be a 206 whose range starts at the byte asked;
  an answer longer than the range asked stops the run;
- every byte received counts against the run's download cap, including the bytes of a request that breaks;
- a short read or a network error is asked again for the bytes still missing, up to three requests a range;
- a range that is still short, a window with no whole line in 16 MiB, or text that is not UTF-8 stops the run with the
  file and the byte offset: the script prints `FAILED`, writes no result and exits 1. Nothing is skipped or replaced.

## Results on sample v0

`raw_byte_chars_sample_v0.json` has the raw counts per pack (`U+200B`, `U+202F`, C1, and for reference `U+FEFF`, `U+00AD`,
`U+2060`, ZWNJ and ZWJ). `after_clean_v13.json` has the counts before and after `clean()` on the 7,310 documents that hold
`U+200B`, `U+202F`, a C1 control, ZWNJ or ZWJ (3,018 of them hold one of the first three).

| Character | Raw: docs / chars | Left after v1.3 | Where it is left |
|---|---:|---:|---|
| `U+200B` | 2,357 / 10,583 | 1,453 | cadj-stackexchange 469, **ind-hi-indiccorp 435**, cadj-notebooks 137, code 362 (python 125, js-ts 124, cpp 53, java 39, rust 12, go 9) |
| `U+202F` | 97 / 695 | 649 | **en-dclm 365**, code-js-ts 103, cadj-stackexchange 80, math-finemath 45, sci-finepdfs 40 |
| C1 controls | 574 / 20,849 | 17,486 | **math-finemath 17,188**, code-js-ts 107, cadj-notebooks 50, code-go 47, ind-hi-indiccorp 39 |

What v1.3 already does:
- **The A1 rules remove `U+200B`** in English (`DA-A1-004`, 6,168 → 0), math (`DA-A1-005`, 2,112 → 0) and science
  (`DA-A1-006`, 766 → 0), and in part in code (`DA-A1-001`). There is no A1 rule for Hindi, and `ind-hi-indiccorp` keeps
  435 of its 449. The Marathi and Telugu A1 rules (`DB-A1-001`, `DB-A1-002`) remove it too.
- **`U+202F` has no rule.** Only math (90 → 45) and code-cpp (1 → 0) lose any, as a side effect of other rules.
- **Our Malayalam and Kannada packs** (FineWeb-2, sangraha) hold no `U+200B`. #1444's counts for those languages come from
  IndicCorpV2 files that are not corpus packs.

## ZWNJ and ZWJ: v1.3 already changes them in six packs

Every sample-v0 document that holds a joiner is in the selection (the counts before `clean()` equal the raw whole-sample
counts), so these are whole-sample numbers. They are counted on the same documents before and after, leaving out the
documents `clean()` drops.

| Pack | ZWNJ (`U+200C`) | ZWJ (`U+200D`) |
|---|---:|---:|
| ind-hi-indiccorp | 571 → 571 | **11,211 → 11,171** |
| en-dclm | 43 → 35 | 38 → 35 |
| math-finemath | 17 → 7 | 22 → 22 |
| code-java | 47 → 27 | 20 → 0 |
| code-go | 5 → 0 | 22 → 17 |
| code-js-ts | 24 → 22 | 40 → 38 |

Every other pack keeps both counts.

**Which rules, and how.** `joiner_trace.py` replays `clean()`'s loop one rule at a time on the 375 sample-v0 documents of
Team 1's packs (English, code, math, science) that hold a joiner; its result equals `clean()` on all 375. Where a rule's
output holds fewer joiners, it aligns the rule's input and output and sorts each lost joiner into a **strip** (removed on
its own, the characters on both sides kept) or a **span** (removed with the text next to it).

| Pack | Rule | What the rule removes | ZWNJ / ZWJ removed (documents) |
|---|---|---|---:|
| code-java | `DA-E4-009` | licence-header comment blocks | 20 / 20 (20) |
| code-go | `DA-E4-005` | licence-header comment blocks | 5 / 5 (5) |
| code-js-ts | `DA-E4-007` | licence-header comment blocks | 2 / 2 (2) |
| en-dclm | `DA-D3-003` | lines whose letters are mostly non-Latin | 8 / 3 (4) |
| math-finemath | `DA-D3-005` | lines mostly in another script (Cyrillic, Indic, CJK, Arabic …) | 10 / 0 (6) |
| ind-hi-indiccorp | `DB-C1-018` | the "Also Read - …" link at the end of a document | 0 / 40 (26), traced below (#1463) |

- **No joiner is stripped.** Every one leaves together with text the rule removes on purpose (whole lines or comment
  blocks).
- **`en-nemotroncc` and `en-nemotroncc-synth` keep all their joiners** (274 ZWNJ and 658 ZWJ; 116 and 220).
- **Dropped documents** take their joiners with them: 10 Team 1 documents, 5 ZWNJ and 7 ZWJ (`DA-E1-001`, `DA-E1-004`,
  `DA-D4-001`, `DA-C3-001`, `DA-C3-003`, `DA-B4-010`).

**The Indic and code-adjacent packs (#1463).** `clean()`'s rule list, replayed one rule at a time on the 4,014 sample-v0
documents (train and heldout) of the 22 Indic and 3 code-adjacent packs that hold a joiner, equals `clean()` on all of
them. Counts are on kept documents.

| Pack | Documents with a joiner | ZWNJ | ZWJ | Documents changed |
|---|---:|---:|---:|---:|
| ind-hi-indiccorp | 3,946 (74 dropped) | 571 → 571 | 11,211 → 11,171 | 26 |
| ind-te-fw2 | 6 | 51 → 51 | 0 → 0 | 0 |
| ind-hi-fw2 | 3 | 0 → 0 | 35 → 35 | 0 |
| ind-or-fw2 | 2 | 4 → 4 | 0 → 0 | 0 |
| ind-kn-fw2 | 1 | 13 → 13 | 0 → 0 | 0 |
| ind-ml-fw2 | 1 | 0 → 0 | 1 → 1 | 0 |
| ind-mr-sangraha-v | 1 | 0 → 0 | 1 → 1 | 0 |
| cadj-commits, cadj-notebooks, cadj-stackexchange | 54 | 47 → 47 | 85 → 85 | 0 |

The other 15 Indic packs hold no joiner in sample v0.
- **Only `DB-C1-018` changes a joiner.** In 26 documents it removes the "Also Read - …" link at the end (the last 81 to
  136 characters, on one line), and the 40 ZWJ inside the link's title go with it: 38 after a virama, 2 between two
  letters. None is removed on its own.
- **The kept text keeps every joiner it had.** It ends at `.` (20 cuts), `U+0964` (5) or `U+0949` (1), so no conjunct or
  half form changes in it, and no native reader is needed for this rule's joiners.
- **Each rule run alone on the raw text** leaves the joiners as they are, except `DB-C1-018` (63 ZWJ: the same 40, and 23
  in documents the pipeline drops anyway). No rule adds a joiner.
- **The 74 dropped documents** hold another 11 ZWNJ and 237 ZWJ, dropped whole by six rules (`DB-C3-025` 166 of the ZWJ).
- **Cuts to check** (code-point offsets in the raw text, train part): `fe47c62ced3689d6` cut 305–405, ZWJ at 383;
  `55a94f7c33e1ae9c` cut 316–419, ZWJ at 330 (between two letters); `74710d2f4ab6b9cd` cut 215–331, ZWJ at 264 and 293;
  `50d31f7adec56130` cut 253–375, ZWJ at 288, 323 and 335.
- **`DB-C1-018` stays as it is** (#1463): exempting the joiners from it would leave stray joiners at the end of the kept
  text.

So every joiner change v1.3 makes on sample v0 is traced, and none is a strip. The joiner check for a new rule is two
counts (#1463): strips, which must be 0 (v1.3 gives 0 on every pack), and joiners that leave with removed text or a
dropped document, which are reported.

## Where `U+200B` sits in the Indic packs

`zwsp_contexts.json` gives each `U+200B` one context, the first that applies: in a run (next to another `U+200B`), at the
start or end of the document, after a space, before a space, between two characters of the same Indic script, or other.
It lists every one that comes after a virama by document and character offset, with no text.

| Pack | Sample | `U+200B` (documents) | Run | Start / end | Space left / right | Same script (after a virama) | Other |
|---|---|---:|---:|---:|---:|---:|---:|
| ind-hi-indiccorp | sample v0 | 449 (270) | 248 | 29 / 4 | 93 / 20 | 52 (1) | 3 |
| ind-hi-sangraha-v | sample v0 | 5 (2) | 0 | 0 / 0 | 0 / 5 | 0 | 0 |
| ind-bn-sangraha-v | sample v0 | 4 (1) | 4 | 0 / 0 | 0 / 0 | 0 | 0 |
| **ind-doi-indiccorp** | whole file, 6,167 documents | 731 (353) | 194 | 1 / 0 | 1 / 0 | **535 (530)** | 0 |
| ind-pa-indiccorp | 8 ranges, 12,143 documents | 113 (53) | 112 | 0 / 0 | 0 / 0 | 1 (0) | 0 |
| ind-brx-indiccorp | 8 ranges, 16,313 documents | 54 (25) | 54 | 0 / 0 | 0 / 0 | 0 | 0 |
| ind-ne-indiccorp | 8 ranges, 14,306 documents | 16 (11) | 10 | 3 / 2 | 0 / 1 | 0 | 0 |
| ind-mai-indiccorp | 8 ranges, 19,345 documents | 4 (3) | 2 | 0 / 0 | 0 / 2 | 0 | 0 |
| ind-gom-indiccorp | 8 ranges, 20,621 documents | 6 (6) | 0 | 0 / 1 | 2 / 1 | 2 (0) | 0 |
| ind-as-indiccorp | 8 ranges, 12,105 documents | 1 (1) | 0 | 0 / 1 | 0 / 0 | 0 | 0 |

No other Indic pack of sample v0 holds a `U+200B`. Two more sit after a virama in a context that comes earlier in the
order (a run, the end of the document, or a space after it): 1 in Dogri and 1 in Nepali (`after_virama_any_context` in
the JSON, which counts them but does not list them). So 533 follow a virama in all: Dogri 531, Hindi 1, Nepali 1.

- **Hindi:** 52 sit between two Devanagari characters and 1 after a virama, the same as the counts on #1463. (The run
  and space numbers differ from those only in the order the contexts are applied.) The one after a virama is
  document `ee4e0a1629d4d751` (sample v0 folder `Part_1`), character offset 325. A Hindi reader decides: delete it, or
  make it ZWNJ.
- **Dogri uses `U+200B` after a virama.** 530 of its 731 sit there, in 326 of 6,167 documents (5.3%). There it stops the
  virama from joining the next consonant into a conjunct, the job ZWNJ (`U+200C`) does, so deleting it would change how
  those words render. A rule must keep these, or map them to ZWNJ if a Dogri reader agrees.
- **Punjabi and Bodo:** almost all are runs (112 of 113, and 54 of 54). Deleting a run, or a `U+200B` at a document edge
  or next to a space, changes no word, unless it follows a virama (above).
- **Between two letters elsewhere:** 1 in Punjabi and 2 in Konkani. These need a reader, like Hindi's 52.

## C1 controls are mostly broken UTF-8, not cp1252 quotes

`c1_vedic_gold.json` counts each C1 code point per pack, raw and after v1.3.

| Pack | Most frequent (raw → after v1.3) | No cp1252 character (`U+0081`, `U+008D`, `U+008F`, `U+0090`, `U+009D`) |
|---|---|---:|
| math-finemath | `U+009D` 4,526 → 4,483; `U+0091` 3,478 → 3,475; `U+0080` 1,802 → 1,449; `U+0099` 843 → 792; `U+0090` 763 → 760 | 6,068 → 5,978 |
| en-dclm | `U+0092` 483, `U+009D` 381, `U+0080` 369, `U+0099` 198, `U+0094` 194 → all 0 | 413 → 0 |
| en-nemotroncc | `U+009D` 93, `U+0090` 32, `U+008F` 20, `U+008D` 14 → all 0 | 163 → 0 |

- **Most are pieces of UTF-8 punctuation read as Latin-1.** `”` is the UTF-8 bytes `E2 80 9D`, which read as Latin-1 give
  `â` + `U+0080` + `U+009D`. A character-by-character cp1252 map cannot fix that; only repairing the whole sequence can.
- **`DA-A3-001` (math) already repairs such sequences,** but it encodes with strict `cp1252`, which has no `U+009D`, so a
  sequence that holds one stays as it is.
- **`DA-A2-008` (English) deletes the C1 characters before `DA-A3-002` (ftfy) runs.** That loses the true cp1252 quotes
  (`don\x92t` → `dont`) and leaves the `â` of a broken sequence in the text.

## The gold sets hold almost none of these characters

`gold_exposure.json`: all 4,566 gold documents of 32 packs were found in the week-1 pack files. One holds one of these
characters (a `U+202F` in cadj-commits); none holds `U+200B` or a C1 control. sci-finepdfs' gold set is not checked (its
pack file is not in the folder read). A harm test on the gold sets would therefore pass these rules without testing them.
(`c1_vedic_gold.py` also looked for the gold documents in sample v0 and found none: the gold sets come from the week-1
packs.)

## Nepali

`nepali_counts.json`, `nepali_nnbsp_context_run.log` (27.7 MB downloaded, counts only):

| Pack, sample | Documents | `U+202F` | `U+200B` | C1 |
|---|---:|---:|---:|---:|
| `ind-ne-fw2`, 2 row groups | 2,000 | 0 | 0 | 0 |
| `ind-ne-indiccorp`, eight 1 MiB ranges | 14,306 | 801 in 274 documents (1.9%) | 16 | 2 |

Every `U+202F` in the IndicCorp sample sits between a letter and the punctuation after it: 790 before the danda `।`
(`U+0964`), 10 before `?`, 1 before `!`. It is a thin gap before the sentence-ending mark, not a word separator. There is no
Nepali gold set and no Nepali reader yet. Mapping it to a plain space changes only that code point and keeps the gap the
writer typed, so a byte-level check can show the change without a reader. Deleting it would join the word and the danda,
which needs a Nepali reader to judge.

How each pack writes the danda after a word (same samples):

| Pack, sample | Letter + space + `।` | Letter + `।` | Letter + `U+202F` + `।` | Letter + no-break space + `।` |
|---|---:|---:|---:|---:|
| `ind-ne-fw2` | 32,507 (1,743 documents) | 12,975 (669) | 0 | 0 |
| `ind-ne-indiccorp` | 17,941 (7,556 documents) | 10,611 (4,649) | 790 (268) | 0 |

A space before the danda is the more common form in both packs (71% and 63% of space-or-nothing). So a plain space also
follows how the pack already writes the danda.

## Vedic signs

`ind-sa-fw2` holds 1,998 Vedic Extensions characters (`U+1CD0`–`U+1CFF`) and 2,102 Devanagari Extended characters
(`U+A8E0`–`U+A8FF`); no other Indic pack holds any. They are Sanskrit's own characters, so they are left out of this
proposal on purpose.

## Questions for TSAI

1. `U+200B` in the Indic packs: delete it where it is in a run, at a document edge or next to a space, as the Marathi and
   Telugu A1 rules already do (ZWNJ and ZWJ untouched), but keep every `U+200B` that follows a virama, in a run too, until
   native readers approve a treatment (533 here: Dogri 531, Hindi 1, Nepali 1)? Between two letters of the same script
   (Hindi 52, Punjabi 1, Konkani 2), delete it only where a reader agrees?
2. C1 controls: repair broken UTF-8 as whole sequences, with a cp1252 that lets the five undefined bytes through (as ftfy
   does), in math and in English before `DA-A2-008` deletes them?
3. `U+202F`: in English, math and science, map it to a plain space or keep it? In Nepali, where it comes before the danda,
   make it a plain space (`शब्द ।`: only the code point changes, and it is the pack's more common form)? Deleting it
   (`शब्द।`) would need a Nepali reader.
4. Code, code-adjacent and Vedic characters: leave all three characters as they are in code and cadj, and Sanskrit's
   Vedic signs too, for now?
5. Versioning: keep these rules apart from #1450's pack registration, with no change to a frozen cleaner until the rules
   are approved? Which version takes them then?
6. Harm test: the gold sets hold almost none of these characters (one of 4,566 documents), so a gold-set test cannot
   check these rules. Is the harm test targeted before-and-after fixtures from sample documents that hold the characters,
   reviewed by an independent reader, with a kept-text joiner check (no strips)? For Nepali there is no reader yet: is a
   byte-level check (only `U+202F` → `U+0020` changes, every other byte the same) enough for the space mapping, until
   Team 2 has a Nepali reader?

## Owners

- **Team 1, `DA-*` rules:** English, math, science and code (C1 controls, `U+202F`).
- **Team 2, `DB-*` rules:** Indic and code-adjacent (`U+200B` in Hindi IndicCorp and the new IndicCorp packs, `U+202F` in
  Nepali, read by Team 2's readers). Team 2 owns these, or agrees that Team 1 writes them.

## Plan once TSAI rules

1. Write medicine cards for the next cleaner version, regenerated into a new version folder, so no file on main changes.
2. Check them as TSAI rules in question 6: targeted before-and-after fixtures reviewed by an independent reader, and a
   gold-set harm test where gold documents hold the characters. A new rule must also strip no ZWNJ or ZWJ on the whole
   sample (`joiner_trace.py`): a joiner may leave only with text the rule removes.
3. Run the full sample v0: the output changes only where these characters are, and is byte-identical everywhere else.
4. Add tests, the speed-rule timings and logs.

## Speed and runs (one laptop, CPU, Python 3.12)

| Script | What | Wall time |
|---|---|---:|
| `count_raw_byte_chars.py` | 12 RE2 counts over every document's text, in pyarrow batches of 50,000; no Python loop over rows | 105.8 s (1,444,766 docs) |
| `count_after_clean.py` | selects the 7,310 documents with pyarrow, runs `clean()` on each (the cleaner works one document at a time), recounts with pyarrow | 38.0 s |
| `c1_vedic_gold.py` | per-code-point C1 counts and Vedic-sign counts with pyarrow; `clean()` on the selected documents | 70.8 s |
| `gold_exposure.py` | the 4,566 gold documents, selected with pyarrow; `clean()` on the ones that hold a character | 1.4 s |
| `nepali_sample.py` | two row groups and eight ranges over HTTP (27.7 MB, 13 requests), then pyarrow counts | 16.4 s |
| `nepali_nnbsp_context.py` | eight ranges over HTTP (8.4 MB, 8 requests), then pyarrow counts | 7.8 s |
| `zwsp_contexts.py` | pyarrow `split_pattern` on the documents that hold a `U+200B`, numpy for each one's neighbours; sample v0's Indic packs in batches of 50,000, and the IndicCorp ranges over HTTP (52.8 MB, 50 requests) | 60.2 s |
| `joiner_trace.py` | selects the 375 documents with pyarrow, replays the rules one at a time on each (the cleaner works one document at a time), runs `clean()` to check, and aligns texts with difflib only where a rule changes the number of joiners | 55.9 s |

From the repository root (`<sample v0>` is the folder holding the 86 parts as `<pack>/<split folder>/part-*.parquet`;
`<week-1 packs>` holds `<pack>.parquet`):

```
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/count_raw_byte_chars.py <sample v0> raw_byte_chars_sample_v0.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/count_after_clean.py teams/01-data-a/spec_v1_3/clean.py <sample v0> after_clean_v13.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1_vedic_gold.py teams/01-data-a/spec_v1_3/clean.py <sample v0> . c1_vedic_gold.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/gold_exposure.py teams/01-data-a/spec_v1_3/clean.py <week-1 packs> . gold_exposure.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/nepali_sample.py nepali_counts.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/nepali_nnbsp_context.py
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/zwsp_contexts.py <sample v0> zwsp_contexts.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/joiner_trace.py teams/01-data-a/spec_v1_3/clean.py <sample v0> joiner_trace.json
```

The logs are `count_run.log`, `after_clean_run.log`, `c1_vedic_gold_run.log`, `gold_exposure_run.log`,
`nepali_sample_run.log`, `nepali_nnbsp_context_run.log`, `zwsp_contexts_run.log` and `joiner_trace_run.log`. No
document text is printed or written.

Tests of the range reader and of the three range scripts through it, with stand-in HTTP answers (no network):

```
python3 -I -B -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/test_range_read.py
```

Output in `tests_range_read.txt`: 23 passed.

## Not done

- **The 11 packs from #1450** (7 IndicCorp, 2 code, 1 math, 1 science) are not measured, apart from Nepali. v1.4 runs
  only the shared rules (`DA-E3-005`, `DA-F1-007`) on them.
- **The Nepali FineWeb-2 sample is small:** 2,000 of about 3.5 million documents in one of its two files.
- **Readers:** the `U+200B` after a virama (Dogri 531, Hindi 1, Nepali 1) and between two letters (Hindi 52, Punjabi 1,
  Konkani 2) need readers of those languages (Team 2's).
- **The IndicCorp samples are small:** eight 1 MiB ranges per file; Dogri's is the whole file.
- **No rule is written into a cleaner.** The tests cover the range reader and the three range scripts; the other scripts
  are measurement scripts with no tests.
