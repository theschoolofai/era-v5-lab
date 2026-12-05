# Raw-byte characters and the cleaner (#1444, point 2), 5 Dec 2026

T04 task 3 (#1444, finding 4) found that the characters p1536 can only write as raw bytes are mostly text-quality problems,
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
| Cleaner v1.3 | `teams/01-data-a/spec_v1_3/clean.py`, sha256 `5136c82d1fdd663f…`. The runs loaded a copy with the same sha256. On sample v0's 38 packs, v1.4 (#1450) gives byte-identical output |
| Code | main `26d9855d`; scripts `count_raw_byte_chars.py` (`c2a8eb27…`), `count_after_clean.py` (`294884a4…`), `c1_vedic_gold.py` (`e9e352eb…`), `gold_exposure.py` (`75cc4cd8…`), `nepali_sample.py` (`f9bb1a38…`), `nepali_nnbsp_context.py` (`b71ad33c…`) |

## Results on sample v0

`raw_byte_chars_sample_v0.json` has the raw counts per pack (`U+200B`, `U+202F`, C1, and for reference `U+FEFF`, `U+00AD`,
`U+2060`, ZWNJ and ZWJ). `after_clean_v13.json` has the counts before and after `clean()` on the 3,018 documents that hold
`U+200B`, `U+202F` or a C1 control.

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
| `ind-ne-indiccorp`, eight 1 MiB ranges | 14,305 | 801 in 274 documents (1.9%) | 16 | 2 |

Every `U+202F` in the IndicCorp sample sits between a letter and the punctuation after it: 790 before the danda `।`
(`U+0964`), 10 before `?`, 1 before `!`. It is a thin gap before the sentence-ending mark, not a word separator. There is no
Nepali gold set.

## Vedic signs

`ind-sa-fw2` holds 1,998 Vedic Extensions characters (`U+1CD0`–`U+1CFF`) and 2,102 Devanagari Extended characters
(`U+A8E0`–`U+A8FF`); no other Indic pack holds any. They are Sanskrit's own characters, so they are left out of this
proposal on purpose.

## Questions for TSAI

1. `U+200B`: strip it in every Indic pack, as the Marathi and Telugu A1 rules already do (ZWNJ and ZWJ untouched)?
2. C1 controls: repair broken UTF-8 as whole sequences, with a cp1252 that lets the five undefined bytes through (as ftfy
   does), in math and in English before `DA-A2-008` deletes them?
3. `U+202F`: in English, math and science, map it to a plain space or keep it? In Nepali, where it comes before the danda,
   delete it (`शब्द।`) or make it a plain space (`शब्द ।`)?
4. Code and cadj: leave all three characters as they are?
5. Should the rules go into v1.4 (#1450, before its pin moves), or into a v1.5 after it?
6. A pack with no gold set (Nepali), or a rule that touches no gold document: is a before-and-after review of the changed
   sample documents by a second reader the harm test?

## Owners

- **Team 1, `DA-*` rules:** English, math, science and code (C1 controls, `U+202F`).
- **Team 2, `DB-*` rules:** Indic and code-adjacent (`U+200B` in Hindi IndicCorp and the new IndicCorp packs, `U+202F` in
  Nepali, read by Team 2's readers). Team 2 owns these, or agrees that Team 1 writes them.

## Plan once TSAI rules

1. Write medicine cards for the next cleaner version, regenerated into a new version folder, so no file on main changes.
2. Check them as TSAI rules in question 6: a gold-set harm test where gold documents hold the characters, and a second
   reader's before-and-after review of the changed sample documents.
3. Run the full sample v0: the output changes only where these characters are, and is byte-identical everywhere else.
4. Add tests, the speed-rule timings and logs.

## Speed and runs (one laptop, CPU, Python 3.12)

| Script | What | Wall time |
|---|---|---:|
| `count_raw_byte_chars.py` | 12 RE2 counts over every document's text, in pyarrow batches of 50,000; no Python loop over rows | 105.8 s (1,444,766 docs) |
| `count_after_clean.py` | selects the 3,018 documents with pyarrow, runs `clean()` on each (the cleaner works one document at a time), recounts with pyarrow | 32.7 s |
| `c1_vedic_gold.py` | per-code-point C1 counts and Vedic-sign counts with pyarrow; `clean()` on the selected documents | 70.8 s |
| `gold_exposure.py` | the 4,566 gold documents, selected with pyarrow; `clean()` on the ones that hold a character | 1.4 s |
| `nepali_sample.py` | two row groups and eight ranges over HTTP, then pyarrow counts | 31.0 s |

From the repository root (`<sample v0>` is the folder holding the 86 parts as `<pack>/<split folder>/part-*.parquet`;
`<week-1 packs>` holds `<pack>.parquet`):

```
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/count_raw_byte_chars.py <sample v0> raw_byte_chars_sample_v0.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/count_after_clean.py teams/01-data-a/spec_v1_3/clean.py <sample v0> after_clean_v13.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/c1_vedic_gold.py teams/01-data-a/spec_v1_3/clean.py <sample v0> . c1_vedic_gold.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/gold_exposure.py teams/01-data-a/spec_v1_3/clean.py <week-1 packs> . gold_exposure.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/nepali_sample.py nepali_counts.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/nepali_nnbsp_context.py
```

The logs are `count_run.log`, `after_clean_run.log`, `c1_vedic_gold_run.log`, `gold_exposure_run.log`,
`nepali_sample_run.log` and `nepali_nnbsp_context_run.log`. No document text is printed or written.

## Not done

- **The 11 packs from #1450** (7 IndicCorp, 2 code, 1 math, 1 science) are not measured, apart from Nepali. v1.4 runs
  only the shared rules (`DA-E3-005`, `DA-F1-007`) on them.
- **The Nepali FineWeb-2 sample is small:** 2,000 of about 3.5 million documents in one of its two files.
- **No rule is written yet,** and there are no tests: these are measurement scripts only.
