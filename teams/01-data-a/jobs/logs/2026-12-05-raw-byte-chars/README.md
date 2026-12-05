# Raw-byte characters and the cleaner (#1444, point 2), 5 Dec 2026

T04 task 3 (#1444) found that the characters p1536 can only write as raw bytes are mostly text-quality problems, not
words:
- the zero-width space `U+200B`;
- `U+202F` in Nepali;
- C1 controls (`U+0080`–`U+009F`) from Windows-1252 text.

Whether the cleaner strips or maps them is Team 1's and TSAI's call. This folder measures them on tokenizer sample v0, before
and after cleaner v1.3, and asks TSAI how to treat each one. No cleaner, pipeline or pack-table file changes here.

## Inputs

| Input | Pin |
|---|---|
| Tokenizer sample v0: 38 packs, 86 parts, 1,444,766 documents | the parts of `teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json` (sha256 `7fd647c8…`), each part matched by sha256 |
| Cleaner v1.3 | `teams/01-data-a/spec_v1_3/clean.py`, sha256 `5136c82d1fdd663f…`. The run loaded a copy with the same sha256. On these 38 packs, v1.4 (#1450) gives byte-identical output |
| Code | main `26d9855d`; scripts `count_raw_byte_chars.py` (`c2a8eb27…`) and `count_after_clean.py` (`294884a4…`) |

## Results

`raw_byte_chars_sample_v0.json` has the raw counts per pack (`U+200B`, `U+202F`, C1, and for reference `U+FEFF`, `U+00AD`,
`U+2060`, ZWNJ and ZWJ). `after_clean_v13.json` has the counts before and after `clean()` on the 3,018 documents that hold
`U+200B`, `U+202F` or a C1 control.

| Character | Raw: docs / chars | Left after v1.3 | Where it is left |
|---|---:|---:|---|
| `U+200B` | 2,357 / 10,583 | 1,453 | cadj-stackexchange 469, **ind-hi-indiccorp 435**, cadj-notebooks 137, code 362 (python 125, js-ts 124, cpp 53, java 39, rust 12, go 9) |
| `U+202F` | 97 / 695 | 649 | **en-dclm 365**, code-js-ts 103, cadj-stackexchange 80, math-finemath 45, sci-finepdfs 40 |
| C1 controls | 574 / 20,849 | 17,486 | **math-finemath 17,188**, code-js-ts 107, cadj-notebooks 50, code-go 47, ind-hi-indiccorp 39 |
| of them cp1252 quotes and dashes (`U+0091`–`U+0097`) | 292 / 6,762 | 5,457 | math-finemath 5,368, ind-hi-indiccorp 32, code-js-ts 30 |

What v1.3 already does:
- **The A1 rules remove `U+200B`** in English (`DA-A1-004`, 6,168 → 0), math (`DA-A1-005`, 2,112 → 0) and science
  (`DA-A1-006`, 766 → 0). Code (`DA-A1-001`) removes it in part. There is no A1 rule for Hindi, and `ind-hi-indiccorp`
  keeps 435 of its 449.
- **`DA-A2-008` deletes C1 controls in English** (2,366 → 0) before `DA-A3-002` (ftfy) can map them. So en-dclm's 1,061
  cp1252 quotes and dashes are deleted, not mapped (`don\x92t` → `dont`).
- **`DA-A3-001` maps cp1252 mojibake in math** only where a lead character starts a sequence, so 17,188 of math-finemath's
  18,182 C1 controls stay.
- **`U+202F` has no rule:** only math (90 → 45) and code-cpp (1 → 0) lose any, as a side effect of other rules.
- **Our Malayalam and Kannada packs** (FineWeb-2, sangraha) hold no `U+200B`. #1444's counts for those languages come from
  IndicCorpV2 files that are not corpus packs.

## Questions for TSAI

1. `U+200B`: strip it in every Indic pack, as the Marathi and Telugu A1 rules (`DB-A1-001`, `DB-A1-002`) already do?
   ZWNJ and ZWJ stay untouched.
2. C1 controls: map them through cp1252 instead of deleting them, in math and in English (before `DA-A2-008`)?
3. `U+202F`: map it to a plain space in English, math and science, or keep it?
4. Code and cadj: leave all three characters as they are?
5. Should the rules go into v1.4 (#1450, before its pin moves), or into a v1.5 after it?

## Owners

- **Team 1, `DA-*` rules:** English, math, science and code (C1 controls, `U+202F`).
- **Team 2, `DB-*` rules:** Indic and code-adjacent (`U+200B` in Hindi IndicCorp and the new IndicCorp packs, `U+202F` in
  Nepali). Team 2 owns these, or agrees that Team 1 writes them.

## Plan once TSAI rules

1. Write medicine cards for the next cleaner version, regenerated into a new version folder, so no file on main changes.
2. Harm-test them on the gold sets: Data A's for English, math and science, Data B's for Indic.
3. Run the full sample v0: the output changes only where these characters are, and is byte-identical everywhere else.
4. Add tests, the speed-rule timings and logs.

## Speed and runs (one laptop, CPU, Python 3.12)

| Script | What | Wall time |
|---|---|---:|
| `count_raw_byte_chars.py` | 12 RE2 counts over every document's text, in pyarrow batches of 50,000; no Python loop over rows | 105.8 s (1,444,766 docs) |
| `count_after_clean.py` | selects the 3,018 documents with pyarrow, runs `clean()` on each (the cleaner works one document at a time), recounts with pyarrow | 32.7 s |

From the repository root (`<sample v0>` is the folder holding the 86 parts as `<pack>/<split folder>/part-*.parquet`):

```
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/count_raw_byte_chars.py <sample v0> raw_byte_chars_sample_v0.json
python3 -I -B teams/01-data-a/jobs/logs/2026-12-05-raw-byte-chars/count_after_clean.py teams/01-data-a/spec_v1_3/clean.py <sample v0> after_clean_v13.json
```

The logs are `count_run.log` and `after_clean_run.log`. No document text is printed or written.

## Not done

- **Nepali:** `ind-ne-fw2` and `ind-ne-indiccorp` are not in sample v0. A sample of each is next.
- **The 11 packs from #1450** (7 IndicCorp, 2 code, 1 math, 1 science) are not measured. v1.4 runs only the shared rules
  (`DA-E3-005`, `DA-F1-007`) on them.
- **No rule is written yet,** and there are no tests: these are measurement scripts only.
