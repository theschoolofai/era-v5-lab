# What does a word cost? (Data B Lab 5 design task 2)

Word lengths in UTF-8 bytes for Hindi, Marathi, Bengali, Tamil and Sanskrit.

## Data and method

- Input: public FineWeb-2 (`HuggingFaceFW/fineweb-2`, the source of our fw2 packs), **train split**, configs hin_Deva, mar_Deva, ben_Beng, tam_Taml, san_Deva. `word_cost.py` reads the train parquet files of each language in name order, row group by row group, and stops after `--docs` documents (100,000), so the run repeats exactly. Sanskrit has only 21,453 train documents in FineWeb-2, so sa uses all of them. This is NOT the Data B shards; rerun with the shard text when needed (one function, `docs_for`).
- Word: text between whitespace, Unicode punctuation (P*) and symbols (S*). ZWJ/ZWNJ stay inside a word. A hyphen splits (hyphenated compounds count as parts, so long-word shares are a lower bound).
- Native word: at least one letter or mark (L*, M*) in the language's script block, and no letter or mark from another script. Digits can sit inside a word but never make it native, so words made only of digits (ASCII or native, e.g. ०-९, ০-৯, ௦-௯) are counted apart (`digit_only_words`) and left out. Latin and other-script words are counted apart (`other_script_words`) and left out.
- Devanagari: a word whose only outside characters are Vedic Extensions (U+1CD0-1CFF) or Devanagari Extended (U+A8E0-A8FF) is counted apart (`vedic_words`), not in the tables.
- Shares are by running words (tokens) unless named "bytes" (share of word bytes) or "types" (distinct words).
- `word_cost_v1.json` holds the run config (`meta`: dataset, split, document cap, read order, language configs and script blocks, Vedic ranges, bucket edges, word rule, KE2 settings, command, seconds) and the numbers (`results`), so a rerun does not need this page.

Command (Google Colab, CPU, Python 3):

```
pip install -q regex pyarrow huggingface_hub
python word_cost.py --docs 100000 --out out --ke2
```

Wall time on a Colab CPU runtime, 29 Nov 2026 (includes streaming the parquet files from Hugging Face): hi 260 s, mr 288 s, bn 259 s, ta 340 s, sa 130 s; total 1277 s (21 min 57 s with start-up). That is about 2.6 MB of text per second.

Outputs: `out/word_cost.json` (committed here as `word_cost_v1.json`), `out/ke2_words_v1.csv` (committed) and `out/word_freq_<lang>.csv` (word, count, lang, bytes; full tables, not committed, up to 160 MB).

## Headline

| lang | docs | text MB | native words | distinct | mean B | median B | p90 | p99 | p99.9 | max | % words >16 B | % words >32 B | % words >64 B | % word bytes >32 B | % word bytes >64 B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hi | 100,000 | 654.8 | 49,544,089 | 456,203 | 11.76 | 12 | 21 | 30 | 39 | 327 | 18.735 | 0.791 | 0.0013 | 2.39 | 0.0094 |
| mr | 100,000 | 745.2 | 40,294,403 | 1,317,960 | 17.04 | 15 | 27 | 42 | 51 | 405 | 45.645 | 5.808 | 0.007 | 12.629 | 0.0305 |
| bn | 100,000 | 690.5 | 39,143,429 | 757,131 | 16.07 | 15 | 27 | 39 | 48 | 378 | 40.902 | 3.755 | 0.0023 | 8.525 | 0.0113 |
| ta | 100,000 | 940.6 | 37,354,753 | 2,207,603 | 23.64 | 21 | 39 | 57 | 72 | 1686 | 72.872 | 20.461 | 0.2874 | 34.7 | 0.8675 |
| sa | 21,453 | 350.8 | 13,121,760 | 3,002,262 | 24.57 | 21 | 45 | 93 | 156 | 4005 | 63.197 | 23.972 | 3.6608 | 48.356 | 13.0588 |

The max column is noise: the 4,005 B (sa) and 1,686 B (ta) "words" are runs of text with no spaces, not real words. The percentiles are stable.

All five scripts cost 3 bytes per character here (bytes per char 3.0; ta 2.999), so 32 bytes is about 10 to 11 characters and 64 bytes about 21.

Words left out of the tables:

| lang | digit-only words | other-script words | Vedic-mark words |
|---|---|---|---|
| hi | 773,966 | 1,702,515 | 0 |
| mr | 724,063 | 1,056,597 | 0 |
| bn | 708,782 | 669,184 | n/a |
| ta | 643,623 | 1,439,782 | n/a |
| sa | 478,603 | 465,037 | 13,770 |

Change from the first version (28 Nov): native digits no longer make a word native (review on #923). This removed the native-digit words from the tables (native words: hi 19,465 fewer, mr 370,724, bn 642,243, ta 414, sa 305,000 of which 13,770 moved to the Vedic count). The >32 B and >64 B shares moved by at most 0.55 points (sa words >32 B 23.428% to 23.972%); the 1-8 B bucket moved most (sa 12.272% to 10.612%), because digit strings are short.

## Distribution (% of running words per byte-length bucket)

| lang | 1-8 | 9-16 | 17-24 | 25-32 | 33-48 | 49-64 | 65-96 | 97-128 | >128 |
|---|---|---|---|---|---|---|---|---|---|
| hi | 31.329 | 49.936 | 15.703 | 2.241 | 0.783 | 0.007 | 0.001 | 0.0 | 0.0 |
| mr | 8.091 | 46.265 | 31.224 | 8.613 | 5.646 | 0.155 | 0.007 | 0.0 | 0.0 |
| bn | 8.094 | 51.004 | 30.321 | 6.826 | 3.691 | 0.062 | 0.002 | 0.0 | 0.0 |
| ta | 1.745 | 25.383 | 36.537 | 15.874 | 18.109 | 2.064 | 0.285 | 0.002 | 0.001 |
| sa | 10.612 | 26.191 | 27.572 | 11.653 | 15.65 | 4.661 | 2.824 | 0.578 | 0.259 |

## Long words are mostly one-offs

| lang | % distinct words >32 B | of those, % seen once | % distinct words >64 B | of those, % seen once |
|---|---|---|---|---|
| hi | 10.0 | 67.4 | 0.11 | 94.4 |
| mr | 33.54 | 66.8 | 0.163 | 90.5 |
| bn | 22.54 | 63.9 | 0.079 | 88.5 |
| ta | 63.07 | 67.3 | 2.81 | 83.7 |
| sa | 66.04 | 80.1 | 13.354 | 88.5 |

## What a Sanskrit compound does to the counts

- Sanskrit writes compounds and sandhi as one word, so its words are the longest: mean 24.57 B vs 11.76 B for Hindi on the same script, p99 93 B vs 30 B, p99.9 156 B vs 39 B.
- 23.972% of Sanskrit running words are over 32 B, and they hold 48.356% of all Sanskrit word bytes; over 64 B: 3.6608% of words, 13.0588% of bytes. Hindi: 0.791% of words over 32 B.
- Sanskrit has the most distinct words (3,002,262 in 13,121,760 running words), and 80.1% of its distinct words over 32 B appear once: compounds are built fresh, not repeated, so a word list or a fixed-size word unit cannot cover them.
- Vedic marks: 13,770 Sanskrit running words (0.105% of the native words; 4,989 distinct) carry a Vedic Extensions or Devanagari Extended character. They are left out of the tables above; adding them back would not move any share by more than about 0.1 point. So the sa numbers do not lose real words in any amount that matters. The other 465,037 sa words left out have letters from another script.
- Effect on any per-word unit: a share counted in words under-weights Sanskrit and Tamil bytes, and a 32-byte unit cap cuts about a fifth of Sanskrit and Tamil words, while for Hindi it cuts under 1%. Splitting compounds (sandhi splitting) would move these counts toward Hindi's; not done here.

Two long Sanskrit compounds that repeat in the sample (word, bytes, count):

- नानाभिनिर्हारनिर्देशविविधहेतुकारणनिदर्शनारम्बणनिरुक्त्युपायकौशल्यैर्नानाधिमुक्तानां (249 B, 4x)
- ताश्चातुर्महाराजिकांस्त्रयस्त्रिंशान्यामांस्तुषितान्निर्माणरतीन्परनिर्मितवशवर्तिनो (246 B, 12x)

Tamil is close behind Sanskrit for a different reason: agglutinative suffixes (case, plural, clitics) stack on one stem.

## Not done

- Not run on the Data B shards (used the public FineWeb-2 source text, lane `fw2-public`).
- No sandhi or compound splitting; no per-pack breakdown.
- KE2: R1 and R5 are in `ke2_words_v1.csv` (top 3,000 per language, not the full tables) and R2 in `ke2_heldout_v1.md`; R3 (code) is Team 1's; R4 (names) and R6 (misspellings) are being done per language by readers in G2.
