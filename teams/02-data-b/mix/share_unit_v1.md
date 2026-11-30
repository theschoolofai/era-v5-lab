# How Indic text enters every batch: the unit of the share (Lab 5, Team 2 design task 1)

TSAI's question: "How should Indic text enter every batch? Choose the unit for the share (tokens, bytes or words) and
show what happens to the share when units become longer. Give numbers for Hindi, Marathi, Tamil and Sanskrit on your
shards. Say how you keep a per-language floor when a language has little text."

Data: TSAI's corpus-v1 shards (30 Nov; frozen p1536 tokenizer), the 22 train shards of the 21 Indic packs staged for
corpus v1 (the same set as `indic_share_v2.csv`). All ten languages have shards now, ml and or included. Every number
below is in `share_unit_v1.csv` or printed by `share_unit_v1.py` (commands at the end). This replaces the interim run of
29 Nov on the sample-v0 shards.

## Answer

1. **Unit: UTF-8 bytes of the stored NFC text** for splitting the 8% across languages (Data B's proposal). The loader can keep
   counting tokens: each language's byte share becomes a token percent through its bytes per token on the shards
   (`token_pct_for_byte_split`), recomputed whenever the tokenizer or the units change.
2. **Why:** a byte split does not move when units get longer. A token split gives a language more text when its units
   get longer: Sanskrit with word units goes from 6.0% to 13.3% of the Indic bytes (21.6% if the file is not
   recomputed). A word split depends on the word rule and on compounds.
3. **Floor:** keep 0.3 points per staged language (TSAI keeps it for ml and or), but never above what 3 reads of the
   language's clean supply can fill. The points a language cannot fill go back to the shared pool (rule below).
   With corpus v1 as the whole supply, the v2 split stays within 3 reads only up to about 24B training tokens.
4. `indic_share_v2.csv` still splits by tokens, as v1 does. Team 6 should not switch to the byte split until TSAI agrees.

## Measured on the shards

Words follow Team 1's KE2 R1 rule (`teams/01-data-a/ke2/README_r1.md`, #947): letters and marks, with ZWJ and ZWNJ kept
inside a word; digits and punctuation split words. Bytes are those of the NFC text.

| lang | packs | docs | tokens | UTF-8 bytes | words | bytes per token | tokens per word | bytes per word |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **hi** | fw2, indiccorp, sangraha-s, sangraha-v | 580,609 | 134,542,579 | 1,133,993,741 | 85,802,897 | 8.47 | 1.56 | 13.2 |
| **mr** | fw2, sangraha-v | 93,733 | 65,928,044 | 614,323,340 | 33,810,458 | 9.33 | 1.95 | 18.2 |
| **ta** | fw2, sangraha-s, sangraha-v | 71,512 | 60,675,345 | 612,007,484 | 24,979,855 | 10.10 | 2.43 | 24.5 |
| **sa** | fw2 | 20,707 | 54,681,523 | 336,125,964 | 12,754,694 | 6.15 | 4.29 | 26.4 |
| bn | fw2, sangraha-v | 83,960 | 66,403,173 | 557,601,784 | 32,133,070 | 8.41 | 2.06 | 17.4 |
| te | fw2, sangraha-s, sangraha-v | 74,373 | 61,210,549 | 524,709,137 | 24,608,672 | 8.58 | 2.48 | 21.3 |
| kn | fw2, sangraha-s, sangraha-v | 84,930 | 62,471,324 | 564,351,316 | 25,372,227 | 9.05 | 2.46 | 22.2 |
| gu | fw2 (2 shards) | 91,060 | 75,820,794 | 606,552,000 | 40,376,490 | 8.01 | 1.88 | 15.0 |
| ml | fw2 | 75,095 | 66,119,701 | 666,751,443 | 24,758,341 | 10.10 | 2.67 | 26.9 |
| or | fw2 | 134,721 | 65,328,447 | 580,581,721 | 32,304,202 | 8.91 | 2.02 | 18.0 |

Tokens include one EOS per document (what the loader draws). The ratios in this table use tokens without the EOS. The
conversions to Indic bytes below use bytes per drawn token, EOS included, because the token percents count EOS.
Per-pack rows are in the CSV.

- Bytes per token on p1536 span 6.15 (sa) to 10.10 (ta, ml), a factor of 1.64. Sanskrit costs the most tokens per byte.
- Tokens per word span 1.56 (hi) to 4.29 (sa); bytes per word 13.2 (hi) to 26.9 (ml) and 26.4 (sa). Word lengths in
  more detail are in #923 (`mix/word_cost_v1.md`, design task 2; measured on FineWeb-2, not on our shards): 23.97% of
  Sanskrit words and 0.79% of Hindi words are over 32 bytes; Tamil 20.46%, Marathi 5.81%.
- Bytes per character are 2.53 (hi) to 2.74 (sa) (`utf8_bytes / chars`): every Indic letter is 3 bytes, and spaces and
  ASCII punctuation are 1. So within Indic, bytes count letters nearly the same way in every script.

## The 8% split counted in each unit

Same rule everywhere: 0.3 points per staged language, the other 5.0 points in proportion to the language's count in
that unit. Points in different units cannot be compared directly, so the right half gives what each split means in
text: the language's share of the Indic bytes per batch.

| lang | points by tokens (= v2 csv) | by bytes | by words | % of Indic bytes: token split | byte split | word split | token % that gives the byte split |
|---|---:|---:|---:|---:|---:|---:|---:|
| **hi** | 1.24 | 1.21 | 1.57 | 15.07 | 15.19 | 13.60 | 1.24 |
| **mr** | 0.76 | 0.80 | 0.80 | 10.21 | 9.95 | 9.53 | 0.74 |
| **ta** | 0.73 | 0.79 | 0.67 | 10.52 | 9.92 | 10.75 | 0.68 |
| **sa** | 0.68 | 0.57 | 0.49 | 6.04 | 7.14 | 8.43 | 0.80 |
| bn | 0.77 | 0.75 | 0.78 | 9.25 | 9.37 | 8.82 | 0.77 |
| te | 0.73 | 0.72 | 0.66 | 8.99 | 9.04 | 9.28 | 0.73 |
| kn | 0.74 | 0.76 | 0.68 | 9.59 | 9.44 | 9.84 | 0.72 |
| gu | 0.83 | 0.79 | 0.90 | 9.57 | 9.87 | 8.84 | 0.85 |
| ml | 0.76 | 0.84 | 0.67 | 11.07 | 10.47 | 11.76 | 0.72 |
| or | 0.76 | 0.77 | 0.78 | 9.69 | 9.61 | 9.16 | 0.75 |

How to read it (Data B's derivation from the rule): the proportional part gives every language text in proportion to its
bytes whatever the unit, because a language's tokens times its bytes per token are its bytes. **The unit changes only
what the floor buys.** 0.3 points buy 0.3 x (bytes per unit) of a language's text: in tokens, 6.15 bytes per token for
sa against 10.10 for ta and ml; in words, 13.2 bytes for hi against 26.4 for sa; in bytes, the same for every language.
That is why the token split gives Sanskrit 6.04% of the Indic text, the byte split 7.14% and the word split 8.43%.
Today the differences are small, at most 2.4 points of the Indic bytes (sa). They grow when units change, as the next
table shows.

## When units get longer

Two cases. Units can change for one language: KE2 word units, or Team 4's merged-unit experiments (Lab 5 Team 4 task
000, "2 times and 3 times fewer tokens"). Or the counting unit itself gets longer (token, then word: the table above).
Below, one language X's tokens fall k-fold and nothing else changes. The table gives X's share of the Indic bytes per
batch:

| X | k | token split now | token split, csv not recomputed | token split, recomputed | byte split |
|---|---|---:|---:|---:|---:|
| hi | 2 | 15.07 | 26.19 | 18.07 | 15.19 |
| hi | 3 | 15.07 | 34.74 | 20.63 | 15.19 |
| hi | word units (1.56) | 15.07 | 21.69 | 16.83 | 15.19 |
| mr | 2 | 10.21 | 18.54 | 13.58 | 9.95 |
| mr | 3 | 10.21 | 25.45 | 16.64 | 9.95 |
| mr | word units (1.95) | 10.21 | 18.13 | 13.41 | 9.95 |
| ta | 2 | 10.52 | 19.04 | 14.14 | 9.92 |
| ta | 3 | 10.52 | 26.08 | 17.43 | 9.92 |
| ta | word units (2.43) | 10.52 | 22.20 | 15.57 | 9.92 |
| sa | 2 | 6.04 | 11.39 | 8.40 | 7.14 |
| sa | 3 | 6.04 | 16.17 | 10.61 | 7.14 |
| sa | word units (4.29) | 6.04 | 21.60 | 13.29 | 7.14 |

"Word units" means one unit per word, so k is the language's tokens per word.

- **Token share, file not recomputed:** X keeps its token percent and each token now carries k times the bytes, so X gets
  about k times the text. Sanskrit with word units: 6.04% to 21.60% of the Indic bytes.
- **Token share, recomputed:** X's proportional part stays the same text, but its 0.3-point floor now buys k times the
  bytes. Sanskrit with word units still more than doubles (6.04% to 13.29%).
- **Byte share:** does not move (last column). The token percents are recomputed from the new bytes per token.
- The same holds for the 8% total, which TSAI set in tokens (Team 8's alarm counts tokens). If Indic units get k times
  longer and English units do not, 8% of the tokens carries about k times more Indic text. Stating the 8% in bytes is
  TSAI's decision. Gap: English and code bytes per token on p1536 are not measured here.

## Recommendation: bytes

1. **Stable:** a new tokenizer, KE2 units or merged units do not change which text enters the batch.
2. **Same unit as the main metric:** bits per byte on fixed held-out bytes (Lab 5 Teams 8 and 9). TSAI (G3, 28 Nov): byte
   counts use the UTF-8 bytes of the stored NFC text, the bytes counted here.
3. **Fair across Indic scripts:** 3 bytes per letter in every Indic script (2.53 to 2.74 bytes per character with spaces).
4. **Words are the worst choice.** The count depends on the word rule. Sanskrit compounds make its words twice as long
   as Hindi's, and sandhi splitting would change its count (#923). A word floor buys Sanskrit twice the text of Hindi.
5. **Cost:** the loader still fills positions with tokens. Give it `token_pct_for_byte_split` (today: hi 1.24, mr 0.74,
   ta 0.68, sa 0.80), and recompute it with this script when the tokenizer or the units change. Today it differs from the
   token split by at most 0.12 points (sa 0.80 against 0.68). Switching costs little now and avoids a jump later.

## Keeping a per-language floor when a language has little text

- **The floor:** 0.3 points of every batch per staged language (TSAI). That is 3,000,000 tokens per 1B training tokens.
  In bytes it is 0.3/8 = 3.75% of the Indic text.
- **Passes over corpus v1 per 1B training tokens** (CSV): at the floor 0.022 (hi) to 0.055 (sa); at the v2 share 0.092
  (hi) to 0.125 (sa); ta 0.049 and 0.120, mr 0.046 and 0.116.
- **Largest run within 3 reads of corpus v1** (3 / passes per 1B): at the floor alone, 1,000 x the language's tokens,
  from 54.7B (sa) to 134.5B (hi); **at the v2 shares, about 24B training tokens** (sa binds: 3 / 0.125). Above that,
  Indic text is read more than 3 times unless more is staged.
- **Is corpus v1 the supply?** It is what is cleaned and sharded today. The languages are close in size (54.7M to
  75.8M tokens, hi 134.5M), which looks like a staging plan rather than what exists (Data B's reading). Gap: clean unique
  tokens per language beyond corpus v1 (Lab 5 task 1, supply check).
- **At scale:** with the Stage 1 budget of 20T tokens used for the supply study (Lab 5, Team 1), 0.3 points is 60B
  tokens of a language. Within 3 reads that needs 20B unique clean tokens of each floor language: 264 to 366 times what
  corpus v1 holds for nine of the languages, 149 times for hi. Whether any Indic language has that: Gap.
- **Rule Data B proposes:** floor_L = min(0.3, 100 x 3 x U_L / N) points, where U_L is the language's unique clean tokens and N
  the run's tokens. The points a language cannot fill go back to the proportional pool, never to more than 3 reads
  (TSAI's repeat rule, Lab 5 G6 answer: "3 repeats" means read 3 times in total). The loader draws a language's
  documents without replacement within a pass and stops a source at 3 reads. A language below 0.3 is marked in the split
  file, and its sources are the first to add (candidates in `indic_sources_v1.md`: IndicCorp v2, Sangraha unverified,
  FinePDFs).
- **"Every batch" holds only on average.** 0.3% of a batch is 0.003 x batch tokens. A Sanskrit document has 2,641 tokens
  on average and a Tamil one 848 (tokens / docs in the CSV). So a batch needs about 880k tokens to hold one average
  Sanskrit document at the floor. Gap: the V5 batch size, so whether every batch gets every language is not known.

## Checks

- **Decoder and word rule** (checked on the sample-v0 shards on 29 Nov, same tokenizer): the standard-library decode
  equals `tokenizers`' decode on 5,400 documents, and the standard-library word pattern gives the same count as the KE2
  R1 `regex` pattern (1,889,508 words both ways).
- **U+FFFD:** 0 to 295 per shard (`ind-ta-sangraha-v` 295, `ind-ml-fw2` 267), as decoded from the shard tokens.
- **Malayalam:** p1536's normalizer replaces the chillu sequences (consonant + virama + ZWJ) with atomic chillu letters,
  and NFC does not undo that. On corpus v1 this barely matters. The decoded ml text holds 2,811,204 atomic chillu
  letters, but `docs.parquet` n_chars (the length before the normalizer) is only 303 characters more than the decoded
  length. So about 151 sequences were replaced: about 906 bytes of 666,751,443 (under 0.001%). The stored text already
  uses atomic chillu letters.
- `pct_by_tokens` equals `share_of_batch_pct` in `indic_share_v2.csv` for every language.

## Commands

Run from `teams/02-data-b/mix/`. Needs numpy. `<corpus-v1 shards>` holds the shard files; the tokenizer is p1536.

```
python3 -I share_unit_v1.py --shards-dir <corpus-v1 shards> --tokenizer <p1536 tokenizer.json> \
    --staged staged_corpus_v1_indic.txt --total 8 --floor 0.3 --out share_unit_v1.csv
```

Wall time 315.4 s (`/usr/bin/time -p` real; one core, 22 shards, 713,181,479 tokens). Last lines (the `out` path
shortened):

```
sa | 2 (2.00) | 6.04 | 11.39 | 8.40 | 7.14
sa | 3 (3.00) | 6.04 | 16.17 | 10.61 | 7.14
sa | word units (4.29) | 6.04 | 21.60 | 13.29 | 7.14

tokenizer sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b; out share_unit_v1.csv; wall time 315.3 s
```

The CSV holds counts only, no text.
