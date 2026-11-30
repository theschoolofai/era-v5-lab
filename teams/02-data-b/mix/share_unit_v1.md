# How Indic text enters every batch: the unit of the share (Lab 5, Team 2 design task 1)

TSAI's question: "How should Indic text enter every batch? Choose the unit for the share (tokens, bytes or words) and
show what happens to the share when units become longer. Give numbers for Hindi, Marathi, Tamil and Sanskrit on your
shards. Say how you keep a per-language floor when a language has little text."

Data: TSAI's sample-v0 shards of 16 Nov (frozen p1536 tokenizer), the packs staged for corpus v1 (the same set as
`indic_share_v2.csv`). Every number below is in `share_unit_v1.csv` or printed by `share_unit_v1.py` (commands at the
end). Sample v0 has no Malayalam or Odia shard, and Tamil has only `ind-ta-sangraha-v`.

## Answer

1. **Unit: UTF-8 bytes of the stored NFC text** for splitting the 8% across languages (Data B's proposal). The loader can keep
   counting tokens: each language's byte share becomes a token percent through its bytes per token on the shards
   (`token_pct_for_byte_split`), recomputed whenever the tokenizer or the units change.
2. **Why:** a byte split does not move when units get longer. A token split gives a language more text when its units
   get longer: Sanskrit with word units goes from 8.3% to 16.0% of the Indic bytes (28.2% if the file is not
   recomputed). A word split depends on the word rule and on compounds.
3. **Floor:** keep 0.3 points per staged language (TSAI keeps it for ml and or), but never above what 3 reads of the
   language's clean supply can fill. The points a language cannot fill go back to the shared pool (rule below).
4. `indic_share_v2.csv` still splits by tokens, as v1 does. Team 6 should not switch to the byte split until TSAI agrees.

## Measured on the shards

Words follow Team 1's KE2 R1 rule (`teams/01-data-a/ke2/README_r1.md`, #947): letters and marks, with ZWJ and ZWNJ kept
inside a word; digits and punctuation split words. Bytes are those of the NFC text.

| lang | packs | docs | tokens | UTF-8 bytes | words | bytes per token | tokens per word | bytes per word |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **hi** | fw2, indiccorp, sangraha-s, sangraha-v | 145,391 | 33,575,561 | 283,618,822 | 21,469,618 | 8.48 | 1.56 | 13.2 |
| **mr** | fw2, sangraha-v | 23,414 | 14,405,459 | 135,408,028 | 7,410,865 | 9.42 | 1.94 | 18.3 |
| **ta** | sangraha-v | 6,795 | 4,497,005 | 45,798,759 | 1,861,305 | 10.20 | 2.41 | 24.6 |
| **sa** | fw2 | 5,667 | 13,940,676 | 85,809,402 | 3,231,104 | 6.16 | 4.31 | 26.6 |
| bn | fw2, sangraha-v | 20,816 | 15,142,730 | 127,075,602 | 7,262,899 | 8.40 | 2.08 | 17.5 |
| te | fw2, sangraha-s, sangraha-v | 18,682 | 14,865,650 | 128,264,446 | 6,033,313 | 8.64 | 2.46 | 21.3 |
| kn | fw2, sangraha-s, sangraha-v | 21,274 | 14,716,190 | 133,734,376 | 6,014,218 | 9.10 | 2.44 | 22.2 |
| gu | fw2 | 22,689 | 16,066,252 | 131,160,896 | 8,617,181 | 8.18 | 1.86 | 15.2 |
| ml, or | no shard | | | | | | | |

Tokens include one EOS per document (what the loader draws). The ratios in this table use tokens without the EOS. The
conversions to Indic bytes below use bytes per drawn token, EOS included, because the token percents count EOS. Per-pack rows,
including `ind-hi-hplt` (not staged), are in the CSV.

- Bytes per token on p1536 span 6.16 (sa) to 10.20 (ta), a factor of 1.66. Sanskrit costs the most tokens per byte.
- Tokens per word span 1.56 (hi) to 4.31 (sa); bytes per word 13.2 (hi) to 26.6 (sa). Word lengths in more detail are
  in #923 (`mix/word_cost_v1.md`, design task 2, open; measured on FineWeb-2, not on our shards): 23.97% of Sanskrit words and 0.79% of
  Hindi words are over 32 bytes; Tamil 20.46%, Marathi 5.81%.
- Bytes per character are 2.53 (hi) to 2.74 (sa) (`utf8_bytes / chars`): every Indic letter is 3 bytes, and spaces and
  ASCII punctuation are 1. So within Indic, bytes count letters nearly the same way in every script.

## The 8% split counted in each unit

Same rule everywhere: 0.3 points per staged language, the other 5.0 points in proportion to the language's count in
that unit. Points in different units cannot be compared directly, so the right half gives what each split means in
text: the language's share of the Indic bytes per batch (over the eight measured languages; ml and or have no bytes
yet).

| lang | points by tokens (= v2 csv) | by bytes | by words | % of Indic bytes: token split | byte split | word split | token % that gives the byte split |
|---|---:|---:|---:|---:|---:|---:|---:|
| **hi** | 1.62 | 1.63 | 2.03 | 21.85 | 21.95 | 20.03 | 1.62 |
| **mr** | 0.87 | 0.93 | 0.90 | 13.00 | 12.60 | 12.24 | 0.83 |
| **ta** | 0.48 | 0.51 | 0.45 | 7.75 | 6.94 | 8.26 | 0.42 |
| **sa** | 0.85 | 0.70 | 0.56 | 8.33 | 9.47 | 11.11 | 0.96 |
| bn | 0.89 | 0.89 | 0.89 | 12.00 | 12.07 | 11.56 | 0.89 |
| te | 0.88 | 0.90 | 0.79 | 12.18 | 12.15 | 12.48 | 0.88 |
| kn | 0.88 | 0.93 | 0.78 | 12.75 | 12.49 | 13.02 | 0.86 |
| gu | 0.93 | 0.91 | 1.00 | 12.14 | 12.33 | 11.30 | 0.94 |
| ml, or | 0.30 each | 0.30 | 0.30 | | | | 0.30 |

How to read it (Data B's derivation from the rule): the proportional part gives every language text in proportion to its
bytes whatever the unit, because a language's tokens times its bytes per token are its bytes. **The unit changes only
what the floor buys.** 0.3 points buy 0.3 x (bytes per unit) of a language's text: in tokens, 6.16 bytes per token for
sa against 10.20 for ta; in words, 13.2 bytes for hi against 26.6 for sa; in bytes, the same for every language. That
is why the token split gives Sanskrit 8.33% of the Indic text and the byte split 9.47%. The word split gives it 11.11%,
because its words are long. Today the differences are small, at most 2.8 points of the Indic bytes. They grow when units
change, as the next table shows.

## When units get longer

Two cases. Units can change for one language: KE2 word units, or Team 4's merged-unit experiments (Lab 5 Team 4 task
000, "2 times and 3 times fewer tokens"). Or the counting unit itself gets longer (token, then word: the table above).
Below, one language X's tokens fall k-fold and nothing else changes. The table gives X's share of the Indic bytes per
batch:

| X | k | token split now | token split, csv not recomputed | token split, recomputed | byte split |
|---|---|---:|---:|---:|---:|
| hi | 2 | 21.85 | 35.86 | 25.03 | 21.95 |
| hi | 3 | 21.85 | 45.61 | 27.56 | 21.95 |
| hi | word units (1.56) | 21.85 | 30.33 | 23.76 | 21.95 |
| mr | 2 | 13.00 | 23.01 | 16.60 | 12.60 |
| mr | 3 | 13.00 | 30.95 | 19.83 | 12.60 |
| mr | word units (1.94) | 13.00 | 22.48 | 16.40 | 12.60 |
| ta | 2 | 7.75 | 14.39 | 11.96 | 6.94 |
| ta | 3 | 7.75 | 20.14 | 15.78 | 6.94 |
| ta | word units (2.41) | 7.75 | 16.86 | 13.58 | 6.94 |
| sa | 2 | 8.33 | 15.39 | 10.85 | 9.47 |
| sa | 3 | 8.33 | 21.43 | 13.18 | 9.47 |
| sa | word units (4.31) | 8.33 | 28.17 | 16.04 | 9.47 |

"Word units" means one unit per word, so k is the language's tokens per word.

- **Token share, file not recomputed:** X keeps its token percent and each token now carries k times the bytes, so X gets
  about k times the text. Sanskrit with word units: 8.33% to 28.17% of the Indic bytes.
- **Token share, recomputed:** X's proportional part stays the same text, but its 0.3-point floor now buys k times the
  bytes. Sanskrit with word units still nearly doubles (8.33% to 16.04%).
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
5. **Cost:** the loader still fills positions with tokens. Give it `token_pct_for_byte_split` (today: hi 1.62, mr 0.83,
   ta 0.42, sa 0.96), and recompute it with this script when the tokenizer or the units change. Today it differs from the
   token split by at most 0.11 points (sa 0.96 against 0.85). Switching costs little now and avoids a jump later.

## Keeping a per-language floor when a language has little text

- **The floor:** 0.3 points of every batch per staged language (TSAI). That is 3,000,000 tokens per 1B training tokens.
  In bytes it is 0.3/8 = 3.75% of the Indic text.
- **Passes over this sample per 1B training tokens** (CSV): ta 0.667 at the floor and 1.060 at its v2 share (0.48); sa
  0.215 and 0.608; mr 0.208 and 0.601; hi 0.089 and 0.482. With at most 3 reads, the sample alone would hold the floor
  for a run of 1,000 x its tokens: ta 4.5B tokens, sa 13.9B, mr 14.4B, hi 33.6B.
- **The sample cannot tell the supply.** Sample v0 gives each language a fixed byte quota (`sample_manifest.json`), so
  its sizes are TSAI's sampling plan, not what exists. Gap: clean unique tokens per language (Lab 5 task 1, supply check).
- **At scale:** with the Stage 1 budget of 20T tokens used for the supply study (Lab 5, Team 1), 0.3 points is 60B
  tokens of a language. Within 3 reads that needs 20B unique clean tokens of each floor language. Whether ml, or, ta and
  sa have that: Gap.
- **Rule Data B proposes:** floor_L = min(0.3, 100 x 3 x U_L / N) points, where U_L is the language's unique clean tokens and N
  the run's tokens. The points a language cannot fill go back to the proportional pool, never to more than 3 reads
  (TSAI's repeat rule, Lab 5 G6 answer: "3 repeats" means read 3 times in total). The loader draws a language's
  documents without replacement within a pass and stops a source at 3 reads. A language below 0.3 is marked in the split
  file, and its sources are the first to add (candidates in `indic_sources_v1.md`: IndicCorp v2, Sangraha unverified,
  FinePDFs).
- **"Every batch" holds only on average.** 0.3% of a batch is 0.003 x batch tokens. A Sanskrit document has 2,460 tokens
  on average and a Tamil one 662 (tokens / docs in the CSV). So a batch needs about 820k tokens to hold one average
  Sanskrit document at the floor. Gap: the V5 batch size, so whether every batch gets every language is not known.

## Checks

- **Decoder:** the standard-library byte-level decode equals `tokenizers`' decode (as `decode_shard.py` on main) on 5,400
  documents (the first 300 of each shard): 0 differences.
- **Word rule:** the standard-library pattern gives the same count as the KE2 R1 pattern with the `regex` module on the
  same documents: 1,889,508 words both ways (Python's Unicode 15.1 tables).
- **U+FFFD:** up to 77 per shard. They are in the text itself, because the decode matches `tokenizers`'.
- **`docs.parquet` n_chars** is the length before the tokenizer's normalizer, not the NFC length. It differs from the
  decoded length in 36,862 of 273,114 documents. In 34,214 of them the gap equals the count of composition-excluded nukta
  letters (Devanagari U+0958 to U+095F, Bengali U+09DC, U+09DD, U+09DF); 2,648 are not explained (2,454 of them in
  `ind-hi-indiccorp`). Bytes here come from the NFC of the decoded text, never from n_chars.
- **Malayalam, for the rerun:** p1536's normalizer replaces the chillu sequences (consonant + virama + ZWJ) with atomic
  chillu letters, and NFC does not undo that. So decoded ml text has fewer bytes than the stored NFC text, and no ZWJ
  there. Gap: count ml bytes from the cleaned parquet, or accept the difference. Bengali and Gurmukhi nukta replacements
  are undone by NFC.
- Two full runs gave the same counts (only the timings differed).

## Commands

Run from `teams/02-data-b/mix/`. Needs numpy. `<shards>` holds the shard files and `p1536_tokenizer.json`.

```
python3 -I share_unit_v1.py --shards-dir <shards> --tokenizer <shards>/p1536_tokenizer.json \
    --staged staged_corpus_v1_indic.txt --total 8 --floor 0.3 --out share_unit_v1.csv
```

Wall time 60.3 s (`/usr/bin/time -p` real; one core, 18 shards, 135,300,239 tokens; earlier runs 55 to 68 s). Last lines:

```
sa | 2 (2.00) | 8.33 | 15.39 | 10.85 | 9.47
sa | 3 (3.00) | 8.33 | 21.43 | 13.18 | 9.47
sa | word units (4.31) | 8.33 | 28.17 | 16.04 | 9.47

tokenizer sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b; out share_unit_v1.csv; wall time 60.2 s
```

The same command reruns on the corpus-v1 shards. The CSV writes counts only, no text.
