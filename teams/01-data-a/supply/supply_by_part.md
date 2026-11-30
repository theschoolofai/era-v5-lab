Cleaned = raw x 0.9794 (sample-v0: cleaning dropped 1.97% of docs, dedup 1,345 of 1,414,996).
Staged = rows whose pack is in the 33 packs staged for the corpus-v1 job; English there is fineweb-edu only.

| Part | Measured p1536 (B) | Card-only, other tokenizer (B) | Counted rows | Rows with no number | Raw max share of 20T, 4 passes | 3 passes | Cleaned, 4 passes | 3 passes | Staged packs only (B) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| code | 84.3 | 0.0 | 6 | - | 1.69% | 1.26% | 1.65% | 1.24% | 84.3 |
| synthetic code | 0.0 | 0.0 | 0 | - | 0.00% | 0.00% | 0.00% | 0.00% | 0.0 |
| code-adjacent | 11.0 | 0.0 | 3 | - | 0.22% | 0.16% | 0.21% | 0.16% | 11.0 |
| math | 219.4 | 0.0 | 2 | - | 4.39% | 3.29% | 4.30% | 3.22% | 209.4 |
| English real | 3,664.0 | 0.0 | 1 | - | 73.28% | 54.96% | 71.77% | 53.83% | 1,543.0 |
| English synthetic | 0.0 | 1,900.0 | 1 | - | 38.00% | 28.50% | 37.22% | 27.91% | 0.0 |
| science | 1,206.9 | 0.0 | 1 | - | 24.14% | 18.10% | 23.64% | 17.73% | 1,206.9 |
| Indic | 144.1 | 0.0 | 22 | - | 2.88% | 2.16% | 2.82% | 2.12% | 108.4 |

## Indic: unique tokens per language (p1536, B)

| Language | Native | Translated (sangraha-s) | Total | Packs | Share of Indic supply | Total x 4 passes |
|---|---:|---:|---:|---|---:|---:|
| Hindi (hi) | 71.2 | 5.7 | 76.9 | fw2, sangraha-v, sangraha-s, indiccorp, hplt | 53.4% | 307.6 |
| Bengali (bn) | 20.4 | 0.0 | 20.4 | fw2, sangraha-v | 14.2% | 81.7 |
| Tamil (ta) | 9.0 | 5.6 | 14.6 | fw2, sangraha-v, sangraha-s | 10.1% | 58.2 |
| Telugu (te) | 6.1 | 5.9 | 12.1 | fw2, sangraha-v, sangraha-s | 8.4% | 48.3 |
| Kannada (kn) | 3.6 | 5.8 | 9.4 | fw2, sangraha-v, sangraha-s | 6.5% | 37.6 |
| Marathi (mr) | 6.1 | 0.0 | 6.1 | fw2, sangraha-v | 4.2% | 24.4 |
| Malayalam (ml) | 2.4 | 0.0 | 2.4 | fw2 | 1.6% | 9.5 |
| Gujarati (gu) | 1.6 | 0.0 | 1.6 | fw2 | 1.1% | 6.3 |
| Odia (or) | 0.6 | 0.0 | 0.6 | fw2 | 0.4% | 2.4 |
| Sanskrit (sa) | 0.1 | 0.0 | 0.1 | fw2 | 0.0% | 0.2 |
| **All Indic** | **121.0** | **23.1** | **144.1** | 22 packs | 100% | **576.3** |

8% check: the share needs 1,600B tokens of the 20T. Supply is 144.1B unique (16% translated).
- At 4 passes it fills 2.88% of 20T (cleaned: 2.82%); 3 passes: 2.16%.
- To fill 8% from this supply, each Indic token is read 11.1 times on average (rule: at most 4).
- Gap at 4 passes: 8% needs 400B unique tokens (1,600B / 4); supply is 144.1B, so 255.9B short.
- Gap at 3 reads (TSAI to G6, 28 Nov): 8% needs 533.3B unique; supply is 144.1B, so 389.3B short.
- Staged packs only (no ind-hi-hplt, 108.4B): 291.6B short at 4 reads, 425.0B short at 3 reads.

## Indic: each language against its share of the 8% (Data B's indic_share_v2.csv)

Need = share of every batch x 20T. New = Indic sources outside the 38 in `new_sources_preliminary.csv` ("yes" rows, then "partly" rows that may overlap web text already counted).

| Language | Share of every batch | Tokens needed (B) | Unique needed, 4 reads (B) | 3 reads (B) | Supply in the 38 (B) | of it staged (B) | Reads needed now | Gap at 4 reads now (B) | + new, yes (B) | + new, partly (B) | Gap at 4 reads with all new (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hindi (hi) | 1.24% | 249 | 62.2 | 82.9 | 76.9 | 41.2 | 3.2 | 0.0 | 0.0 | 12.8 | 0.0 |
| Gujarati (gu) | 0.83% | 166 | 41.6 | 55.4 | 1.6 | 1.6 | 106.4 | 40.0 | 3.0 | 5.1 | 31.9 |
| Bengali (bn) | 0.77% | 153 | 38.3 | 51.0 | 20.4 | 20.4 | 7.5 | 17.9 | 0.0 | 29.3 | 0.0 |
| Malayalam (ml) | 0.76% | 153 | 38.2 | 50.9 | 2.4 | 2.4 | 64.3 | 35.8 | 3.2 | 8.7 | 23.9 |
| Marathi (mr) | 0.76% | 152 | 38.1 | 50.8 | 6.1 | 6.1 | 25.0 | 32.0 | 0.0 | 7.1 | 24.9 |
| Odia (or) | 0.76% | 152 | 37.9 | 50.5 | 0.6 | 0.6 | 254.0 | 37.3 | 1.1 | 0.9 | 35.3 |
| Kannada (kn) | 0.74% | 148 | 36.9 | 49.2 | 9.4 | 9.4 | 15.7 | 27.5 | 0.0 | 5.4 | 22.1 |
| Telugu (te) | 0.73% | 146 | 36.5 | 48.6 | 12.1 | 12.1 | 12.1 | 24.4 | 0.0 | 7.6 | 16.8 |
| Tamil (ta) | 0.73% | 145 | 36.3 | 48.4 | 14.6 | 14.6 | 10.0 | 21.7 | 0.0 | 11.9 | 9.8 |
| Sanskrit (sa) | 0.68% | 137 | 34.2 | 45.6 | 0.1 | 0.1 | 2,307.9 | 34.1 | 1.8 | 0.7 | 31.6 |
| **All** | **8.00%** | **1,600** | **400.0** | **533.3** | **144.1** | **108.4** | **11.1** | **270.7** | **9.1** | **89.5** | **196.3** |

- Languages that meet their share at 4 reads now: Hindi.
- The gap per language adds up to more than the 8% gap above, because the split gives small languages more than their share of supply (0.3-point floor) and Hindi's surplus cannot fill another language.

## Fix 1: another source (new sources outside the 38, from new_sources_preliminary.csv)

"yes" = adds supply not already counted; "partly" = may overlap web text already counted, so it is an upper bound. Rows that overlap a counted row (adds_new_supply = no) are left out. Supersets lose the in-38 subset they contain.

| Part | Unique now (B) | Max share now, 4 reads | + new, yes (B) | + new, partly (B) | Max share with yes, 4 reads | with yes + partly | New rows with no count yet |
|---|---:|---:|---:|---:|---:|---:|---|
| code | 84.3 | 1.69% | 182.1 | 0.0 | 5.33% | 5.33% | the-stack-v2-dedup; stack-edu |
| synthetic code | 0.0 | 0.00% | 57.4 | 0.0 | 1.15% | 1.15% | Nemotron-Pretraining-Code-v1 synthetic; Nemotron-Pretraining-SFT-v1 code |
| code-adjacent | 11.0 | 0.22% | 981.1 | 0.0 | 19.84% | 19.84% | - |
| math | 219.4 | 4.39% | 63.8 | 144.6 | 5.66% | 8.56% | Nemotron-Pretraining-SFT-v1 math |
| English real | 3,664.0 | 73.28% | 6.8 | 17,361.4 | 73.42% | 420.64% | dolma; Nemotron-CC-v2 real |
| English synthetic | 1,900.0 | 38.00% | 54.8 | 0.0 | 39.10% | 39.10% | Nemotron-CC-v2 synthetic; Nemotron-Pretraining-SFT-v1 general |
| science | 1,206.9 | 24.14% | 120.7 | 0.0 | 26.55% | 26.55% | - |
| Indic | 144.1 | 2.88% | 9.1 | 89.5 | 3.06% | 4.85% | sangraha unverified sa |

## Fix 2: more repeats (value of a token read k times)

From the data-constrained scaling fit (arXiv 2305.16264, R* = 15.4): k reads of U unique tokens are worth U x (1 + R* (1 - e^(-(k-1)/R*))) fresh tokens. The lab rule stops at 4 reads (3 repeats).

| Reads k | Worth of the k x U tokens read, in fresh tokens | Value per token read |
|---:|---:|---:|
| 1 | 1.00 x U | 100% |
| 2 | 1.97 x U | 98% |
| 3 | 2.88 x U | 96% |
| 4 | 3.73 x U | 93% |
| 6 | 5.27 x U | 88% |
| 8 | 6.63 x U | 83% |
| 11 | 8.36 x U | 76% |
| 16 | 10.59 x U | 66% |
| 25 | 13.16 x U | 53% |
| 50 | 15.76 x U | 32% |

## Fix 3: a smaller share

A part gets at most unique tokens x 4 / 20T. Lowering a short part's share to that cap keeps the rule; the freed share goes to English real or science, which have room (see the supply table). The cost is less of that part in the model, which only an experiment can price (D6).

## Example: D6's predicted proxy mix W1 (#1046) against supply

W1 is the mix D6's 16 proxy runs prefer; D6 says it is not a production mix. Lanes: code = code + synthetic code, english = English real + synthetic. Reads = share x 20T / supply.

| Lane | W1 share | Supply now (B) | Reads now | Unique still needed at 4 reads, now (B) | Supply with all new (B) | Reads with all new | Still needed with all new (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| english | 33.5% | 5,564.0 | 1.2 | 0 | 22,987.0 | 0.3 | 0 |
| code | 29.2% | 84.3 | 69.3 | 1,376 | 323.8 | 18.0 | 1,136 |
| code-adjacent | 10.0% | 11.0 | 182.4 | 489 | 992.0 | 2.0 | 0 |
| math | 14.8% | 219.4 | 13.5 | 521 | 427.8 | 6.9 | 312 |
| science | 4.5% | 1,206.9 | 0.7 | 0 | 1,327.6 | 0.7 | 0 |
| indic | 8.0% | 144.1 | 11.1 | 256 | 242.7 | 6.6 | 157 |

## Fix 1b for Indic: translation (estimate, not measured)

- Indic gap at 4 reads after every new Indic source: 157B tokens.
- Translating that much English with IndicTrans2 en-indic 1B: about 2 x 1.1B parameters x (source + target tokens) = 6.9e+20 FLOPs, so 648 to 1,944 H100 GPU-hours at 30% to 10% utilisation. English source text is not short (English real can fill 73% of 20T).
- Translated text counts inside the 8% (TSAI); how much of a language's share may be translated is not decided (Data B's proposal: at most 9% of it). Under such a cap translation cannot close the gap.

## Check against TSAI's pack table (shards/pack_table.json)

- Packs: 38 in TSAI's table, 38 in dataset_list.csv; missing from ours: none; not in TSAI's: none.
- Lane: 38 of 38 match our part.
- Licence (name before any note in brackets): 38 of 38 match.
- TSAI's table has no Hub IDs, sizes or token counts, so supply cannot be compared with it.

## Check against TSAI's corpus-v1 (run first-training-v1, shards_summary.json; corpus_v1_tokens.csv)

corpus-v1 holds 3.65B p1536 tokens from 33 packs (train + validation shards). It is built from the sample-v0 slices of the staged packs, so it is a small part of what the same sources hold.

| Part | Packs in corpus-v1 | corpus-v1 tokens (B) | Full-source tokens of the same packs (B) | corpus-v1 / full source | Packs in the 38 but not in corpus-v1 |
|---|---:|---:|---:|---:|---|
| code | 6 | 2.16 | 84.3 | 2.56% | - |
| synthetic code | 0 | 0.00 | 0.0 | 0.00% | - |
| code-adjacent | 3 | 0.35 | 11.0 | 3.16% | - |
| math | 1 | 0.06 | 209.4 | 0.03% | math-finemath |
| English real | 1 | 0.29 | 1,543.0 | 0.02% | en-dclm, en-nemotroncc |
| English synthetic | 0 | 0.00 | 0.0 | 0.00% | en-nemotroncc-synth |
| science | 1 | 0.08 | 1,206.9 | 0.01% | - |
| Indic | 21 | 0.72 | 108.4 | 0.66% | ind-hi-hplt |
