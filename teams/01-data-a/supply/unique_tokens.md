# D1: unique tokens needed, and do they exist (draft, 29 Nov)

Team 1, Lab 5 design task 1 + B1. Stage 1 budget 20T tokens. All token counts are p1536 (sha `e6b93a93...`) unless marked.

**Scope.** The list holds the datasets behind **all 38 packs** (16 non-Indic + 22 Indic), each measured at its full source size, not the sample slice. Each row names a fallback, as B1 asks. No new source is added to the totals; a preliminary list of 35 sources outside the 38 (`new_sources_preliminary.csv`, marked "new") is kept apart for B2 onboarding.

**TSAI's answer on D1 (29 Nov):**
1. There is no fixed data mix yet; D6 finds it by experiment. D1 measures supply, so it does not need a mix.
2. The one fixed number is the Indic share: **8% of every batch**, with the translated sangraha-s packs inside the 8%.
3. Include the Indic packs in D1, with unique tokens per Indic language, so the 8% can be checked against supply.

So for every part except Indic, D1 reports the largest share the supply can carry. For Indic it checks the fixed 8%.

## Supply per part

From `supply_by_part.md` (`python supply.py dataset_list.csv supply_by_part.md`). Overlapping rows are counted once; see the `counted` / `count_reason` columns in `dataset_list.csv`.

| Part | Supply p1536 (B) | Raw max share, 4 passes | 3 passes | Cleaned, 4 passes | 3 passes |
|---|---:|---:|---:|---:|---:|
| code | 84.3 | 1.7% | 1.3% | 1.7% | 1.2% |
| synthetic code | 0 (no pack in the 38) | 0% | 0% | 0% | 0% |
| code-adjacent | 11.0 | 0.2% | 0.2% | 0.2% | 0.2% |
| math | 219.4 | 4.4% | 3.3% | 4.3% | 3.2% |
| English real | 3,664.0 (dclm) | 73% | 55% | 72% | 54% |
| English synthetic | 1,900 (Nemotron-CC paper count) | 38% | 29% | 37% | 28% |
| science | 1,206.9 | 24% | 18% | 24% | 18% |
| **Indic** | **144.1** | **2.9%** | **2.2%** | **2.8%** | **2.1%** |

"Max share" = supply × passes ÷ 20T: the largest share of Stage 1 the part can fill without breaking the repeat rule. "Cleaned" = raw × 0.9794, the sample-v0 drop rates (cleaning 1.97% of documents, #244; dedup 1,345 of 1,414,996). These are document rates applied to tokens.

## Indic: unique tokens per language, and the 8% check

| Language | Native (B) | Translated, sangraha-s (B) | Total (B) | Share of Indic supply | Packs |
|---|---:|---:|---:|---:|---|
| Hindi (hi) | 71.2 | 5.7 | 76.9 | 53.4% | fw2, sangraha-v, sangraha-s, indiccorp, hplt |
| Bengali (bn) | 20.4 | 0 | 20.4 | 14.2% | fw2, sangraha-v |
| Tamil (ta) | 9.0 | 5.6 | 14.6 | 10.1% | fw2, sangraha-v, sangraha-s |
| Telugu (te) | 6.1 | 5.9 | 12.1 | 8.4% | fw2, sangraha-v, sangraha-s |
| Kannada (kn) | 3.6 | 5.8 | 9.4 | 6.5% | fw2, sangraha-v, sangraha-s |
| Marathi (mr) | 6.1 | 0 | 6.1 | 4.2% | fw2, sangraha-v |
| Malayalam (ml) | 2.4 | 0 | 2.4 | 1.6% | fw2 |
| Gujarati (gu) | 1.6 | 0 | 1.6 | 1.1% | fw2 |
| Odia (or) | 0.6 | 0 | 0.6 | 0.4% | fw2 |
| Sanskrit (sa) | 0.1 | 0 | 0.1 | 0.0% | fw2 |
| **All Indic** | **121.0** | **23.1** | **144.1** | 100% | 22 packs |

**8% check:**
- 8% of 20T = **1,600B** tokens. At most 4 reads, that needs **400B unique** Indic tokens.
- Supply is **144.1B unique** (16% of it translated). At 4 reads it fills **2.9%** of 20T, not 8%.
- **Gap: 256B unique tokens short.** Filling 8% from this supply would read each Indic token about **11 times** on average, against the rule's 4.
- Hindi is over half of the supply. Sanskrit, Odia, Gujarati and Malayalam each have under 2.5B.

**Fixes inside the rule (to cost in the next step):**
- *Another source:* more Indic data from the same sources, outside the 38 packs. Candidates: IndicCorpV2 for the other 9 languages, sangraha `verified` for gu/ml/or/sa, sangraha `unverified`, HPLT 3.0 for the other languages, fineweb-2's other Indic subsets. These would go to B2 as new sources. They are not measured yet; that is the next step.
- *More repeats:* not inside the rule past 4 reads.
- *A smaller share:* 8% is fixed by TSAI, so this fix is TSAI's call. At 4 reads the current supply carries 2.9%.

## What it says

1. **Indic is the largest fixed gap**: the 8% share needs 400B unique tokens; the 22 packs hold 144B.
2. **Code is the tightest open part**: 84B tokens in the 6 starcoderdata languages, at most 1.7% of 20T.
3. **Synthetic code has no source in the 38**, so its supply is 0.
4. **Code-adjacent is small**: about 11B measured, at most 0.2%.
5. **Math fills at most about 4.4%.**
6. **English web and science are not short**: dclm alone is 3.66T, Nemotron-CC synthetic 1.9T (paper), finepdfs English 1.2T.

## How the numbers are made (no data downloaded)

1. `hub_meta.py`: revision and `stored_bytes` = sum of file sizes from Hub metadata.
2. `text_bytes.py`: `text_bytes` = stored_bytes × (uncompressed size of the text column ÷ file size).
   - The ratio comes from the Parquet footers of 3 files per row (footer bytes only).
   - `tokens_p1536` = text_bytes ÷ p1536 bytes per token for that pack, from G3's measurement on the held-out part of each pack (`teams/03-tokenizer/results/fertility_domains.json`).
3. `jsonl_sample.py`: for rows with no Parquet footer (jsonl, .txt, HPLT), reads the first 4 MB of 3 files in memory and takes text bytes ÷ file bytes from the complete lines.
   - commitpackft: ratio 0.895, 0.35B tokens.
   - IndicCorpV2 hi (.txt): ratio 0.997, 9.1B tokens.
   - HPLT 3.0 hi (not on the Hub; file list from `hin_Deva.map`, sizes from HTTP HEAD, 60.0 GB): ratio 5.0, 35.7B tokens.
4. `supply.py`: marks overlaps, totals per part, and the Indic per-language table and 8% check.

**Check against the cards:**

| Dataset | Ours, p1536 | Card |
|---|---:|---:|
| finemath-4plus | 10.0B | 9.6B |
| dclm | 3.66T | 4T |
| fineweb-edu | 1.54T | 1.3T (GPT-2) |
| fineweb-2 hin_Deva | 130 GB text, 15.2B tokens | 121 GB UTF-8, 11.2B words |

## Known limits

- Footer sampling uses 3 files per row; datasets with uneven files can be off by a few %.
- The cleaned figures multiply tokens by a document drop rate (0.9794, from sample-v0). This assumes the dropped documents are of average length. Per-part token drop rates would replace it.
- dclm, fineweb-edu and Nemotron-CC real are all Common Crawl, so only dclm is counted. This is conservative.
- **Indic sources are all counted, but they can overlap**: fineweb-2 and HPLT both crawl the web (Common Crawl, and Internet Archive for HPLT), and sangraha verified and IndicCorpV2 also hold web text. So 144.1B is an upper bound, and the real Indic gap is at least 256B.
- Nemotron-CC v1 counts come from its paper, not the Hub (it is served from data.commoncrawl.org).
- jsonl and .txt rows use the first 4 MB of 3 files instead of a footer.

## Still to do

- Indic fix: measure the candidate Indic sources above, and give the cost of each fix.
- Compare with TSAI's list, after ours is finished.
