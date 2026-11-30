# D1: unique tokens for a 20T Stage 1, and do they exist (30 Nov)

Team 1 (Data A), Lab 5 design task D1 and build task B1. All token counts are p1536 (sha `e6b93a93...`), in billions (B) unless marked. Every table here is made by `supply.py` (full output: `supply_by_part.md`).

## 1. The answer

| Part | Unique tokens now (the 38) | Most of 20T it can fill, 4 reads | 3 reads | Enough? | Best fix inside the rule | With that fix, 4 reads |
|---|---:|---:|---:|---|---|---:|
| code | 84.3 | 1.7% | 1.3% | **Short** | another source: +182B (4 open sets) | 5.3% |
| synthetic code | 0 | 0% | 0% | **Short** (no pack in the 38) | another source: +57B (4 sets; 3 are Team 10's SFT sets) | 1.1% |
| code-adjacent | 11.0 | 0.2% | 0.2% | **Short** | another source: +981B, almost all commitpack (full) | 19.8% |
| math | 219.4 | 4.4% | 3.3% | **Short** | another source: +64B sure, +145B that may overlap | 5.7% to 8.6% |
| English real | 3,664 (dclm) | 73% | 55% | Yes | - | - |
| English synthetic | 1,900 (paper count) | 38% | 29% | Yes | - | - |
| science | 1,206.9 | 24% | 18% | Yes | - | - |
| **Indic (fixed 8%)** | **144.1** | **2.9%** | **2.2%** | **Short: 256B unique short of 400B** | another source: +9B sure, +90B that may overlap; then translation | 3.1% to 4.9%; translation for the rest |

- **How to read it.** "Most of 20T" = unique tokens x reads / 20T. A part given more than this breaks the repeat rule.
- **Verdict rule.** Short = under 5% of 20T; Yes = 20% or more. Indic is judged against its fixed 8%.
- **No part except Indic has a target share** (TSAI, 29 Nov: D6 finds the mix), so for those parts "short" means "cannot take more than this share", not "misses a target". Section 6 checks one example mix (D6's W1).

## 2. What the brief asks, and the rules used

- **B1:** per dataset, Hub ID or URL, stored size, token count, licence, access type, fallback; each marked "in the 38" or "new". Supply check per part, every gap marked. Compare with TSAI's list after ours is done.
- **D1:** unique tokens needed per part for a 20T Stage 1, where the gaps are, and a fix with its cost for each gap (more repeats, another source, a smaller share).
- **Repeats.** The brief: "up to 3 repeats per source in pre-training, up to 4 epochs per dataset". Tables give 4 reads (1 read + 3 repeats) and 3 reads (the reading TSAI gave G6, quoted in #1038).
- **TSAI on D1 (29 Nov):** no fixed mix (D6 finds it); D1 measures supply. Indic is fixed at **8% of every batch**, translated sangraha-s packs inside the 8%; give unique tokens per Indic language.
- **Licence (lab rule 1, TSAI 28 Nov):** NC, ND and unstated licences are allowed; the licence and its source are recorded for every row, and the generator for model-made text.

## 3. Supply per part

| Part | Supply (B) | Rows counted | Max share, 4 reads | 3 reads | Cleaned, 4 reads | 3 reads | Of it in the 33 staged packs (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 84.3 | 6 | 1.69% | 1.26% | 1.65% | 1.24% | 84.3 |
| synthetic code | 0 | 0 | 0% | 0% | 0% | 0% | 0 |
| code-adjacent | 11.0 | 3 | 0.22% | 0.16% | 0.21% | 0.16% | 11.0 |
| math | 219.4 | 2 | 4.39% | 3.29% | 4.30% | 3.22% | 209.4 |
| English real | 3,664.0 | 1 | 73.28% | 54.96% | 71.77% | 53.83% | 1,543.0 |
| English synthetic | 1,900.0 (paper) | 1 | 38.00% | 28.50% | 37.22% | 27.91% | 0 |
| science | 1,206.9 | 1 | 24.14% | 18.10% | 23.64% | 17.73% | 1,206.9 |
| Indic | 144.1 | 22 | 2.88% | 2.16% | 2.82% | 2.12% | 108.4 |

- **Overlaps counted once.** dclm, fineweb-edu and Nemotron-CC real are all Common Crawl, so only dclm is counted (`counted` / `count_reason` columns).
- **Cleaned** = raw x 0.9794, the sample-v0 document drop rates (cleaning 1.97%, #244; dedup 1,345 of 1,414,996). This assumes dropped documents are of average length.
- **Staged.** Corpus-v1 staged 33 of the 38 packs (`jobs/2026-11-19-first-training/staged_packs_33.json`). Not staged: en-dclm, en-nemotroncc, en-nemotroncc-synth, math-finemath, ind-hi-hplt. So the English that is staged today is fineweb-edu (1,543B), not dclm.

## 4. Indic

### 4a. Unique tokens per language

| Language | Native | Translated (sangraha-s) | Total | Packs |
|---|---:|---:|---:|---|
| Hindi | 71.2 | 5.7 | 76.9 | fw2, sangraha-v, sangraha-s, indiccorp, hplt |
| Bengali | 20.4 | 0 | 20.4 | fw2, sangraha-v |
| Tamil | 9.0 | 5.6 | 14.6 | fw2, sangraha-v, sangraha-s |
| Telugu | 6.1 | 5.9 | 12.1 | fw2, sangraha-v, sangraha-s |
| Kannada | 3.6 | 5.8 | 9.4 | fw2, sangraha-v, sangraha-s |
| Marathi | 6.1 | 0 | 6.1 | fw2, sangraha-v |
| Malayalam | 2.4 | 0 | 2.4 | fw2 |
| Gujarati | 1.6 | 0 | 1.6 | fw2 |
| Odia | 0.6 | 0 | 0.6 | fw2 |
| Sanskrit | 0.1 | 0 | 0.1 | fw2 |
| **All** | **121.0** | **23.1** | **144.1** | 22 packs |

**8% check.** 8% of 20T = 1,600B tokens. At 4 reads that needs **400B unique**. Supply is **144.1B**, so it fills **2.9%** of 20T and is **256B short**. Filling 8% from it would read each Indic token about **11 times**. ind-hi-hplt (35.7B) is not staged for corpus-v1; without it the staged Indic supply is 108.4B.

### 4b. Each language against its share of the 8%

The split is Data B's `indic_share_v2.csv` (TSAI-approved, #1038, interim: made on sample shards). Need = share x 20T. "New" = Indic sources outside the 38 (section 5).

| Language | Share of every batch | Unique needed, 4 reads | 3 reads | Supply (38) | Reads needed now | Gap now, 4 reads | + new, sure | + new, may overlap | Gap with all new |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hindi | 1.62% | 81.0 | 108.0 | 76.9 | 4.2 | 4.1 | 0 | 12.8 | 0 |
| Gujarati | 0.93% | 46.6 | 62.1 | 1.6 | 119 | 45.0 | 3.0 | 5.1 | 36.9 |
| Bengali | 0.90% | 44.8 | 59.7 | 20.4 | 8.8 | 24.3 | 0 | 29.3 | 0 |
| Telugu | 0.88% | 44.2 | 59.0 | 12.1 | 14.6 | 32.1 | 0 | 7.6 | 24.5 |
| Kannada | 0.88% | 43.9 | 58.6 | 9.4 | 18.7 | 34.5 | 0 | 5.4 | 29.1 |
| Marathi | 0.87% | 43.3 | 57.7 | 6.1 | 28.4 | 37.2 | 0 | 7.1 | 30.1 |
| Sanskrit | 0.85% | 42.4 | 56.5 | 0.1 | 2,864 | 42.3 | 1.8 | 0.7 | 39.8 |
| Tamil | 0.48% | 23.8 | 31.8 | 14.6 | 6.5 | 9.3 | 0 | 11.9 | 0 |
| Malayalam | 0.30% | 15.0 | 20.0 | 2.4 | 25.3 | 12.6 | 3.2 | 8.7 | 0.7 |
| Odia | 0.30% | 15.0 | 20.0 | 0.6 | 101 | 14.4 | 1.1 | 0.9 | 12.4 |
| **All** | **8.00%** | **400.0** | **533.3** | **144.1** | **11.1** | **255.9** | **9.1** | **89.5** | **173.6** |

- **No language meets its share at 4 reads today.** Hindi is closest (4.2 reads).
- **Gujarati, Sanskrit, Odia, Marathi, Kannada and Telugu stay short even with every new source** (24B to 40B each). Sanskrit has 0.1B for a 0.85% share.
- The per-language gaps add up to more than the 256B total gap, because the split gives small languages more than their share of supply and Hindi's surplus cannot fill another language.

## 5. Gaps and fixes, with their cost

### Fix 1: another source

New sources are in `new_sources_preliminary.csv` (79 rows, all marked "new"). "Sure" = adds supply not already counted; "may overlap" = Common Crawl or web text that may repeat a counted row, so it is an upper bound.

| Part | Now | + sure | + may overlap | Max share, 4 reads, with sure | with both | Main sources | Rows with no count yet |
|---|---:|---:|---:|---:|---:|---|---|
| code | 84.3 | 182.1 | 0 | 5.3% | 5.3% | starcoderdata other languages 86.0, opc-fineweb-code 61.1, compiler IR 34.1 | the-stack-v2-dedup, stack-edu (content on Software Heritage, no Hub size) |
| synthetic code | 0 | 57.4 | 0 | 1.1% | 1.1% | OpenCodeReasoning-2 31.3, OpenThoughts3 15.7, opc-annealing synthetic 5.5, OpenCodeInstruct 4.9 | Nemotron-Pretraining-Code-v1, Nemotron-Pretraining-SFT-v1 code (waiting for NVIDIA approval) |
| code-adjacent | 11.0 | 981.1 | 0 | 19.8% | 19.8% | commitpack (full) 941.8 net of commitpackft, starcoderdata commits 14.8 and issues 15.6 | - (xlam-function-calling-60k is measured: 0.022B) |
| math | 219.4 | 63.8 | 144.6 | 5.7% | 8.6% | sure: OpenMathReasoning 29.3, finemath-3plus 22.4 net of 4plus, algebraic-stack 7.1, SFT-Math-v4 5.0; may overlap: Nemotron-CC-Math-v1 124.2, infiwebmath-3plus 20.4 | Nemotron-Pretraining-SFT-v1 math (waiting for NVIDIA) |
| English real | 3,664.0 | 6.8 | 17,361.4 | 73.4% | (fineweb, Common Crawl) | PG-19 2.4, wikipedia 4.4; fineweb may overlap dclm | dolma, Nemotron-CC-v2 real |
| English synthetic | 1,900.0 | 54.8 | 0 | 39.1% | 39.1% | cosmopedia-v2 29.4, cosmopedia 25.4 | Nemotron-CC-v2 synthetic (waiting for NVIDIA) |
| science | 1,206.9 | 120.7 | 0 | 26.6% | 26.6% | peS2o v2 62.3, PubMed 37.3, arXiv 21.1 | - |
| Indic | 144.1 | 9.1 | 89.5 | 3.1% | 4.9% | sure: sangraha verified gu/ml/or/sa; may overlap: sangraha unverified, IndicCorpV2 9 languages, HPLT 3.0 9 languages | sangraha unverified sa (empty) |

**Cost of this fix:**
- **Onboarding (B2):** each source needs clean rules, a pack_table row and parquet conversion. commitpack alone is 3.8 TB stored.
- **Overlap:** "may overlap" rows need dedup against the counted rows before their tokens count.
- **Licence:** every row is allowed under lab rule 1 once its licence is recorded. The 3 NVIDIA rows still need their card read.
- **Post-training overlap:** OpenCodeReasoning-2, OpenCodeInstruct, OpenThoughts3, OpenMathReasoning, Nemotron-SFT-Math-v4 and the tool-call sets are Team 10's SFT or RL candidates. Using them in pre-training too puts the same text in both stages. This is TSAI's call.

### Fix 2: more repeats

Value of a token read k times, from the data-constrained scaling fit (arXiv 2305.16264, R* = 15.4):

| Reads | 1 | 2 | 3 | 4 | 6 | 8 | 11 | 16 | 25 | 50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Value per token read | 100% | 98% | 96% | 93% | 88% | 83% | 76% | 66% | 53% | 32% |

- **Cost:** past 4 reads the rule breaks, and each extra read is worth less.
  - Indic at its 8% needs about 11 reads, at 76% value per token.
  - Code at W1's share would need about 69 reads, where a token is worth little.

### Fix 3: a smaller share

- A short part can take at most its "max share" above. The freed share goes to English real or science, which have room.
- **Cost:** less of that part in the model. Only an experiment can price it (D6).
- For Indic the 8% is fixed by TSAI, so this is TSAI's call. Today's supply carries 2.9%.

### Fix 1b for Indic: translation (estimate, not measured)

- **Size:** after every new Indic source, 157B unique tokens are still short.
- **Compute:** translating that much English with IndicTrans2 en-indic 1B is about 6.9e20 FLOPs. That is **about 650 to 1,950 H100 GPU-hours** at 30% to 10% utilisation. English source text is plentiful.
- **Limit:** translated text counts inside the 8% (TSAI). How much of a language's share may be translated is not decided (Data B's proposal: at most 9%). Under such a cap, translation cannot close the gap.

## 6. Example: D6's proxy mix W1 against supply

W1 is the mix D6's 16 proxy runs prefer (#1046). D6 says it is not a production mix; it is used here only as a test case.

| Lane | W1 share | Supply now | Reads now | Still needed at 4 reads, now | Supply with all new | Reads with all new | Still needed with all new |
|---|---:|---:|---:|---:|---:|---:|---:|
| english | 33.5% | 5,564 | 1.2 | 0 | 22,987 | 0.3 | 0 |
| code | 29.2% | 84.3 | 69.3 | 1,376 | 323.8 | 18.0 | 1,136 |
| code-adjacent | 10.0% | 11.0 | 182.4 | 489 | 992.0 | 2.0 | 0 |
| math | 14.8% | 219.4 | 13.5 | 521 | 427.8 | 6.9 | 312 |
| science | 4.5% | 1,206.9 | 0.7 | 0 | 1,327.6 | 0.7 | 0 |
| indic | 8.0% | 144.1 | 11.1 | 256 | 242.7 | 6.6 | 157 |

- **With every new source**, code-adjacent fits W1. Code (1.1T short), math (0.3T) and Indic (0.16T) still do not.
- **Code is the hard gap:** no open source found here closes it. The Stack v2 is the largest candidate, and its size is not on the Hub.

## 7. Check against TSAI's lists

No separate dataset list from TSAI has been posted (G1 chat and repo checked on 30 Nov). The two lists TSAI keeps are compared here.

**TSAI's pack table** (`shards/pack_table.json`, main `fa3e49d5`):
- All 38 packs are in both lists.
- The lane matches our part for 38 of 38. The licence name matches for 38 of 38; only the wording of the notes differs.
- TSAI's table has no sizes or token counts, so supply cannot be compared with it.

**TSAI's corpus-v1** (run `first-training-v1`, `shards_summary.json`; per-pack counts in `corpus_v1_tokens.csv`):
- It holds 3.65B tokens from 33 packs, built from the sample-v0 slices.

| Part | Packs in corpus-v1 | corpus-v1 tokens | Full source of the same packs | corpus-v1 / full source | In the 38 but not in corpus-v1 |
|---|---:|---:|---:|---:|---|
| code | 6 | 2.16 | 84.3 | 2.56% | - |
| code-adjacent | 3 | 0.35 | 11.0 | 3.16% | - |
| math | 1 | 0.06 | 209.4 | 0.03% | math-finemath |
| English real | 1 | 0.29 | 1,543.0 | 0.02% | en-dclm, en-nemotroncc |
| English synthetic | 0 | 0 | 0 | - | en-nemotroncc-synth |
| science | 1 | 0.08 | 1,206.9 | 0.01% | - |
| Indic | 21 | 0.72 | 108.4 | 0.66% | ind-hi-hplt |

**Findings:**
- **Packs:** our list and TSAI's agree on every pack, lane and licence.
- **Corpus-v1 is small:** it uses 3% or less of what its sources hold, so it says nothing about supply.
- **Code is the tightest staged part:** corpus-v1 already takes 2.6% of the code that exists.

## 8. How the numbers are made (nothing downloaded)

1. **Size.** `hub_meta.py` sums the file sizes in each row's folders from Hub metadata, at a pinned revision. HPLT is not on the Hub, so its size comes from HTTP HEAD of the files in its `.map` list.
2. **Text share.** `text_bytes.py` reads the Parquet footers of 3 files per row (first, middle, last). The share is the uncompressed size of the text column ÷ file size. For jsonl, .txt and HPLT files, `jsonl_sample.py` reads the first 4 MB of 3 files in memory.
3. **Tokens.** Text bytes ÷ p1536 bytes per token for that pack, from G3's measurement (`teams/03-tokenizer/results/fertility_domains.json`). New rows use their part's mean rate; new Indic rows use their language's pack rate (`rate_pack`).
4. **Descriptive columns.** `extra_meta.py` adds file count, format, revision date, estimated documents, tokens per document, and the max share of 20T at 4 and 3 reads. Documents are estimated from rows per byte in the same 3 files.
5. **Totals and checks.** `supply.py` marks overlaps, totals per part, and runs the Indic checks, the fix tables, and both TSAI comparisons.

**Checks against the cards:**

| Dataset | Ours (p1536) | Card |
|---|---:|---:|
| finemath-4plus | 10.0B | 9.6B |
| dclm | 3.66T | 4T |
| fineweb-edu | 1.54T | 1.3T (GPT-2) |
| Nemotron-CC-Math-v1 (3 + 4plus) | 124.2B | 133B |
| fineweb-2 hin_Deva | 130 GB text | 121 GB UTF-8 |

## 9. Limits

- **Sampling:** footers use 3 files per row; jsonl rows use the first 4 MB of 3 files. Uneven datasets can be off by a few %.
- **`docs_est`** for jsonl rows counts lines in a 4 MB sample, so it is rough. peS2o gives 62M against 39M on its card. commitpack records hold whole old and new files, so it shows about 60k tokens per record.
- **SFT-style sets** have no single text column, so every string column counts. That includes short metadata such as ids and judgements, so these are upper bounds.
- **Indic sources can overlap** (fineweb-2, HPLT, sangraha and IndicCorp all hold web text), so 144.1B is an upper bound.
- **Cleaned figures** apply a document drop rate to tokens.
- **Nemotron-CC v1** comes from its paper, not the Hub.
- **PG-19** is an estimate from its card's size.
- **Translation cost** is a FLOP estimate, not a measured run.
- **The split of the 8%** (indic_share_v2) is interim, made on sample shards.

## 10. Still open

- **Gated rows** have no count yet: Nemotron-Pretraining-Code-v1, Nemotron-CC-v2 real and synthetic, and Nemotron-Pretraining-SFT-v1. The NVIDIA owner must approve access. `jsonl_sample.py` and `extra_meta.py` fill them on the next run once access is granted.
- **xlam-function-calling-60k** is measured (30 Nov, after its terms were accepted): 0.022B tokens, 60,000 rows.
- **Picking the fix is not D1's job.** D1 gives the options and their cost. B2 onboards the sources chosen, D6 sets the shares, and TSAI decides the Indic cap and translation.
