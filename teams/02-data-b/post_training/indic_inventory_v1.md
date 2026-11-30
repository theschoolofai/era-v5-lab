# Indic post-training data: inventory v1 for te, ta, kn, mr, gu, ml, or, pa (and as)

Data B Lab 5 task 8 and lead item 7 / Team 10 #882. By shankarpandala, 29 Nov 2026 (the Telugu line is to be
reviewed with ANkumar-ai).
Same layout as `hindi_inventory_v1.md` (#938) and `bengali_inventory_v1.md` (#970; follow-up #1004 open).
Hindi and Bengali are in those two files and are not repeated here.

Facts checked on 29 Nov 2026 (UTC) from the Hugging Face API, the datasets-server (`/size`, `/statistics`,
`/first-rows`), Parquet footers and column scans read over HTTP, and the dataset cards, at the revisions in
`indic_inventory_v1.csv` (one row per source and language, 343 rows). Open items are in section 8.

Rules applied (from `teams/10-post-training/docs/data_request_teams1_2_v1.md` and TSAI):
- NC, ND and unstated licences are allowed for all data, post-training too. Record the licence, where it was found,
  and for model-made data the model and its licence terms (TSAI lab rule 1, 28 Nov). xLAM was cleared on 29 Nov with
  "mixed generators … no per-row column" recorded, so a set-level generator note is enough.
- RL training text is written by people, never by a model (TSAI, 3 Nov). Machine-translated text counts as model text.
- No benchmark items as training data.
- Native script, ZWJ/ZWNJ kept, NFC (never NFKC), 1% romanised ceiling.
- Session 17 (SFT), Indic instruction data: no machine-translated reasoning.

"11 languages" in lead item 7 is not spelled out in the brief. This file takes Team 10's ten (hi, bn, mr, ta, te,
kn, gu, ml, or, pa) and adds Assamese (as). That choice is ours.

Row-count methods: **statistics** = datasets-server `/statistics` value counts (partial = false);
**size** = datasets-server `/size`; **col-scan** = read only the needed Parquet columns and count;
**footer** = Parquet footer `num_rows`, with null counts per column; **card** = the dataset card only.

## 0. Summary

- **Human-written chat SFT is small in every language, and none of it is multi-turn.** `aya_dataset` (train) has
  te 8,439, ta 14,133, pa 6,385, gu 3,989, mr 3,545, ml 1,749, kn 334, and **0 for or and as**. With hi 1,153
  and bn 1,534, the ten languages hold 41,261 rows: 14–28% of Team 10's 150k–300k. About a third of these rows
  are re-annotations (human edits of machine output, #970).
- **Human-templated rows exist only for Telugu and Tamil** (`aya_collection`, subsets cleared in #399):
  te 474,419, of which 467,090 are web-scraped news in two tasks (headline to article, article to headline, per
  the card); ta 5,192.
- **Translated from human English data, in the licence table already:** indic-align `OpenAssistant_T` (19,909) and
  `Dolly_T` (15,011), IndicTrans2, in all nine languages. It is the same 34,920 items in every language, and they
  fail Team 10's "zero translationese" filter.
- **Everything larger is translated from model-made English sets or written by models:** Alpaca, GPTeacher and
  Orca translations (translator mostly not stated); Updesh (Qwen3-235B, about 680k per language, licence forbids
  redistribution); Indic-Rag-Suite (Llama-3.3-70B); `aya_collection` NLLB translations (4,120,142 per language,
  excluded).
- **The two benchmark subsets #970 found also have rows in these languages.** `aya_collection`'s
  IndicSentiment-inst and IndicXParaphrase-inst hold te 2,673 rows, ta and kn 1,156 each, mr, gu and ml 2,157 each
  and pa 2,156. #970 matched the English reviews in every language; the Indic side was checked for Bengali only.
- **Math and code reasoning: we found no human-written, non-benchmark data in any of the eight languages.**
  Every checkable set is a benchmark (MGSM, global-MGSM, AI4Bharat's 14-language GSM8K, MATH-500, JEE, AIME,
  HumanEval and MBPP translations) or model text (Updesh math, GSM8K translations into ta and or).
- **RL: ta has 2 signed-off templates (F1); te has 0 (two in writing); kn, mr, gu, ml, or and pa have 0.**
  All of them must be written.
- **Long context:** in the corpus-v1 shards (30 Nov), native text holds ml 331, gu 250, mr 236, ta 222, te 219, kn 110
  and or 92 documents of 8k–32k tokens (3,054 with hi, bn and sa); pa has no pack. The translated sangraha-s packs
  add 611 more (kn 215, ta 185, te 143, hi 68). This is raw text with no Q&A. Section 5 also corrects the figure we
  gave Team 10 on 28 Nov.

## 1. SFT (instruction data), main sources by language

Rows per language. "—" = the language is not in the set.

| Source (revision) | Kind; translator or generator | Licence (where found) | te | ta | kn | mr | gu | ml | or | pa | as | Status for us |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CohereLabs/aya_dataset` train (`f9ea04583f`) | human-written; none | apache-2.0 (tag) | 8,439 | 14,133 | 334 | 3,545 | 3,989 | 1,749 | — | 6,385 | — | **Use** (`sft-indic-aya-dataset`, TSAI reserves). Statistics + col-scan |
| … of which original annotations | human-written | | 6,634 | 7,945 | 126 | 2,513 | 3,100 | 772 | — | 5,018 | — | The rest are re-annotations |
| `aya_collection` templated, cleared in #399 (`a3af2fde4b`) | human text + speaker templates; none | apache-2.0; upstream per #399 | 474,419 | 5,192 | — | — | — | — | — | — | — | **Use, capped** (`sft-indic-aya-collection`). te: news 467,090, poems 5,115, jokes 929, riddles 844, food 441. ta: Thirukkural 3,990, stories 1,202 |
| `aya_collection` `Xlel_wd-inst` | templated; none | apache-2.0; source not reviewed | 729 | 5,114 | — | 1,521 | — | 2,190 | — | — | — | Excluded (`-other`, outside #399's 12) |
| `aya_collection` IndicSentiment-inst + IndicXParaphrase-inst | benchmark items | MIT per #399 | 2,673 | 1,156 | 1,156 | 2,157 | 2,157 | 2,157 | — | 2,156 | — | **Exclude: benchmark** (#970 §4). Read today by `sft/convert.py` |
| `aya_collection` 19 translated sets | NLLB-3.3B (CC-BY-NC-4.0) | apache-2.0 (tag) | 4,120,142 | 4,120,142 | 4,120,142 | 4,120,142 | 4,120,142 | 4,120,142 | — | 0 | — | Excluded (`-other`); includes benchmark-derived sets |
| `ai4bharat/indic-align` `OpenAssistant_T` (`032b6a9070`) | oasst1 (human), IndicTrans2 (MIT) | cc-by-4.0 tag; oasst1 apache-2.0 | 19,909 | 19,909 | 19,909 | 19,909 | 19,909 | 19,909 | 19,909 | 19,909 | 19,909 | In licence table (TSAI reserves). Footer, no nulls. Same items in every language |
| indic-align `Dolly_T` | dolly-15k (human), IndicTrans2 | cc-by-4.0; dolly cc-by-sa-3.0 | 15,011 | 15,011 | 15,011 | 15,011 | 15,011 | 15,011 | 15,011 | 15,011 | 15,011 | Allowed with attribution. Col-scan |
| indic-align `WikiHow` | wikiHow (human), IndicTrans2 | cc-by-4.0 tag | 20,313 | 20,313 | 20,313 | 20,313 | 20,313 | 20,313 | 20,313 | 20,313 | 20,313 | **Flag:** wikiHow, as in the HellaSwag exclusion (DMCA, 28 Nov). Ask TSAI |
| indic-align `Anudesh` (no language column) | crowd prompts; Llama-2-70B answers | cc-by-4.0 tag | 2,567 | 1,947 | 2,073 | in 13,154 Deva | 48 | 109 | 27 | 8 | in 2,800 Beng | Excluded (Llama, 30 Oct). Counts are rows by dominant script |
| indic-align `Indic_ShareLlama` + `Wiki_Conv` + `Wiki_Chat` | Llama-2-70B-Chat; Mixtral-8x7B | cc-by-4.0 tag | 360,860 | 360,860 | 360,860 | 360,860 | 360,860 | 360,860 | 360,860 | 360,860 | 360,860 | Excluded (Llama, 30 Oct). Re-look under 28 Nov rule is TSAI's call |
| `microsoft/Updesh_beta` (`73ed1f8e08`), all configs | Qwen3-235B-A22B; Llama-3.1-405B translation (licence table) | Microsoft Research License: non-commercial, no redistribution | 681,923 | 681,791 | 681,418 | 681,007 | 681,795 | 682,116 | 677,734 | 681,055 | 674,999 | Excluded in licence table. Size |
| `ai4bharat/Indic-Rag-Suite` (`72117d48b0`) | Wikipedia paragraph + Llama-3.3-70B Q/A | mit (tag) | 3,276,885 | 946,544 | 1,114,088 | 200,000 | 354,824 | 1,371,674 | 268,239 | 689,306 | 333,705 | Model-made. Record only. Size |
| `LingoIITGN/PI-Indic-Align` (`072febc116`) | GPT-4o-mini, then NLLB-200 3.3B; no answers | cc-by-4.0 (tag) | 49,949 | 49,949 | 49,949 | 49,949 | 49,949 | 49,949 | 49,949 | 49,949 | 49,949 | Record only (persona and instruction pairs, no responses) |
| `ai4bharat/samanantar` | parallel sentences, web-mined | CC-BY-NC-4.0 (card) | 4,946,035 | 5,264,867 | 4,093,524 | 3,627,480 | 3,067,790 | 5,924,426 | 998,228 | 2,980,383 | 141,227 | Translation pairs, not chat |
| `SandLogicTechnologies/Indic_Chat_Dataset` | aggregate of 53 Hub sets | "Open Source" (card, no tag) | 3,717,946 | 3,864,105 | 3,542,319 | 3,790,978 | 2,943,139 | 2,812,335 | 437,511 | 1,209,859 | 184,621 | Skip: take the sources directly |

Notes:
- Odia and Assamese have no language code in `aya_dataset` and no config in `aya_collection`. Punjabi's
  `aya_collection` config holds only the aya_dataset rows and the two benchmark subsets (8,541 rows), so no
  NLLB translations.
- `aya_dataset`'s `test` split has 250 Telugu rows. We treat them as held-out evaluation.
- In `aya_collection`, the `Aya-Dataset` subset is the same rows as `aya_dataset`. Do not count them twice.
  `SuryaKrishna02/aya-telugu-news-articles` (467,090) is the upstream of the Telugu news subset. Same rule.

### 1b. Language-specific sets

| Lang | Source | Rows | Kind | Translator or generator | Licence (where found) | Status for us |
|---|---|---:|---|---|---|---|
| te | `Telugu-LLM-Labs/telugu_alpaca_yahma_cleaned_filtered_romanized` | 28,910 | Alpaca, translated | not stated (card has only a licence line) | cc-by-4.0 | Record only. Drop the romanised columns |
| te | `Telugu-LLM-Labs/telugu_teknium_GPTeacher_general_instruct_filtered_romanized` | 43,614 | GPTeacher, translated | not stated | mit | Record only |
| te | `saillab/alpaca-telugu-cleaned` | 52,002 | Alpaca, translated | Google Translate (card) | CC BY-NC (card text, no tag) | Record only |
| te | `narendarcodes/Telugu-MultiTask-Instruct-77K` | 40,000 (card: 77,653) | aggregate, model-rephrased | Adaption pipeline, model not named | cc-by-sa-3.0 | Skip: includes TyDi QA (benchmark) and aya rows |
| ta | `abhinand/tamil-alpaca` | 51,876 | Alpaca, translated | not stated | gpl-3.0 | Record only. Tamil rows already in the licence table: `sft-indic-tamil-open-instruct`, `-tamil-alpaca-orca`, `-aya-tamil` (excluded), `sft-indic-bpcc-human-ta` (TSAI reserves) |
| kn | `Cognitive-Lab/Kannada-Instruct-dataset`, `Tensoic/gpt-teacher_kn`, `Tensoic/airoboros-3.2_kn` | Gap (gated) | translated model-made sets | not stated | mit / apache-2.0 / cc-by-4.0 | Record only |
| mr | `smallstepai/marathi-instruction-tuning-alpaca` | 48,898 | Alpaca, translated | not stated | none stated | Record only |
| mr | `Telugu-LLM-Labs/marathi_alpaca_yahma_cleaned_filtered` | 28,910 | Alpaca, translated | not stated | none stated | Record only |
| mr | `amitagh/marathi-orca-v05` | 100,000 | OpenOrca (GPT-4), translated | not stated | mit | Record only |
| gu | `Tensoic/Alpaca-Gujarati`, `Tensoic/GPTeacher-Gujarati` | 51,978 / 43,778 | translated | not stated | none stated | Record only |
| gu | `thejagstudio/global-gujarati-instruct-tune` | 539,114 | indic-align `guj_Gujr` repackaged | as indic-align | other | Skip: aggregate |
| ml | `VishnuPJ/Alpaca_Instruct_Malayalam`, `Tensoic/GPTeacher-Malayalam`, `HydraIndicLM/malayalam_alpaca_dolly_67k` | 52,002 / 43,698 / 67,017 | translated | not stated | apache-2.0 / none / none | Record only |
| or | `OdiaGenAI/Odia_Alpaca_instructions_52k`, `dolly-odia-15k`, `gpt-teacher-instruct-odia-18k` | 49,384 / 15,005 / 18,194 | translated | not stated | cc-by-nc-sa-4.0 (the GPTeacher set's tag says cc-by-sa-4.0, its card says NC-SA) | Record only |
| or | `OdiaGenAI/odia_context_qa_98k` | 98,027 | context QA | how it was made is not stated | cc-by-nc-sa-4.0 | Record only. Ask OdiaGenAI how it was made |
| or | `OdiaGenAI/hardcode_odia_qa_105` | 105 | assistant identity Q&A | writer not stated | cc-by-nc-4.0 | Skip: names another assistant |
| or | `OdiaGenAI/odia_domain_knowledge_503` | 503 | English text about Odisha | — | cc-by-nc-4.0 | Skip: English (0 of 100 first rows in Odia script) |
| pa | `HydraIndicLM/punjabi_alpaca_52K`, `saillab/alpaca-punjabi-cleaned` | 52,002 / 52,002 | Alpaca, translated | not stated / Google Translate | CC BY-NC-SA / CC BY-NC (card text) | Record only |
| pa | `DebasishDhal99/punjabi-instruction-dataset` | 245,165 | IndicQuestionGeneration + IndicHeadlineGeneration, templated | none | none stated (IndicQuestionGeneration's tag is cc-by-nc-4.0) | **Exclude:** built from IndicNLG benchmark sets |
| as | `QCRI/MultiNativQA` `assamese_in` | train 1,131 (dev 157, test 545) | native queries, human-checked answers | GPT-4 / GPT-4o for query expansion only (#970) | cc-by-nc-sa-4.0 | **Candidate:** train split only |
| as | `sankhyahrick/AssameseQA` | train 1,892 (test 334) | about half author-written, half from IndicQA (card) | none | cc-by-4.0 | Candidate, author-written half only. The IndicQA half is a benchmark |
| as | `axom-ai/axomai-assamese-sft-corpus` | Gap (gated) | not checked | not stated | proprietary: companies may not use or fine-tune on it without a commercial agreement (card) | Record only: proprietary licence, manual gating. TSAI's call under the 28 Nov rule |

Translated Alpaca and GPTeacher sets start from closed-model English (Alpaca: text-davinci-003, as the licence
table records for `sft-indic-tamil-alpaca-orca`; GPTeacher: GPT-4, per the source file name). Where the translator
is not stated, the generator chain cannot be recorded in full.

**Code reasoning (SFT):** only `oss-codes/Coding-Conversational-Dataset-Indic` has Indic coding chats (folders kn,
ml, mr, gu, ta, pa; none for te, or, as). The card is empty, the generator unknown, and it is excluded in the
licence table. Rows were not counted (Gap).

## 2. Math and code reasoning

| Source | Languages (of the nine) | Size | Kind | Licence (HF tag or card) | Status for us |
|---|---|---:|---|---|---|
| `juletxara/mgsm` | te | 250 test + 8 exemplars | benchmark | cc-by-sa-4.0 | **Excluded: benchmark** |
| `CohereLabs/global-mgsm` | te, ta, kn, gu | 250 each | benchmark | per source | **Excluded: benchmark** |
| `ai4bharat/indic-gsm8k`, `indic-math-500`, `indic-jee-bench`, `indic-aime-2026`, `indic-frontier-math` | all nine | 1,319 / 500 / 515 / 30 / 12 | benchmarks, LLM-translated | apache-2.0 / apache-2.0 / mit / cc-by-nc-sa-4.0 / apache-2.0 | **Excluded: benchmark** |
| `ai4bharat/indic-humaneval`, `indic-mbpp` | all nine | 164 / 500 | code benchmarks | apache-2.0 | **Excluded: benchmark** |
| `sarvamai/gsm8k-indic` | te, ta, kn, mr, gu, ml, or, pa | 1,319 each, `test` split only | GSM8K test (same size), translated; no card text | none stated | **Excluded: benchmark** |
| `Vishal0407/GSM8K_TAMIL` | ta | 8,792 | all of GSM8K incl. test, translator not stated | mit | **Exclude:** holds GSM8K test |
| `tripathysagar/odia-gsm8k` | or | train 7,473 + test 1,319 | GSM8K, translated by Cursor Composer 2.5-fast (card) | apache-2.0 | Not RL (model text). Train split SFT only if TSAI agrees; test = benchmark |
| `anirudhlakhotia/kannada-math-qa` | kn | 1,000 | MATH problems in English, Kannada answers | none stated | **Exclude:** MATH is a benchmark |
| `Emulated-Inc/multilingual-grade-school-math-training-pool` | te | 1 row (card) | GSM8K translations | cc-by-4.0 | Effectively none |
| `microsoft/Updesh_beta` `math` | all nine | about 200,000 each | Qwen3-235B-A22B | Microsoft Research License (non-commercial, no redistribution) | Excluded (licence). Not RL (model text) |
| `CohereLabs/tiny-aya-l2-thinker-multilingual-reasoning` | te, ta, pa | 3,460 / 3,403 / 3,520 train | gpt-oss-120b traces, translated (command-a-translate, DeepSeek-V3) | cc-by-nc-4.0 | Record only: machine-translated reasoning |
| `sohamnilvaze/marathi_reasoning_benchmark`, `Piyushdash94/odia_reasoning_benchmark` | mr, or | 104 / 127 | benchmarks | cc-by-4.0 | **Excluded: benchmark** |

**Gap (math and code):** nothing human-written and non-benchmark exists in these languages. Math word problems and
worked solutions must be written in each language. Translating English solutions is the method Session 17 warns
against. Code explanations in the language must be written too.

## 3. RL prompts with checkable answers

Team 10 needs 2,000–10,000 prompts across 10 languages (`data_request_teams1_2_v1.md`, RL row 3).
`generate.py` makes any number of checked items from one template, and Team 10 checks 200 per template.
So the limit is templates and families, not items.

| Lang | Templates on main (`4464cddb`) | Families that list the language | Other sources checked | Status |
|---|---|---|---|---|
| te | 0 train. Seed `te_passage_who` (F5) is eval only, written by a model | F1, F3, F5 | MGSM te, global-MGSM te, INCLUDE te: benchmarks | **None yet.** The mechanics of `te_f1_change` and `te_f6_minutes` are ready and a Telugu author was asked (`indic_prompts_v0.md` §5); Team 2 told Team 10 on 28 Nov that te F1 and F6 are coming |
| ta | 2 train: `ta_appalam_sub`, `ta_pen_mult` (F1), OK by truesrini (#781) | F1, F3, F4, F6 | TNPSC exam MCQ (516): INCLUDE-style exam items, general knowledge | **Partial:** F1 only |
| kn | 0 | F1, F5 | `kannada-math-qa`: MATH-derived | **None** (Kannada reader in Team 10's request: keshavamurali) |
| mr | 0 | F2 | Marathi reasoning benchmark (104) | **None** |
| gu | 0 | none yet | none | **None** |
| ml | 0 | none yet | Kerala PSC exam MCQ (371): INCLUDE-style exam items | **None** |
| or | 0 | none yet | `odia-gsm8k`: model-translated | **None** |
| pa | 0 | none yet | none | **None** |
| as | 0 | none yet | `AssameseQA` author-written half: passages and span answers, F5-like | **None**; one candidate to ask TSAI and Team 9 about |

The exam MCQ sets on the Hub (`snegha24/Tamil_tnpscExam`, `roshansk23/Malayalam_KPSC_MCQ_Datasets`) have the
same columns as the INCLUDE benchmark (`CohereLabs/include-base-44`, which has Tamil, Telugu and Malayalam). That
they are INCLUDE items is our reading, not checked. Facts and general knowledge are also outside the v0 families
(`indic_prompts_v0.md` §3).

**Gap (RL):** no human-written Indic problems with exact answers exist for these languages outside benchmarks. Every
template must be written by a speaker and checked by a second Team 2 reader. Start with F1 and F6 (integer answers)
in every language, then F2 for mr, F4 where the script has its own digits, and F5 for te and kn.

## 4. Language purity (task 0)

Task 0's per-document language check (two language-ID tools and a stop-word list) is being built in Team 2 and is
not on main yet, so language purity is still to be measured with it on every set we accept. Below is a **script**
check only:
the dominant Unicode script of each row, and whether it holds at least 0.8 of the row's letters. Script is not
language: Deva covers hi, mr and sa, and Beng covers bn and as.

| Set | te | ta | kn | mr (Deva) | gu | ml | or | pa | as (Beng) |
|---|---|---|---|---|---|---|---|---|---|
| `aya_dataset` train, all rows (col-scan) | 8,117 / 8,439 | 13,990 / 14,133 | 334 / 334 | 3,513 / 3,545 | 3,979 / 3,989 | 1,748 / 1,749 | — | 6,366 / 6,385 | — |
| indic-align `Dolly_T`, all rows (col-scan) | 14,992 | 14,997 | 14,992 | 14,996 | 14,994 | 15,000 | 14,993 | 14,990 | 14,992 |

- Telugu `aya_dataset` has 65 rows whose letters are mostly Latin (0.77%). They are romanised or English, and count
  against the 1% ceiling.
- First-rows checks (up to 100 rows) of the language-specific sets are in the CSV column `script_snapshot`.
  `odia_domain_knowledge_503` is English. `kannada-math-qa` mixes English and Kannada (18 of 100 first rows reach
  0.8 Kannada script).

## 5. Long context (8k–32k tokens)

Counted with `long_docs_v1.py` on TSAI's corpus-v1 train shards of 30 Nov (all 21 staged Indic packs, 22 shards;
p1536; tokens per document from each shard's `idx.npy`, EOS included), by pack kind. "Native" = the staged packs that
are not `sangraha-s`. The sample-v0 counts of 29 Nov are given before the arrow.

| Lang | Native docs 8,192–32,768: sample v0 → **corpus v1** | Native tokens: sample v0 → **corpus v1** | Native over 32,768 | Translated (`sangraha-s`) docs (tokens), corpus v1 | Translated over 32,768 |
|---|---:|---:|---:|---:|---:|
| te | 32 → **219** | 387,271 → **2,923,643** | 0 → 8 | 143 (1,749,540) | 0 |
| kn | 12 → **110** | 132,883 → **1,322,903** | 1 → 9 | 215 (2,770,591) | 1 |
| mr | 35 → **236** | 463,604 → **3,043,547** | 1 → 7 | | |
| gu | 33 → **250** | 441,325 → **3,315,113** | 3 → 12 | | |
| ta | 16 → **222** | 222,574 → **2,873,689** | 0 → 11 | 185 (2,443,423) | 3 |
| ml | no shard → **331** | → **4,452,413** | → 16 | | |
| or | no shard → **92** | → **1,177,440** | → 13 | | |
| hi | 47 → **171** | 533,691 → **2,006,306** | 1 → 3 | 68 (742,976) | 0 |
| bn | 74 → **411** | 989,476 → **5,223,409** | 3 → 26 | | |
| sa | 236 → **1,012** | 3,589,454 → **16,097,607** | 60 → 212 | | |
| **Total** | 485 → **3,054** | 6,760,278 → **42,436,070** | 69 → **317** | **611 (7,706,530)** | **4** |

pa and as have no pack. Corpus v1 has no `ind-hi-hplt` shard.

**For Team 10:** use the corpus-v1 figure, **3,054 native documents of 8k–32k tokens (42.4M tokens), plus 317 over
32k**. The earlier figures were on the sample-v0 shards: 543 (28 Nov, `ind-hi-hplt` included), then 485 (29 Nov, staged
packs only). The translated packs are machine-translated text, so they are not native long documents.

These are raw documents with no questions. Long-context SFT needs readers to write Q&A on them. They come from
pre-training packs, so a document used for long-context SFT must be checked against the pre-training split.

## 6. Per-language summary against Team 10's numbers

Team 10 asks for Indic SFT at 15% of the SFT mix, about 150k–300k dialogues (about 0.8B tokens) across 10
languages, and 2,000–10,000 RL prompts. Team 10 gives no per-language split. Below, an even split is our
assumption: 15k–30k dialogues and 200–1,000 prompts per language.

| Lang | Human-written (aya train; apache-2.0) | Human-templated (#399; apache-2.0) | Translated from human data (IndicTrans2; cc-by-4.0, Dolly_T also cc-by-sa-3.0) | Model-made or translated from model data (licences in §1) | SFT | Human-written as share of 15k–30k | RL templates | RL | Native long docs 8k–32k (corpus v1) |
|---|---:|---:|---:|---|---|---|---:|---|---:|
| te | 8,439 | 474,419 (467,090 news) | 34,920 | large (Updesh, Rag-Suite, Alpaca/GPTeacher) | **Partial** | 28–56% | 0 (2 in writing) | **None** | 219 |
| ta | 14,133 | 5,192 | 34,920 | large | **Partial** (best) | 47–94% (64–129% with templated) | 2 (F1) | **Partial** | 222 |
| kn | 334 | 0 | 34,920 | large (some gated) | **Partial** (tiny) | 1–2% | 0 | **None** | 110 |
| mr | 3,545 | 0 | 34,920 | large | **Partial** | 12–24% | 0 | **None** | 236 |
| gu | 3,989 | 0 | 34,920 | large | **Partial** | 13–27% | 0 | **None** | 250 |
| ml | 1,749 | 0 | 34,920 | large | **Partial** | 6–12% | 0 | **None** | 331 |
| or | 0 | 0 | 34,920 | OdiaGenAI translations, Updesh, Rag-Suite | **None** | 0% | 0 | **None** | 92 |
| pa | 6,385 | 0 | 34,920 | large | **Partial** | 21–43% | 0 | **None** | no pack |
| as | 0 (MultiNativQA 1,131 and AssameseQA half are native) | 0 | 34,920 | large | **None** in aya; a little native QA | not in Team 10's ten | 0 | **None** | no pack |

- The 34,920 translated items are the same in every language, and `convert.py` trains one language per item, so
  they add 34,920 dialogues in total, not 34,920 per language.
- RL: at 200 checked items per template, ta's 2 templates give 400 items. That is 40–200% of an even share, all in
  one family. Every other language is at 0.
- Tokens on p1536 were not measured in this version (Gap). The Bengali file gives 80–470 tokens per row for
  comparable sets.

## 7. What must be written or translated

1. **Every language:** native instructions in everyday domains (government forms, health, farming, money),
   multi-turn chat (no native multi-turn set exists in any of the nine languages), and Q&A on long native
   documents for the 8k–32k band.
2. **RL templates in every language**, F1 and F6 first, then F2 (mr), F4 and F5 (te, kn). Each one is written by
   a speaker and checked by a second Team 2 reader.
3. **Math and code:** word problems with worked solutions written in the language, and code explanations in the
   language. Translating English solutions is the method Session 17 warns against.
4. **Odia** needs everything: we found no human-written instruction data. **Kannada** has only 334 human rows and is
   next. Malayalam (1,749) follows.
5. **Translation, if TSAI accepts translationese:** IndicTrans2 (MIT, open weights) is the translator the licence
   table already accepts. Only human-written English sources should be translated, not model-made ones.

## 8. Open items and next steps

1. Team 10 and TSAI: mark IndicSentiment-inst and IndicXParaphrase-inst excluded in every language (extends #970 §4).
2. Team 10: cap `Telugu-news-articles` (467,090 rows, web-scraped news, two tasks) in the SFT mix.
3. TSAI rulings: indic-align `WikiHow`; the Llama-, Mixtral- and Qwen-made sets under the 28 Nov rule (Updesh's
   licence also forbids redistribution); OdiaGenAI sets whose making is not stated.
4. Team 9: are the exam MCQ sets INCLUDE items? Can AssameseQA's author-written half be told apart from its IndicQA half?
5. Templates: te F1 and F6 first. `teams/02-data-b/readers.md` (2 Nov) has two readers each for te, kn, ta and bn,
   one each for or and ml, and none for mr, gu or pa. So a second reader for or and ml, and both readers for mr,
   gu and pa, must come from other teams. Template authors for kn, mr, gu, ml, or and pa: Gap.
6. Team 10: use section 5's corpus-v1 figure (3,054 native documents, 42.4M tokens, plus 317 over 32k), not the
   sample-v0 figures (543 on 28 Nov, 485 on 29 Nov).
7. Run the task 0 language check on every accepted set when it is on main. Count p1536 tokens for the accepted sets.
8. Not verified: row counts of the gated Kannada sets, `oss-codes`, IndicQA, IndicSentiment, MILU and INCLUDE;
   per-language rows of `l3cube-pune/indic-squad` (1,185,160 train rows over 10 languages, machine-translated SQuAD);
   translators where the card is silent.

## Commands

**Section 5** (in this folder; standard library + numpy), on the corpus-v1 shards (30 Nov; 0.06 s):

```bash
ARROW_DEFAULT_MEMORY_POOL=system python3 -I long_docs_v1.py --shards-dir <corpus-v1 shards> \
    --staged ../mix/staged_corpus_v1_indic.txt
total native: 3054 docs, 42,436,070 tokens, 317 over 32,768
total translated: 611 docs, 7,706,530 tokens, 4 over 32,768
```

The same command on the sample-v0 shards (29 Nov, 0.11 s) gave native 485 documents (6,760,278 tokens, 69 over
32,768), not-staged 58 and translated 194.

**Sections 1 to 4** (scripts and inputs in `inventory_v1/`; Python stdlib, pyarrow for Parquet; counts only, no row
text kept; no token sent). Run on 29 Nov 2026, 16:40–17:15 UTC:

```bash
cd teams/02-data-b/post_training/inventory_v1
python3 -I make_list.py ids2.txt list2.tsv                       # Hub API, card, /size, /splits URL per dataset id
python3 -I fetch.py list1.tsv downloads/                         # and list2.tsv to list4.tsv; logs to downloads/fetch_log.tsv
python3 -I aya_ls_table.py downloads/ counts/ aya_ls_table.tsv   # aya_collection rows per language and subset
ARROW_DEFAULT_MEMORY_POOL=system python3 -I remote_parquet.py crosstab <aya_dataset train parquet URL> language_code annotation_type
ARROW_DEFAULT_MEMORY_POOL=system python3 -I remote_parquet.py meta <indic-align parquet URL>        # rows, nulls per column
ARROW_DEFAULT_MEMORY_POOL=system python3 -I col_scripts.py <indic-align parquet URL> <column>      # Dolly_T rows; Anudesh by script
ARROW_DEFAULT_MEMORY_POOL=system python3 -I aya_purity.py <aya_dataset train parquet URL> aya_dataset_script_snapshot.tsv
python3 -I probe_rows.py downloads/ probe_spec1.tsv probe1.tsv   # and probe_spec2.tsv to probe2.tsv: first-rows script check
python3 -I build_csv.py downloads/ ../indic_inventory_v1.csv     # 343 rows
```

- `fetch_log.tsv` is the log of the 29 Nov run: 455 requests, each with its UTC time, HTTP status, bytes, sha256 and URL.
  The downloaded cards and API answers are third-party files, so they are not committed; the sha256 lets anyone check
  a re-fetch.
- `aya_ls_table.tsv`, `aya_dataset_script_snapshot.tsv`, `probe1.tsv` and `probe2.tsv` are the count outputs of that run.
- `build_csv.py` writes one CSV row per `add()` call with the counts read from those outputs, so every number in the
  CSV can be traced to its line. Rerun on 30 Nov with the corpus-v1 long-document rows: 343 rows, identical to the
  committed CSV.

## Checks

- The same methods reproduce the merged files' numbers: `aya_dataset` hin 1,153 (#938) and ben 1,534 = 750 + 784
  (#970); `aya_collection` Bengali news 19,096, `Xlel_wd-inst` 9,408 and translated 4,120,142 (#970).
- Two independent counts agree: `aya_dataset` per language from `/statistics` and from the column scan;
  Telugu news 467,090 from `aya_collection` statistics and from `/size` of its upstream repo.
- Not reproduced by a second person yet.

## Sources

- Team 10 request, licence table, Indic RL rules and templates: `teams/10-post-training/docs/data_request_teams1_2_v1.md`,
  `licences/licence_table.md`, `rl/indic_prompts_v0.md`, `rl/indic/templates/indic_templates.yaml` (main `4464cddb`);
  #399 (`teams/12-quantization/docs/aya_licence_check.md`), #781, #932, #938, #970.
- HF API `https://huggingface.co/api/datasets/<id>` and datasets-server `https://datasets-server.huggingface.co/{size,splits,statistics,first-rows}?dataset=<id>`,
  read 29 Nov 2026 (UTC), revisions in the CSV; cards at `https://huggingface.co/datasets/<id>`.
- indic-align generators: arXiv 2403.06350. Session 17 (SFT), section on Indic instruction data.
