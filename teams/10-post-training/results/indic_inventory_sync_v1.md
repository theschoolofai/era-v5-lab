# Team 10 Sync: Team 2 Indic Post-Training Inventory ([PR #1039](https://github.com/theschoolofai/era-v5-lab/pull/1039))

29 November 2026 (updated 30 November 2026). Team 10. **Refs [#1043](https://github.com/theschoolofai/era-v5-lab/issues/1043).**
Reconciles Team 2's 8+1-language Indic inventory (`te, ta, kn, mr, gu, ml, or, pa, + as`, `teams/02-data-b/post_training/indic_inventory_v1.md`, `long_docs_v1.py`, `main` `f8e71dd5`) with Team 10's SFT converter, RL prompt inventory, `sample-v0` long-context figures, and open TSAI / Team 9 rulings.

## 1. Converter Fix (`sft/convert.py`, landed in `#1040`)

Team 2 (`#970` §4 and `#1039` §1) confirmed that `CohereLabs/aya_collection`'s `templated_indic_sentiment` (`IndicSentiment-inst`) and `templated_indic_paraphrase` (`IndicXParaphrase-inst`) contain benchmark evaluation items (`1,156–2,673` rows per Indic language). Previously `sft/convert.py` included both in `AYA_COLLECTION_SUBSETS` (10 subsets).

- **Action taken (`#1040`):** Moved `templated_indic_sentiment` and `templated_indic_paraphrase` to `AYA_COLLECTION_BENCHMARK_EXCLUDED` inside `AYA_COLLECTION_EXCLUDED` in `sft/convert.py`, leaving the **8** non-benchmark subsets (`bengali_news`, `tamil_stories`, `tamil_thirukkural`, `telugu_food`, `telugu_jokes`, `telugu_news`, `telugu_poems`, `telugu_riddles`) under `TSAI reserves`. Both excluded benchmark subsets are also marked `excluded (benchmark)` in `licences/licence_table.md` and `sft/results/sft_v1_hf_pins.json`.
- **Tests updated:** `sft/test_convert.py::test_aya_collection_reads_only_the_eight_usable_subsets_and_proposal_languages` verifies the 8-subset list and fails if either benchmark subset returns.
- **Remaining mix guardrails (when Stage 1 SFT packs are built):**
  1. Cap `templated_telugu_news` (`467,090` of `474,419` Telugu templated rows) per `sft/sft_mix_proposal.md` so news headline<->article rows do not swamp the Indic slice.
  2. Use only `CohereLabs/aya_dataset` `train` split; treat the `250`-row Telugu `test` split as held-out evaluation.
  3. Account for the `65` Latin-script rows in Telugu `aya_dataset` (`65 / 8,439 = 0.77%`) against Team 10's `1%` romanised ceiling, and run Team 2's Task 0 language-ID purity check once merged on `main`.
  4. Rerun `sft/sft_v1_records.py` on `sft-indic-aya-collection` (8 subsets) before any Stage 1 admission (`sft/results/sft_v1_close.md`).

### 1b. Every Source & Subset `sft/convert.py` Reads (Issue `#1043` Step 1)

Every entry in `sft/convert.py::ADAPTERS`, plus every subset of `CohereLabs/aya_collection`, its split/file path, and its upstream dataset (`#399`, `#1039`, `licences/licence_table.md`):

#### Indic sets in `sft/convert.py` (including all `CohereLabs/aya_collection` subsets)

| `convert.py` Set / Subset | HF Dataset | Split / Path Read | Upstream Dataset / Source | Status in `convert.py` & `licence_table.md` |
|---|---|---|---|---|
| `sft-indic-aya-dataset` | `CohereLabs/aya_dataset` | `train` (`data/train-00000-of-00001.parquet`; 10 target langs only) | Human-written Aya annotations (`test` split `250` `te` rows not read) | `TSAI reserves` |
| `sft-indic-indic-align-oasst-t` | `ai4bharat/indic-align` | `train` (`indicalign-instruct/oasst/oasst.parquet`) | `OpenAssistant/oasst1` (human), IndicTrans2-translated | `TSAI reserves` |
| `sft-indic-indic-align-dolly-t` | `ai4bharat/indic-align` | `train` (`indicalign-instruct/dolly/Dolly.parquet`, context-free rows) | `databricks/databricks-dolly-15k` (human), IndicTrans2-translated | `allowed (CC-BY-SA, attribution needed)` |
| `sft-indic-aya-collection` -> `templated_bengali_news` | `CohereLabs/aya_collection` | `train` (`templated_bengali_news/train-00000-of-00001.parquet`) | `News-summary-instruct` (Bengali news summarization, CC0-1.0, `#399`) | Read (`TSAI reserves`) |
| `sft-indic-aya-collection` -> `templated_tamil_stories` | `CohereLabs/aya_collection` | `train` (`templated_tamil_stories/train-00000-of-00001.parquet`) | `TamilStories` (scraped Tamil short stories, Apache-2.0, `#399`) | Read (`TSAI reserves`) |
| `sft-indic-aya-collection` -> `templated_tamil_thirukkural` | `CohereLabs/aya_collection` | `train` (`templated_tamil_thirukkural/train-00000-of-00001.parquet`) | `Thirukkural-instruct` (Thirukkural verses + meanings, Apache-2.0, `#399`) | Read (`TSAI reserves`) |
| `sft-indic-aya-collection` -> `templated_telugu_food` | `CohereLabs/aya_collection` | `train` (`templated_telugu_food/train-00000-of-00001.parquet`) | `Telugu-food-recipes` (web-scraped Telugu recipes, Apache-2.0, `#399`) | Read (`TSAI reserves`) |
| `sft-indic-aya-collection` -> `templated_telugu_jokes` | `CohereLabs/aya_collection` | `train` (`templated_telugu_jokes/train-00000-of-00001.parquet`) | `Telugu-jokes` (web-scraped Telugu jokes, Apache-2.0, `#399`) | Read (`TSAI reserves`) |
| `sft-indic-aya-collection` -> `templated_telugu_news` | `CohereLabs/aya_collection` | `train` (`templated_telugu_news/train-00000-of-00001.parquet`) | `Telugu-news-articles` / `SuryaKrishna02/aya-telugu-news-articles` (web-scraped Telugu news, Apache-2.0, `#399`/`#1039`) | Read (`TSAI reserves`, cap required) |
| `sft-indic-aya-collection` -> `templated_telugu_poems` | `CohereLabs/aya_collection` | `train` (`templated_telugu_poems/train-00000-of-00001.parquet`) | `Telugu-poems` (web-scraped Telugu poetry, Apache-2.0, `#399`) | Read (`TSAI reserves`) |
| `sft-indic-aya-collection` -> `templated_telugu_riddles` | `CohereLabs/aya_collection` | `train` (`templated_telugu_riddles/train-00000-of-00001.parquet`) | `TeluguRiddles` (web-scraped riddles, Apache-2.0, `#399`) | Read (`TSAI reserves`) |
| `templated_indic_sentiment` | `CohereLabs/aya_collection` | `train` (`templated_indic_sentiment/train-00000-of-00001.parquet`) | `IndicSentiment-inst` (IndicXTREME sentiment benchmark, MIT, `#970`/`#1039`) | **Excluded (benchmark, all langs)** (`AYA_COLLECTION_EXCLUDED`) |
| `templated_indic_paraphrase` | `CohereLabs/aya_collection` | `train` (`templated_indic_paraphrase/train-00000-of-00001.parquet`) | `IndicXParaphrase-inst` (IndicXTREME paraphrase benchmark, MIT, `#970`/`#1039`) | **Excluded (benchmark, all langs)** (`AYA_COLLECTION_EXCLUDED`) |
| `templated_hindi_headline` | `CohereLabs/aya_collection` | `train` (not read) | `Hindi-article-generation` (web-scraped Hindi news, CC BY-NC-SA 4.0) | Excluded (`AYA_COLLECTION_EXCLUDED`) |
| `templated_hindi_news` | `CohereLabs/aya_collection` | `train` (not read) | `Hindi-article-summarization` (Kaggle Hindi summarization, CC BY-SA 4.0) | Pending TSAI (`AYA_COLLECTION_PENDING_TSAI`) |

#### Non-Indic sets in `sft/convert.py::ADAPTERS` (all split/file specs)

| `convert.py` Set | HF Dataset | Split / Path Read | Upstream Dataset / Source |
|---|---|---|---|
| `sft-code-commitpackft` | `bigcode/commitpackft` | `train` (`data/*/data.jsonl`, 277 langs) | Permissive GitHub commits |
| `sft-code-codeforces-cots` | `open-r1/codeforces-cots` | `solutions` (`solutions/*`) | Codeforces problems + DeepSeek-R1 CoT |
| `sft-code-swe-rebench-openhands` | `nebius/SWE-rebench-openhands-trajectories` | `train` (`trajectories.parquet`) | SWE-rebench GitHub PRs + Qwen3-Coder-480B |
| `sft-code-nemotron-cuda` | `nvidia/Nemotron-SFT-CUDA-v1` | `train` (`data/train.jsonl`) | Synthetic CUDA tasks + GLM-4.7 |
| `sft-code-nemotron-cascade-swe` | `nvidia/Nemotron-Cascade-SFT-SWE` | `train` (`swe_{localization,repair,testgen}.jsonl`) | Open-source GitHub repos + DeepSeek-R1-0528 |
| `sft-code-opencodereasoning` | `nvidia/OpenCodeReasoning` | `split_0` (`split_0/*`) | TACO / APPS / CodeContests + DeepSeek-R1 |
| `sft-code-opencodereasoning-2` | `nvidia/OpenCodeReasoning-2` | `train/python` (`train-00000-of-00070.parquet` prefix; full join via `prepare_ocr2.py`) | TACO / APPS / `code_contests` + DeepSeek-R1 (`codeforces` held) |
| `sft-code-swe-zero-openhands` | `nvidia/SWE-Zero-openhands-trajectories` | `train` (`data/*`, 64 shards) | R2E-Gym-Subset + Qwen3-Coder-480B |
| `sft-code-nemotron-terminal` | `nvidia/Nemotron-Terminal-Corpus` | `train` (`dataset_adapters/code.parquet`) | Terminal tasks + DeepSeek-V3.2 |
| `sft-code-nemotron-opencode` | `nvidia/Nemotron-SFT-OpenCode-v1` | `train` (`agent_skills/data.jsonl`) | gpt-oss-120b + Qwen3-Coder-480B |
| `sft-agentic-nemotron-agentic-v1` | `nvidia/Nemotron-Agentic-v1` | `train` (`data/tool_calling.jsonl`) | Glaive-FC-v2 / synthetic + Qwen3 / gpt-oss-120b |
| `sft-agentic-nemotron-sft-agentic-v2-tool-calling` | `nvidia/Nemotron-SFT-Agentic-v2` | `train` (`data/tool_calling.jsonl`) | Synthetic multi-turn tool use + DeepSeek-V3.2 / GLM-4.6 |
| `sft-salesforce-xlam-60k` | `Salesforce/xlam-function-calling-60k` | `train` (`xlam_function_calling_60k.json`) | APIGen (`Mixtral-8x22B-Instruct`, `DeepSeek-V2-Chat`) |
| `sft-math-nemotron-math-v2` | `nvidia/Nemotron-Math-v2` | `train` (`data/*.parquet`, 5 files) | AoPS / Math StackExchange + gpt-oss-120b |
| `sft-math-nemotron-sft-math-v4` | `nvidia/Nemotron-SFT-Math-v4` | `train` (`data/*`, 12 shards) | AoPS / Math StackExchange + DeepSeek-V4-Pro |
| `sft-rl-math-openmathreasoning` | `nvidia/OpenMathReasoning` | `cot` (`data/cot-*`, 144 shards) | AoPS competition problems + DeepSeek-R1 / QwQ-32B |
| `sft-math-openr1-math` | `open-r1/OpenR1-Math-220k` | `all/train` (`all/train-*`, 20 shards) | NuminaMath-1.5 AoPS + DeepSeek-R1 |
| `sft-math-openr1-math-raw` | `open-r1/OpenR1-Math-Raw` | `train` (`data/*`, 39 shards, verified rows) | NuminaMath-1.5 + DeepSeek-R1 |
| `sft-math-nemotron-proofs` | `nvidia/Nemotron-Math-Proofs-v1` | `train` (`data/lean.jsonl`) | AoPS / Lean 4 formal proofs + gpt-oss-120b / Goedel-Prover-V2 |
| `sft-math-nemotron-proofs-v3-sft` | `nvidia/Nemotron-Math-Proofs-v3-SFT` | `train` (`data/*.jsonl`, 10 files) | AoPS proof problems + DeepSeek-V4-Pro |
| `sft-stem-code-openthoughts3` | `open-thoughts/OpenThoughts3-1.2M` | `train` (`data/*.parquet`, 120 shards) | OpenThoughts3 prompts + QwQ-32B |
| `sft-bespoke-stratos-17k` | `bespokelabs/Bespoke-Stratos-17k` | `train` (`data/train-00000-of-00001.parquet`) | APPS / TACO / AoPS / GPQA-like prompts (not test) + DeepSeek-R1 |
| `sft-science-nemotron-science` | `nvidia/Nemotron-Science-v1` | `train` (`data/MCQ.jsonl`) | Synthetic STEM MCQs + gpt-oss-120b |
| `sft-science-nemotron-science-v2` | `nvidia/Nemotron-SFT-Science-v2` | `train` (`syn_mcq.jsonl`) | Synthetic science MCQs + open-weight generators |
| `sft-science-glm51-phd` | `Jackrong/GLM-5.1-Reasoning-1M-Cleaned` | `train` (`PHD-Science.jsonl` config) | PhD science prompts + GLM-5.1 |
| `sft-chat-nemotron-if-v1` | `nvidia/Nemotron-Instruction-Following-Chat-v1` | `train` (`data/structured_outputs.jsonl`, non-admitted) | Synthetic structured IF (`licence_table` flags generator; not admitted) |
| `sft-chat-nemotron-if-v2` | `nvidia/Nemotron-SFT-Instruction-Following-Chat-v2` | `train` (`data/reasoning_on.jsonl`) | Synthetic IF + Kimi-K2 / GLM-4.6 / Qwen3 / gpt-oss-120b |
| `sft-oasst2` | `OpenAssistant/oasst2` | `train` (`data/train-00000-of-00001-88ba0162028a73fc.parquet`, `synthetic=False`) | Human OpenAssistant v2 crowdsourced trees |
| `sft-dolly-15k` | `databricks/databricks-dolly-15k` | `train` (`databricks-dolly-15k.jsonl`) | Human Databricks employee instructions |

## 2. Per-Language SFT, Long-Context, and RL Inventory (All 10 Target Languages + `as`)

Combining Team 2 `#938` (`hi`), `#970`/`#1004` (`bn`), and `#1039` (`te, ta, kn, mr, gu, ml, or, pa, + as`):

| Lang | `aya_dataset` train (human) | `aya_collection` 8 non-bench subsets | `indic-align` `OpenAssistant_T + Dolly_T` (IndicTrans2) | Native long docs `8k–32k` (`long_docs_v1.py`, `p1536`, **`sample-v0 shards`**) | Over `32k` | `sangraha-s` translated `8k–32k` | RL `train` templates (`f8e71dd5`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hi` | 1,153 | 0 (`templated_hindi_news` pending TSAI) | 34,920 (shared items) | 47 | 1 | 55 | 4 (`+2` in `#932`) |
| `bn` | 1,534 | 19,096 (`bengali_news`) | 34,920 (shared items) | 74 | 3 | — | 0 |
| `ta` | 14,133 (`7,945` orig) | 5,192 (`Thirukkural` 3,990, `stories` 1,202) | 34,920 (shared items) | 16 | 0 | — | 2 (`F1` only) |
| `te` | 8,439 (`6,634` orig; `65` Latin) | 474,419 (`467,090` news — **cap**) | 34,920 (shared items) | 32 | 0 | 75 | 0 (`te` F1/F6 in writing) |
| `pa` | 6,385 (`5,018` orig) | 0 | 34,920 (shared items) | no shard | — | — | 0 |
| `gu` | 3,989 (`3,100` orig) | 0 | 34,920 (shared items) | 33 | 3 | — | 0 |
| `mr` | 3,545 (`2,513` orig) | 0 | 34,920 (shared items) | 35 | 1 | — | 0 |
| `ml` | 1,749 (`772` orig) | 0 | 34,920 (shared items) | no shard | — | — | 0 |
| `kn` | 334 (`126` orig) | 0 | 34,920 (shared items) | 12 | 1 | 64 | 0 |
| `or` | **0** | 0 | 34,920 (shared items) | no shard | — | — | 0 |
| `as` (beyond Team 10's 10) | **0** (`MultiNativQA` 1,131; `AssameseQA` ~half) | 0 | 34,920 (shared items) | no shard | — | — | 0 |
| **Total (10 target langs, excl. `sa`)** | **41,261** (`0` multi-turn; `14–28%` of `150k–300k`) | **498,707** (`467,090` is Telugu news) | **34,920 total dialogues** (1 lang trained/item) | **249** (`3,170,824` tok) | **9** | **194** (`2,445,191` tok) | **6** (`4 hi`, `2 ta`) |
| `sa` (long-doc shard only) | — | — | — | 236 | 60 | — | — |
| **Total (18 `sample-v0 shards`, incl. `sa`)** | — | — | — | **485** (`6,760,278` tok) | **69** | **194** (`2,445,191` tok) | — |

- **Long-context figure corrected (`sample-v0 shards`):** Team 10 uses **`485` native staged documents (`6,760,278` tokens, `69` over 32,768) across the 18 `sample-v0 shards`** (`249` native documents, `3,170,824` tokens, `9` over 32,768 across Team 10's 10 target languages excluding `sa`) from `long_docs_v1.py`, replacing Team 2's 28 Nov `543` native / `7.5M` tokens / `70` over 32k estimate (which included `58` docs / `717,585` tokens / `1` > 32k from `ind-hi-hplt`, not staged for corpus v1). These are raw pre-training documents with no Q&A; any long-context SFT Q&A written on them must be split-checked against pre-training. `sangraha-s` (`194` docs) is machine-translated, not native. Rerun `long_docs_v1.py` once `ml`, `or`, `pa` corpus-v1 shards are staged.
- **Indic math & code reasoning gap:** Team 2 found **0** human-written, non-benchmark math or code reasoning sets across all 8 languages (`te..pa`); `oss-codes/Coding-Conversational-Dataset-Indic` remains `excluded`, and every math/code dataset checked (`MGSM`, `global-MGSM`, `ai4bharat/indic-{gsm8k,math-500,jee-bench,aime-2026,frontier-math,humaneval,mbpp}`, `sarvamai/gsm8k-indic`, `Vishal0407/GSM8K_TAMIL`, `kannada-math-qa`, `marathi_reasoning_benchmark`, `odia_reasoning_benchmark`) is benchmark or model-translated (`Updesh`, `tiny-aya-l2-thinker`, `odia-gsm8k`).
- **Indic RL template & reader gap:** Outside `hi` (4 + `#932`) and `ta` (2 F1), every language is at `0` `train` templates (`te` F1/F6 in writing). `teams/02-data-b/readers.md` lacks a second reader for `or` and `ml` and both readers for `mr`, `gu`, and `pa` (cross-team or external speakers needed for sign-off).

## 3. Benchmark Exclusions (`licences/licence_table.md`) & Open Rulings

- **Logged as `excluded` in `licences/licence_table.md` and `sft/results/sft_v1_hf_pins.json`:**
  - `CohereLabs/aya_collection` `templated_indic_sentiment` (`IndicSentiment-inst`) and `templated_indic_paraphrase` (`IndicXParaphrase-inst`) — `excluded (benchmark)` in every language (`#970`, `#1039`, `#1040`, `#1043`).
  - `DebasishDhal99/punjabi-instruction-dataset` (`245,165` rows — built from `IndicQuestionGeneration` / `IndicHeadlineGeneration` benchmark sets).
  - `narendarcodes/Telugu-MultiTask-Instruct-77K` (aggregate containing TyDi QA benchmark + `aya` rows).
  - `Vishal0407/GSM8K_TAMIL`, `sarvamai/gsm8k-indic`, `anirudhlakhotia/kannada-math-qa`, `sohamnilvaze/marathi_reasoning_benchmark`, `Piyushdash94/odia_reasoning_benchmark`, `ai4bharat/indic-{gsm8k,math-500,jee-bench,aime-2026,frontier-math,humaneval,mbpp}`, `CohereLabs/global-mgsm`, `juletxara/mgsm`.
  - `OdiaGenAI/hardcode_odia_qa_105` (names another assistant) and `OdiaGenAI/odia_domain_knowledge_503` (English text, `0/100` Odia) are skipped as non-target data.
- **Open TSAI rulings needed (`#1039` §8):**
  1. `ai4bharat/indic-align` `WikiHow` (`20,313`/lang): whether wikiHow DMCA takedown (28 Nov HellaSwag rule) excludes it.
  2. `ai4bharat/indic-align` `Indic_ShareLlama`, `Wiki_Conv`, `Wiki_Chat` (`360,860`/lang, Llama-2-70B-Chat / Mixtral-8x7B) and `Anudesh` (Llama-2-70B): re-evaluation under 28 Nov rule.
  3. `microsoft/Updesh_beta` (Qwen3-235B / Llama-3.1-405B): MS Research License forbids commercial use and redistribution.
  4. `OdiaGenAI/{Odia_Alpaca_instructions_52k,dolly-odia-15k,gpt-teacher-instruct-odia-18k,odia_context_qa_98k}` (translator/generator unstated) and `tripathysagar/odia-gsm8k` (`7,473` train, Cursor Composer 2.5-fast, SFT-only candidate; `test` is GSM8K benchmark).
  5. `axom-ai/axomai-assamese-sft-corpus` (proprietary commercial restriction), `QCRI/MultiNativQA` `assamese_in` (`1,131` train, CC-BY-NC-SA-4.0), and whether Assamese (`as`) is added to the 10-language scope.
  6. Indic SFT volume decision: human `aya_dataset` (`41,261`, `0` multi-turn, `0` Odia) + capped `aya_collection` (`8` subsets across `bn/ta/te` only) is below the `150k–300k` 15% Indic SFT share; TSAI decides whether to admit `indic-align` `OpenAssistant_T` + `Dolly_T` (`34,920` total) despite translationese and/or approved model-translated sets (`Indic-Rag-Suite`, translated Alpaca/GPTeacher, `l3cube-pune/indic-squad`).
- **Open Team 9 checks needed (`#1039` §8 & `#1043` Step 2):**
  1. Confirm which upstream/benchmark sources of `sft/convert.py` (including `templated_indic_sentiment` / `templated_indic_paraphrase` and `aya_collection` news subsets) are in the eval plan, and run v2/v3 fingerprints on those rows (`#1043` Step 2).
  2. ~~Confirm whether `snegha24/Tamil_tnpscExam` (516) and `roshansk23/Malayalam_KPSC_MCQ_Datasets` (371) match `CohereLabs/include-base-44` (`INCLUDE` benchmark).~~ **Answered by Team 9 on `#1039` (30 Nov):** KPSC 371 of 371 and TNPSC 325 of 516 questions are byte-identical to INCLUDE items (same options and answer). Both sets are `excluded (benchmark)` in full in `licences/licence_table.md` (`sft-indic-malayalam-kpsc-mcq`, `sft-indic-tamil-tnpsc-exam`). Neither is read by `sft/convert.py`, so no SFT output changes.
  3. ~~Confirm whether `sankhyahrick/AssameseQA`'s author-written half can be cleanly separated from its `IndicQA` benchmark half.~~ **Answered by Team 9 on `#1039` (30 Nov):** yes, by matching against IndicQA, not by a column. `datasetQA.csv` is the 1,001 author-written rows; the other 1,225 rows of `train.csv`/`test.csv` are byte-identical to IndicQA Assamese and `combined_dataset.csv` adds 110 more (25 on IndicQA passages). Team 10 proposes `datasetQA.csv` only (CC-BY-4.0, attribution) and records it as `TSAI reserves` (`sft-indic-assameseqa-author`); the IndicQA half is `excluded (benchmark)`. Assamese stays outside the 10-language scope until TSAI rules (§3, open ruling 5). INCLUDE and IndicQA are not in fingerprints v2/v3, so `decontam_check.py` cannot catch these sets; Team 9 suggests adding INCLUDE (ta, ml, te) and IndicQA to the next set.
  4. Run Task 0 per-document language-ID purity check on accepted Indic sets once merged on `main`.
