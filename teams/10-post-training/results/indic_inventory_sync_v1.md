# Team 10 Sync: Team 2 Indic Post-Training Inventory ([PR #1039](https://github.com/theschoolofai/era-v5-lab/pull/1039))

29 November 2026. Team 10. Reconciles Team 2's 8+1-language Indic inventory (`te, ta, kn, mr, gu, ml, or, pa, + as`, `teams/02-data-b/post_training/indic_inventory_v1.md`, `long_docs_v1.py`, `main` `4464cddb` context) with Team 10's SFT converter, RL prompt inventory, long-context figures, and open TSAI / Team 9 rulings.

## 1. Converter Fix Landed Here (`sft/convert.py`)

Team 2 (`#970` §4 and `#1039` §1) confirmed that `CohereLabs/aya_collection`'s `templated_indic_sentiment` (`IndicSentiment-inst`) and `templated_indic_paraphrase` (`IndicXParaphrase-inst`) contain benchmark evaluation items (`1,156–2,673` rows per Indic language). Previously `sft/convert.py` included both in `AYA_COLLECTION_SUBSETS` (10 subsets).

- **Action taken:** Moved `templated_indic_sentiment` and `templated_indic_paraphrase` to `AYA_COLLECTION_BENCHMARK_EXCLUDED` inside `AYA_COLLECTION_EXCLUDED` in `sft/convert.py`, leaving the **8** non-benchmark subsets (`bengali_news`, `tamil_stories`, `tamil_thirukkural`, `telugu_food`, `telugu_jokes`, `telugu_news`, `telugu_poems`, `telugu_riddles`) under `TSAI reserves`.
- **Tests updated:** `sft/test_convert.py::test_aya_collection_reads_only_the_eight_usable_subsets_and_proposal_languages` verifies the 8-subset list and confirms both benchmark subsets are in `AYA_COLLECTION_EXCLUDED`.
- **Remaining mix guardrails (when Stage 1 SFT packs are built):**
  1. Cap `templated_telugu_news` (`467,090` of `474,419` Telugu templated rows) per `sft/sft_mix_proposal.md` so news headline<->article rows do not swamp the Indic slice.
  2. Use only `CohereLabs/aya_dataset` `train` split; treat the `250`-row Telugu `test` split as held-out evaluation.
  3. Account for the `65` Latin-script rows in Telugu `aya_dataset` (`65 / 8,439 = 0.77%`) against Team 10's `1%` romanised ceiling, and run Team 2's Task 0 language-ID purity check once merged on `main`.
  4. Rerun `sft/sft_v1_records.py` on `sft-indic-aya-collection` (8 subsets) before any Stage 1 admission (`sft/results/sft_v1_close.md`).

## 2. Per-Language SFT, Long-Context, and RL Inventory (All 10 Target Languages + `as`)

Combining Team 2 `#938` (`hi`), `#970`/`#1004` (`bn`), and `#1039` (`te, ta, kn, mr, gu, ml, or, pa, + as`):

| Lang | `aya_dataset` train (human) | `aya_collection` 8 non-bench subsets | `indic-align` `OpenAssistant_T + Dolly_T` (IndicTrans2) | Native long docs `8k–32k` (`long_docs_v1.py`, `p1536`) | Over `32k` | `sangraha-s` translated `8k–32k` | RL `train` templates (`4464cddb`) |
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
| `sa` (long-doc shard only) | — | — | — | 236 | 60 | — | — |
| `as` (beyond Team 10's 10) | **0** (`MultiNativQA` 1,131; `AssameseQA` ~half) | 0 | 34,920 (shared items) | no shard | — | — | 0 |
| **Total (10 target langs)** | **41,261** (`0` multi-turn; `14–28%` of `150k–300k`) | **498,707** (`467,090` is Telugu news) | **34,920 total dialogues** (1 lang trained/item) | **485** (`6,760,278` tok) | **69** | **194** (`2,445,191` tok) | **6** (`4 hi`, `2 ta`) |

- **Long-context figure corrected:** Team 10 uses **`485` native staged documents (`6,760,278` tokens, `69` over 32,768)** from `long_docs_v1.py`, replacing Team 2's 28 Nov `543` native / `7.5M` tokens / `70` over 32k estimate (which included `58` docs / `717,585` tokens / `1` > 32k from `ind-hi-hplt`, not staged for corpus v1). These are raw pre-training documents with no Q&A; any long-context SFT Q&A written on them must be split-checked against pre-training. `sangraha-s` (`194` docs) is machine-translated, not native. Rerun `long_docs_v1.py` once `ml`, `or`, `pa` corpus-v1 shards are staged.
- **Indic math & code reasoning gap:** Team 2 found **0** human-written, non-benchmark math or code reasoning sets across all 8 languages (`te..pa`); `oss-codes/Coding-Conversational-Dataset-Indic` remains `excluded`, and every math/code dataset checked (`MGSM`, `global-MGSM`, `ai4bharat/indic-{gsm8k,math-500,jee-bench,aime-2026,frontier-math,humaneval,mbpp}`, `sarvamai/gsm8k-indic`, `Vishal0407/GSM8K_TAMIL`, `kannada-math-qa`, `marathi_reasoning_benchmark`, `odia_reasoning_benchmark`) is benchmark or model-translated (`Updesh`, `tiny-aya-l2-thinker`, `odia-gsm8k`).
- **Indic RL template & reader gap:** Outside `hi` (4 + `#932`) and `ta` (2 F1), every language is at `0` `train` templates (`te` F1/F6 in writing). `teams/02-data-b/readers.md` lacks a second reader for `or` and `ml` and both readers for `mr`, `gu`, and `pa` (cross-team or external speakers needed for sign-off).

## 3. New Benchmark Exclusions & Open Rulings (`licences/licence_table.md` Follow-Up)

Once open PRs `#985` and `#1022` merge to `main`, sync `licences/licence_table.md`, `docs/post_training_plan_v1.md`, and `results/week5_plan.md` with `#1039` without merge conflicts:

- **Benchmarks / non-train sets to log as `excluded` (or skip):**
  - `CohereLabs/aya_collection` `templated_indic_sentiment` & `templated_indic_paraphrase` (benchmark items, excluded in `sft/convert.py`) and `Xlel_wd-inst` (`-other`).
  - `DebasishDhal99/punjabi-instruction-dataset` (`245,165` rows — built from `IndicQuestionGeneration` / `IndicHeadlineGeneration` benchmark sets).
  - `narendarcodes/Telugu-MultiTask-Instruct-77K` (aggregate containing TyDi QA benchmark + `aya` rows).
  - `Vishal0407/GSM8K_TAMIL`, `sarvamai/gsm8k-indic`, `anirudhlakhotia/kannada-math-qa`, `sohamnilvaze/marathi_reasoning_benchmark`, `Piyushdash94/odia_reasoning_benchmark`, `ai4bharat/indic-{gsm8k,math-500,jee-bench,aime-2026,frontier-math,humaneval,mbpp}`, `CohereLabs/global-mgsm`, `juletxara/mgsm`.
  - `OdiaGenAI/hardcode_odia_qa_105` (names another assistant) and `OdiaGenAI/odia_domain_knowledge_503` (English text, `0/100` Odia).
- **Open TSAI rulings needed (`#1039` §8):**
  1. `ai4bharat/indic-align` `WikiHow` (`20,313`/lang): whether wikiHow DMCA takedown (28 Nov HellaSwag rule) excludes it.
  2. `ai4bharat/indic-align` `Indic_ShareLlama`, `Wiki_Conv`, `Wiki_Chat` (`360,860`/lang, Llama-2-70B-Chat / Mixtral-8x7B) and `Anudesh` (Llama-2-70B): re-evaluation under 28 Nov rule.
  3. `microsoft/Updesh_beta` (Qwen3-235B / Llama-3.1-405B): MS Research License forbids commercial use and redistribution.
  4. `OdiaGenAI/{Odia_Alpaca_instructions_52k,dolly-odia-15k,gpt-teacher-instruct-odia-18k,odia_context_qa_98k}` (translator/generator unstated) and `tripathysagar/odia-gsm8k` (`7,473` train, Cursor Composer 2.5-fast, SFT-only candidate; `test` is GSM8K benchmark).
  5. `axom-ai/axomai-assamese-sft-corpus` (proprietary commercial restriction), `QCRI/MultiNativQA` `assamese_in` (`1,131` train, CC-BY-NC-SA-4.0), and whether Assamese (`as`) is added to the 10-language scope.
  6. Indic SFT volume decision: human `aya_dataset` (`41,261`, `0` multi-turn, `0` Odia) + capped `aya_collection` (`8` subsets across `bn/ta/te` only) is below the `150k–300k` 15% Indic SFT share; TSAI decides whether to admit `indic-align` `OpenAssistant_T` + `Dolly_T` (`34,920` total) despite translationese and/or approved model-translated sets (`Indic-Rag-Suite`, translated Alpaca/GPTeacher, `l3cube-pune/indic-squad`).
- **Open Team 9 checks needed (`#1039` §8):**
  1. Confirm whether `snegha24/Tamil_tnpscExam` (516) and `roshansk23/Malayalam_KPSC_MCQ_Datasets` (371) match `CohereLabs/include-base-44` (`INCLUDE` benchmark).
  2. Confirm whether `sankhyahrick/AssameseQA`'s author-written half can be cleanly separated from its `IndicQA` benchmark half.
  3. Run Task 0 per-document language-ID purity check on accepted Indic sets once merged on `main`.
