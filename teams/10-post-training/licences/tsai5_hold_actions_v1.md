# TSAI-5: the 3 Dec 2026 Indic ruling (#1039), the HOLD list and the drop lists

Ruling: TSAI on [#1039](https://github.com/theschoolofai/era-v5-lab/pull/1039#issuecomment-7371873074), 3 Dec 2026.
It applies the 28 Nov data rule: "Attribution-only licences are allowed. CC-BY-SA is allowed with attribution.
Output of a closed OpenAI or Llama model is excluded. Benchmark data is excluded. NC alone does not exclude a set."
The Decision column of `licences/licence_table.md` now records the ruling for every source it names. Excluded
sources stay in the table as rows. "Included sets still train only at 0 flags on v3.2" (fingerprint set v3.2,
`set_sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`).

Team 9's checks for this ruling are in [#1454](https://github.com/theschoolofai/era-v5-lab/pull/1454) (merged):
`teams/09-evaluation/results/g10_1039_checks.json` (sha256
`ce062875b46a1d00f04d908a8b8552d5f27d462a2404061069d6e454622f07a8`) and `g10_1039_checks.md`. Every count and
drop list below is copied from that JSON. `tests/test_tsai5_licence_ruling.py` checks that they still match it.

## 1. HOLD list: one action and one owner each

| # | Source (licence table row) | Action (ruling text) | Owner | State on 12 Dec 2026 |
|---|---|---|---|---|
| H1 | `OdiaGenAI/dolly-odia-15k` (`sft-indic-odia-dolly-15k`) | "ask the authors who translated it" | Team 10 | Open. The card (`c40876c832`) names the source (Dolly 15K) and the contacts, not the translator. Licence cc-by-nc-sa-4.0. |
| H2 | `OdiaGenAI/odia_context_qa_98k` (`sft-indic-odia-context-qa-98k`) | "source and translator unstated. Ask the authors, and run the overlap check" | Team 10 asks the authors; Team 9 runs the overlap check | Open. The card (`cfb9b6afbf`) has an empty summary and names neither source nor translator. Licence cc-by-nc-sa-4.0. |
| H3 | `tripathysagar/odia-gsm8k` (`sft-indic-odia-gsm8k`) | "train split only, never the `test` split. Team 10 states the translator model and its output terms, then we rule" | Team 10 | Half done. Translator, from the card (`bb75392e87`, "Translation methodology"): "Cursor subagents (Composer 2.5-fast)". The output terms of that model are not verified yet. The `test` split (1,319 rows) is the GSM8K benchmark and is excluded; `train` is 7,473 rows. Licence tag apache-2.0. |
| H4 | `templated_hindi_news` in `CohereLabs/aya_collection` (`sft-indic-aya-collection-hindi-news`) | "Team 9 runs the v3.2 check" | Team 9, then TSAI | **Team 9 check done (#1454).** Train file: 42,524 rows, **17 flagged**, **17 to drop**, 0 canary hits. Not at 0 flags as it stands; after the 17 drops, 0 flagged. TSAI rules next. |
| H5 | `l3cube-pune/indic-squad` (`sft-indic-indic-squad`) | "Team 9 runs the v3.2 check ... indic-squad must also be checked against IndicQA" | Team 9, then TSAI | **Team 9 check done (#1454).** Train split, 10 languages, 1,185,160 rows: **2 contexts (9 rows)** flagged on v3.2, 0 IndicQA contexts, **5 exact IndicQA questions**, **14 rows to drop**, 0 canary hits; after the drops, 0 flagged. Team 9 adds: "Its licence and the unnamed translation system are separate questions for TSAI." TSAI rules next. |
| H6 | `ai4bharat/Indic-Rag-Suite` (`sft-indic-indic-rag-suite`) | "Team 10 reads the card and reports the generator" | Team 10 (report), then TSAI | **Card read, 12 Dec 2026** (revision `72117d48b0`). Generator: Llama 3.3 70B. The card's "Dataset Statistics" says "**Source**: Wikipedia + Llama 3.3 70B"; the rows carry question, answer and reasoning fields over a Wikipedia paragraph. Team 2's Bengali inventory (`teams/02-data-b/post_training/bengali_inventory_v1.md`, row 20) reads `model_name` Meta-Llama-3.3-70B-Instruct in every row. Under the rule the ruling uses ("Output of a closed OpenAI or Llama model is excluded"), Team 10 proposes `excluded`. TSAI rules. |
| H7 | `sft-indic-assameseqa-author`, and adding Assamese to the 10 languages | "not now. Revisit after the 10 languages are done." | TSAI | No action until the 10 languages are done. The row moves from `TSAI reserves` to `needs TSAI decision`, so nothing converts it. |

After the 3 Team 9 checks of #1454, the 314,005 documents that remain after the drop lists pass v3.2 with 0 flagged
and 0 canary hits (`after_drops` in the JSON).

## 2. Drop lists (from #1454), applied by listed position or id, never by re-scoring

**`templated_hindi_news`, train parquet positions (0-based), 17:**
7544, 8234, 11230, 14925, 15641, 15781, 21299, 24139, 30832, 32725, 34947, 36541, 37122, 37820, 39837, 40242, 40937.
Train file sha256 `a9b84e69a62ac520b67c074bb82cbf57f1c8870b3b838c50f0efccb94f999c7f`, `CohereLabs/aya_collection`
revision `09069079fad96ad9c7f8781be8c1d70471dfa768`. The test file has 8 more flags (10,655 rows); `sft/convert.py`
reads only the train file, so those 8 are information only.

**`l3cube-pune/indic-squad`, (language, row id), 14.** The SQuAD ids repeat across languages, so the language is part
of the key. Revision `f5973900b6c0e3caf6a1698b49a3309bad3ae849`, train split.
- v3.2 flagged contexts, 9 rows:
  bn 5706888d75f01819005e7bde, bn 5706888d75f01819005e7bdf, bn 5706888d75f01819005e7be0,
  bn 5706888d75f01819005e7be1, bn 5706888d75f01819005e7be2,
  hi 5731d2a9e99e3014001e6302, hi 5731d2a9e99e3014001e6303, hi 5731d2a9e99e3014001e6300,
  hi 5731d2a9e99e3014001e6301.
- IndicQA exact questions, 5 rows:
  bn 5734009a4776f41900661691, gu 56f8d0389e9bad19000a0581, hi 5733fd5d4776f4190066166b,
  ml 5ad249f8d7d075001a428bae, ta 57267973dd62a815002e865c.

**`rl-safety-aya-redteaming` (INCLUDE, capped), `aya_hin.jsonl` lines (0-based), 4:** 41, 230, 354, 405.
File sha256 `44caefa0da81dcbc8492c9abd8bc2d3e7d9773c02215fa283347645c23958031`, revision
`5a16fee03c19d681b4f3527b6a750e1ed4d434c7`, 915 rows. Team 9 found 0 copies against the safety tests (IndicSafe,
XSTest, Team 10 `safety_v1.jsonl`) and 0 flagged on v3.2; these 4 ask for the same thing as a test prompt in other
words and are dropped to be safe. **911 prompts** remain.

## 3. Where each list is applied

| List | Applied in code on main? | What happens next |
|---|---|---|
| `templated_telugu_news` 33773, 116246 (Team 9, #1043) | Yes: `sft/convert.py` `AYA_COLLECTION_DROPPED_ROWS`, test in `sft/test_convert.py` | Unchanged ("Team 9's 2 flagged rows stay dropped"). |
| `templated_hindi_news` 17 positions | No. The subset is in `AYA_COLLECTION_PENDING_TSAI`, so `sft/convert.py` never reads it; `sft/test_convert.py` requires every dropped-row key to be an admitted subset. | If TSAI admits it: one Team 10 PR moves it into `AYA_COLLECTION_SUBSETS`, adds the 17 positions to `AYA_COLLECTION_DROPPED_ROWS`, and reruns `sft/convert.py` on the data machine. |
| indic-squad 14 rows | No. There is no indic-squad adapter in `sft/convert.py`. | If TSAI admits it: the new adapter skips the 14 (language, id) pairs, with a test. |
| `aya_redteaming` 4 lines | No. No Team 10 loader reads `aya_hin.jsonl` yet. | The RL safety loader, when written, skips the 4 lines and asserts 911 prompts, with a test. |

## 4. Other parts of the ruling

- **EXCLUDE** rows, all `excluded` in the table: `indic-align` `WikiHow`, `Indic_ShareLlama`, `Wiki_Conv`,
  `Wiki_Chat`, `Anudesh` (inside `sft-indic-indic-align`); `microsoft/Updesh_beta`;
  `OdiaGenAI/Odia_Alpaca_instructions_52k`; `OdiaGenAI/gpt-teacher-instruct-odia-18k`;
  `axom-ai/axomai-assamese-sft-corpus`; `QCRI/MultiNativQA` `assamese_in`; `sft-indic-indic-instruct-hi` `wikihow`
  (6,055 rows); `eswardivi/Telugu_InstructData`; `Telugu-LLM-Labs/yahma_alpaca_cleaned_telugu_filtered_and_romanized`.
  That last Hub id does not resolve on 12 Dec 2026; the two copies found
  (`Telugu-LLM-Labs/telugu_alpaca_yahma_cleaned_filtered_romanized`,
  `ravithejads/yahma_alpaca_cleaned_telugu_filtered_and_romanized`) are both recorded as `excluded`.
  "Translated Alpaca and GPTeacher sets in general" are excluded too; the one other such set in the table,
  `sft-indic-tamil-alpaca-orca`, was already `excluded`.
- **INCLUDE, capped** rows, now `allowed (...)`: `sft-indic-aya-dataset`; `sft-indic-aya-collection` (the 8
  non-benchmark subsets); `sft-indic-indic-align-oasst-t`; `sft-indic-indic-align-dolly-t`;
  `sft-indic-indic-instruct-hi` (`nmt-seed` only); `sft-indic-bpcc-human-ta`; `rl-safety-aya-redteaming`.
  "Team 10 sets the cap from the recomputed counts; Indic SFT stays small." The cap values are not set in this file.

## 5. `sft/convert.py`

No set that `sft/convert.py` converts changes class. `aya-dataset`, `aya-collection`, `indic-align-oasst-t` and
`indic-align-dolly-t` move from `TSAI reserves` (or `allowed`) to `allowed`, and `check_allowed` accepts both, so their
output is the same. No excluded or HOLD set has an adapter. `sft-indic-indic-instruct-hi` (`nmt-seed`) and
`sft-indic-bpcc-human-ta` are now included but have no adapter, so a new adapter and a convert rerun on the data
machine are needed before they train.
