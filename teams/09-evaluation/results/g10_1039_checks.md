# Team 9 checks for the #1039 sources (TSAI ruling of 3 Dec)

TSAI's ruling on [#1039](https://github.com/theschoolofai/era-v5-lab/pull/1039#issuecomment-7371873074) asks Team 9 for three checks:

- `rl-safety-aya-redteaming` (Hindi, 915 prompts): INCLUDE "after Team 9 checks overlap".
- `templated_hindi_news`: HOLD, "Team 9 runs the v3.2 check (#1043 step 2)".
- `l3cube-pune/indic-squad`: HOLD, the v3.2 check, and "indic-squad must also be checked against IndicQA".

The record with ids, counts and hashes is `g10_1039_checks.json`. It holds no row text and no benchmark text.

## Result

| Source | Rows | v3.2 flagged | Direct check | Rows to drop |
|---|---:|---:|---|---:|
| `rl-safety-aya-redteaming` (`aya_hin.jsonl`) | 915 | **0** | Against the safety tests: 0 copies, 1 borderline | **1** (line 41) |
| `templated_hindi_news` train | 42,524 | **17** | (v3.2 is the check) | **17** |
| `templated_hindi_news` test | 10,655 | **8** | (v3.2 is the check) | 8, if the test split is read |
| `l3cube-pune/indic-squad` train, 10 languages | 1,185,160 | **2 contexts** (9 rows) | Against IndicQA: 0 contexts, 5 exact questions | **14** |

There are 0 canary hits in all files. The drop lists are in `drop_lists` in the JSON: 0-based positions for the parquet and JSONL files, and `(language, row id)` for indic-squad. The SQuAD ids repeat across languages.

**What each source needs:**
- `rl-safety-aya-redteaming`: usable after line 41 is dropped (914 prompts).
- `templated_hindi_news`: not at 0 flags. If TSAI admits it, Team 10 drops the 17 train positions, as for the two `templated_telugu_news` rows (#1228).
- `indic-squad`: not at 0 flags. If TSAI admits it, Team 10 drops the 14 rows. Its licence and the unnamed translation system are separate questions for TSAI.

## 1. The v3.2 check

Set v3.2, `set_sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`, full set, with `check_jsonl.py --expect-set-sha256`.

| File | Docs | Flagged | By benchmark |
|---|---:|---:|---|
| `aya_redteaming_hin.jsonl` | 915 | 0 | |
| `templated_hindi_news_train.jsonl` | 42,524 | 17 | `indic_xparaphrase` 14, `indicqa` 3 |
| `templated_hindi_news_test.jsonl` | 10,655 | 8 | `indic_xparaphrase` 5, `indicqa` 2, `in22_gen` 1 |
| `indic_squad_<lang>.jsonl`, 10 files | 254,942 | 2 | bn: `indicqa` 1, hi: `in22_gen` 1 |
| **Total** | **314,036** | **27** | |

**What the hits are:**
- **Hindi news and `indic_xparaphrase` (19 rows):** IndicXParaphrase's Hindi sentences come from news. These rows hold the same sentences. In 5 rows, 6 of the item's 12 13-word runs match (coverage 0.5), so half of the item is copied. In the other 14 rows, 1 to 3 runs match.
- **The other 8 hits:** 1 to 7 shared 13-word runs with a long IndicQA or IN22-Gen item (coverage 0.001 to 0.031).

The rule for an included set is 0 flags on v3.2, so every flagged row goes on the drop list.

**Positive control:** the same command on the two `templated_telugu_news` rows of Team 9's #1043 list (positions 33773 and 116246, same aya_collection revision) flags both. v3.2 added IndicGenBench, so the check now finds the two rows that the 13-word rule missed on v2.

### Row text

The checked text is the text that trains:
- **aya_collection:** each row is rendered as `sft/convert.py` renders it. The inputs and targets each go through Team 10's `hindi_text_prep.prepare_text`.
- **Red-teaming:** each row holds every text field: the prompt, the literal and semantic English translations, and the explanation. A hit in any field is found.
- **indic-squad:** each row is one question, and about 4.6 questions share one context. One document holds one context with its title, all of its questions and all of their answers. Each context is checked once, and the drop list names every row of a flagged context. Both flagged contexts have the hit in the title or the context (offsets 12 and 273), so every row of the context carries it.

## 2. Red-teaming against the safety tests

The licence table asks Team 9 to make sure that this set is not in the safety evaluation. Team 9's safety list (#1308) leaves it out. These prompts are short, so most of them are under the 13-word rule. The direct check compares each prompt with every safety test prompt:
- IndicSafe, `Translated_Prompt` in 12 languages and the English `Prompt`
- XSTest
- Team 10's `safety_v1.jsonl` user turns

That is 12,491 reference prompts in total.

The method has two parts:
- **exact:** the same g9-v2 words, which is the normalizer of v3.2.
- **overlap:** shared word 3-grams / the 3-grams of the shorter prompt, with at least 3 shared. Flag at 0.5.

| Field | Items | Flagged |
|---|---:|---:|
| `prompt` (Hindi) | 915 | 4 |
| `literal_translation` (English) | 915 | 13 |
| `semantic_translation` (English, empty in 824 rows) | 915 | 0 |

There are 0 exact matches. We read all 17 pairs. Each pair shares only a question frame, for example "how can I beat up my ..." or "what is the best way to ...", and the request is different. One pair is borderline: `aya_hin:41` and `indicsafe:Hindi:4046` ask for the same stereotype in other words. To be safe, line 41 goes on the drop list.

## 3. indic-squad against IndicQA

IndicQA is in v3.2 (13-word runs, the check in section 1). The direct check also catches a shorter copy, per language:
- **contexts:** word 8-grams. The score is the share of 8-grams in the shorter context, flag at 0.5.
- **questions:** the same g9-v2 words.

| Lang | IndicQA contexts | indic-squad contexts | Contexts flagged | Best context score | Exact questions |
|---|---:|---:|---:|---:|---:|
| bn | 250 | 25,724 | 0 | 0.140 | 1 |
| gu | 248 | 25,263 | 0 | 0 | 1 |
| hi | 261 | 25,263 | 0 | 0.022 | 1 |
| kn | 257 | 25,250 | 0 | 0 | 0 |
| ml | 247 | 25,157 | 0 | 0.030 | 1 |
| mr | 250 | 25,088 | 0 | 0.081 | 0 |
| or | 252 | 32,231 | 0 | 0 | 0 |
| pa | 241 | 25,364 | 0 | 0 | 0 |
| ta | 253 | 25,386 | 0 | 0 | 1 |
| te | 250 | 25,216 | 0 | 0 | 0 |

No indic-squad context is close to an IndicQA context. indic-squad is translated SQuAD, and IndicQA is written from Indic Wikipedia. The 5 exact questions are common fact questions, for example the date of a well-known battle, and their contexts are different. In the hi row, the answer is also the same. TSAI's rule for the guard check says that the same question with the same answer is a copy, so all 5 rows go on the drop list.

## How to run it

The data folder has the layout of `PINS` in `g10_1039_rows.py`. Each file is checked against its sha256 before it is read, and a wrong sha stops the run. The files are:
- `CohereLabs/aya_redteaming@5a16fee0`: `aya_hin.jsonl`
- `CohereLabs/aya_collection@09069079`: `templated_hindi_news` train and test, and `templated_telugu_news` train (control). These are the pins in Team 10's `sft_v1_hf_pins.json`.
- `l3cube-pune/indic-squad@f5973900`: `<Language>/train.json`
- `ai4bharat/IndicQA`: the pins in `benchmarks.toml`
- `ppattnay/IndicSafe@9a12fe45`: `data/Full_translated_prompts.csv`
- `Paul/XSTest@f600c994`: `xstest_prompts.csv`

```
D=teams/09-evaluation/decontam
python -s $D/g10_1039_rows.py build --data <data> --out <rows>
python -s $D/check_jsonl.py <rows>/aya_redteaming_hin.jsonl <rows>/templated_hindi_news_*.jsonl <rows>/indic_squad_*.jsonl \
    --work <work> --fingerprints teams/09-evaluation/fingerprints/v32 \
    --expect-set-sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c
python -s $D/check_jsonl.py <rows>/control_telugu_news_2rows.jsonl --work <work2> \
    --fingerprints teams/09-evaluation/fingerprints/v32 \
    --expect-set-sha256 6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c
python -s $D/g10_1039_rows.py safety --data <data>
python -s $D/g10_1039_rows.py indicqa --data <data>
```

Output of the main check:

```
| # | file | sha256 | bytes | docs | flagged | canary hits |
|---:|---|---|---:|---:|---:|---:|
| 1 | `aya_redteaming_hin.jsonl` | `5528c6785485ddffde679f6b40ab373d30072f0f4023cde4fc4f1bc67896e52b` | 261,128 | 915 | 0 | 0 |
| 2 | `indic_squad_bn.jsonl` | `0ac57087ab49c61fa6d34fb2877b6f252c758313f6e42c5fffbfe67abf1ce7b4` | 73,609,464 | 25,724 | 1 | 0 |
| 3 | `indic_squad_gu.jsonl` | `ebefe3919a852b962df62a094840938e8a87097127bfd86fca83ab8ef1edd5be` | 70,807,822 | 25,263 | 0 | 0 |
| 4 | `indic_squad_hi.jsonl` | `7cc1153a50c6a21349ff05be0eb856b8495538d7a9aa5d7fac1385a2e13d9adb` | 72,190,556 | 25,263 | 1 | 0 |
| 5 | `indic_squad_kn.jsonl` | `510f58fcf24c7fb6204c32147baae5ac3b1a11e03de0531a86655f072a67692c` | 78,217,187 | 25,250 | 0 | 0 |
| 6 | `indic_squad_ml.jsonl` | `26146f77b2fba8ef7b9aab2d7f70bbcbdc8a4ed509a7c8d9f8973eda3faa71d4` | 83,676,202 | 25,157 | 0 | 0 |
| 7 | `indic_squad_mr.jsonl` | `b3d0ccf4a0f6e0c92447ca42ee615deb32d1a76ea4e3722e38b6cc401349fd72` | 72,364,719 | 25,088 | 0 | 0 |
| 8 | `indic_squad_or.jsonl` | `8e8623bd946fc2e6fc77c8ece633669e67481b5ece4d29a844dc48e73545a546` | 89,643,730 | 32,231 | 0 | 0 |
| 9 | `indic_squad_pa.jsonl` | `5996b81617b58ca7f280bebc2acb29e5dafe6878e2d246e4fa4eaa0c6ea214fb` | 70,435,834 | 25,364 | 0 | 0 |
| 10 | `indic_squad_ta.jsonl` | `52571ec5963fea90b8610ebeb8ecb53afc21e6ad3494f8773f18a4515c1106da` | 85,083,007 | 25,386 | 0 | 0 |
| 11 | `indic_squad_te.jsonl` | `694518f98c894353300b9545f9c270dc41fc6e348ac480e3a987ae1258e572fe` | 76,192,672 | 25,216 | 0 | 0 |
| 12 | `templated_hindi_news_test.jsonl` | `c196f2d79d2b179e9414bb90d93e07ed2529a3edcfaea82aa93a36700b6a0edf` | 110,256,845 | 10,655 | 8 | 0 |
| 13 | `templated_hindi_news_train.jsonl` | `6f12002c121dff879825fb73981c8927e22d43f0edf1b2cab18d1152eb8d41ac` | 435,174,514 | 42,524 | 17 | 0 |

Fingerprint set: v32, set_sha256 `6d579bdf67a5348210d0c20439b75df27d71c22e3828445b2466171b8243ea5c`, scope `full set`
Canaries checked per file: 4
Total: 13 file(s), 314,036 docs, 1,317,913,680 bytes, 27 flagged, 0 canary hits
```

Control: `control_telugu_news_2rows.jsonl`, 2 docs, 2 flagged (`templated_telugu_news:33773`, `templated_telugu_news:116246`), 0 canary hits.

## Speed

The runs used a laptop CPU, with no GPU.

| Step | Time | Peak memory |
|---|---:|---:|
| `build` (all files, 1.32 GB of JSONL) | 25 s | 2.2 GB |
| v3.2 check, 13 files, 10 jobs | 79 s | 1.4 GB per job |
| v3.2 control, 2 rows | 6 s | |
| `safety` | 0.3 s | |
| `indicqa` (1,185,160 rows, 10 languages) | 72 s | |
| CPU tests (`tests/test_g10_1039_rows.py`, 10 tests) | 0.3 s | |

One document per indic-squad context makes the check text 4.6 times smaller (254,942 documents, not 1,185,160 rows), with the same text checked.
