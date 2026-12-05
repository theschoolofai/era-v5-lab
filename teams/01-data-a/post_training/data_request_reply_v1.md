# Team 1 (Data A) reply to Team 10's data request (#882), v1

Team 10's request: `teams/10-post-training/docs/data_request_teams1_2_v1.md` on `saitej123:g10-week5-post-training`
(#882, 72128349). This file answers the Team 1 rows that Sourav took in G1 on 28 Nov: the RL math pool (request §3,
row 2) and the code, tool-calling, math / general and long-context SFT rows (§2, rows 1, 3, 5, 6), plus F2 per file
(§1). The agentic row (§2, row 2) is noted where the numbers touch it; the RL code pool (§3, row 1) has its row in §0
and its notes in [§8](#8-the-rl-code-pool-request-3-row-1). Indic rows are Team 2's.

Status words, as Team 10 asked: **available** (the data exists at a pinned revision, with its licence and generator
recorded and an F2 rate measured; only the RL math pool is built so far, with its pack_table row; SFT pack_table rows
come when Team 10 picks the subsets), **partial** (usable in part, or a step or a decision is needed first), **not
available**. Every number below comes from a command in
[§7](#7-how-to-reproduce); anything not run is marked "not run".

Two rules, as TSAI answered them in G1 on 28 Nov (08:02 UTC), after Aneesha asked:
- **Licence.** One rule for all data, post-training too: NC, ND and unstated licences are allowed; keep the licence and
  its source on every row, and for post-training data also the generator model and that model's licence terms.
  Every source below has them (recorded per source, not as columns in the data). (Team 10's generator rule, which keeps out text written by closed or Llama models, is a
  separate rule and is applied as their licence table applies it.)
- **Normalisation.** NFC only, never NFKC; ZWJ and ZWNJ are never removed. The RL math pool is built that way.

## 0. Summary

**Delivery boundaries (v1).**
- **RL math:** 108,638 rows are built, of which **40,801** have an exact-number answer that Team 10's verifier can
  score today; the 67,837 symbolic rows need further verifier work before RL can use them. The pool is checked
  against fingerprints v2 (the pinned F2 set, 20 benchmarks) and also against v3 (#909, 35 benchmarks), whose hits
  are left out. Rechecked with v3 as merged (`b9419514`, set `db85c9a0…`) on 1 Dec, as Team 9 asked: same results
  ([§1.2](#12-math-gsm8k-and-omni-math-check-on-kaggle)).
- **SFT:** the figures are availability estimates from 500-row samples per source (plus the full oasst2 profile in
  [§3.1](#31-oasst2-conversation-level-profile)); staging, the SFT pack_table rows and their acceptance checks come
  after Team 10 freezes its subsets and weights (Team 10: by Mon 30 Nov).
- **RL code:** Team 10's own pool, **partial**: at least 301 tasks below the 3,500 minimum ([§8](#8-the-rl-code-pool-request-3-row-1)).
- **Provenance owners:** `rl-math-omr-aops-v1` is built by Team 1 (Data A) for Team 10; Team 1 owns its provenance
  (this file, `build_rl_math_pool.py`, `pack_table_post_training_v1.json` and the files in `evidence/`), Team 10 its use
  in RL. The RL code pool (`deepmind/code_contests`, #564) is Team 10's own, with its provenance there. KE2's held-out
  code and text (R3 and R2, from the sample-v0 packs; PRs #961 and #972) are a separate Team 1 delivery for Team 4,
  with their own provenance in `teams/01-data-a/ke2/`; they are not post-training data.

| Request row | Status | What Team 1 can hand over | Rows | p1536 tokens | Licence | Generator | F2 |
|---|---|---|---:|---:|---|---|---|
| RL math (§3 row 2) | **available** (needs its row in Team 10's licence table) | `rl-math-omr-aops-v1`, built from `nvidia/Nemotron-RL-math-OpenMathReasoning` @219bf017 | 108,638 (40,801 with an exact-number answer) | 6,967,669 (prompts) | CC BY 4.0 | none for the problem text (AoPS forum posts); problems refined and answers extracted with Qwen2.5-32B-Instruct (Apache-2.0) | 0 flagged, 0 canary (v2 full set); 0 with v3 after its 608 hits are left out |
| RL math, more | partial | `nvidia/Nemotron-RL-math-stack_overflow` @81ee8592: 110,976 exact-number rows after the same checks | 436,307 | 39,644,606 (q + a, before filters) | CC BY-SA 4.0 | not named on the card ("similar to" OpenMathReasoning's method) | 606 flagged before filtering |
| RL math, more | partial | `open-r1/OpenR1-Math-220k` default @e4e141ec, the human-curated sources only (`cn_contest`, `inequalities`, `number_theory`, `olympiads_ref`), not MCQ: 4,809 exact-number rows | 93,733 | 9,320,319 (q + a, before filters) | Apache-2.0 | problems: NuminaMath-1.5 (the card names LLM parsing for `olympiads` and translation by an unnamed model); answers from the source | 316 flagged before filtering |
| RL math, others checked | not available | see [§2](#2-other-rl-math-candidates-checked) | | | | | |
| RL code (§3 row 1) | **partial**: below Team 10's 3,500 minimum ([§8](#8-the-rl-code-pool-request-3-row-1)) | nothing new yet; Team 10's own pool from `#564`: `deepmind/code_contests` @802411c3, non-Codeforces, `rl-code-v1-train.pool.jsonl` (sha256 `cd1aa76e…`) | 3,251 train (aizu 1,753, hackerearth 896, codechef 413, atcoder 189) / 255 held-out; 3,199 after the free-reward exclusion (66 ids) | not measured (the pool files are in TSAI storage) | CC BY 4.0 (Hub tag); allowed by TSAI 6 Nov, train split only | none (human problems and solutions; extra tests made by programmatic mutation of inputs, no LLM) | Team 9 tools `b470b4c0`, fingerprints v2 `2826a3b8…`: 1,369 of 5,092 code_contests rows flagged and removed before the pool; 0 canary |
| SFT code (§2 row 1) | **available**; OpenCodeReasoning-2 partial until its question text is rebuilt (Team 10's #565 recipe) | OpenCodeReasoning-2 (allowed), Nemotron-SFT-OpenCode-v1, OpenCodeInstruct, codeforces-cots, commitpackft | 2,572,641 + 383,000 + 5,000,000 + 40,665 + ≈158,024 | ≈27.5B after F2 (est.; OCR-2 without its questions) | cc-by-4.0 / mit | open models only (table in [§3](#3-sft-rows)) | sample F2: 0% to 47% (codeforces-cots) |
| SFT agentic (§2 row 2) | **available** | SWE-Zero, Nemotron-Cascade-SFT-SWE, Nemotron-Terminal-Corpus, SWE-rebench-openhands | 318,115 + 162,262 + 366,154 + 67,074 | ≈16.5B after F2 (est.) | cc-by-4.0 | Qwen3-Coder-480B, DeepSeek-R1-0528, DeepSeek-V3.2 | sample F2: 0.4% to 20% (SWE-bench Live) |
| SFT tool calling (§2 row 3) | **available** | Nemotron-Agentic-v1 `tool_calling`, Nemotron-SFT-Agentic-v2 `tool_calling`; xlam-60k: allowed by TSAI on 29 Nov and in Team 10's required v1 list, profiled in full ([§3.2](#32-xlam-function-calling-60k-full-profile)): its 182 F2 hits (164 BFCL v3) match Team 10's own decontamination report, which already removes them; v3 (#909) adds 2 | 316,094 + 707,052 + 60,000 (xlam) | ≈5.4B after F2 (est.) + 22.4M (xlam, before dropping) | cc-by-4.0 (+ apache-2.0, mit) | Qwen3 family, gpt-oss-120b, DeepSeek-V3.2, GLM-4.6; xlam: mixed generators, Mixtral-8x22B-Instruct (Apache-2.0) and DeepSeek-V2-Chat (DeepSeek Model License), no per-row column | sample F2: 0.4% to 1.0%; xlam (all): 182 of 60,000 (184 with v3) |
| SFT math / general (§2 row 5) | **available** | OpenThoughts3 (needs a subset: 17.5B tokens), Nemotron-Science-v1, dolly-15k, Nemotron-SFT-Math-v4 problems ([§1.3](#13-overlap-with-the-sft-math-candidates)); oasst2 profiled in full ([§3.1](#31-oasst2-conversation-level-profile)) | 1,200,000 + 226,334 + 15,011 + 545,431 + 13,159 (oasst2 train conversations) | ≈18.4B after F2 (est., without SFT-Math-v4) + 5.4M (oasst2) | apache-2.0 / cc-by-4.0 / cc-by-sa-3.0 | QwQ-32B, gpt-oss-120b, none (dolly; oasst2, checked per turn) | sample F2: 0% to 1.6%; oasst2 (all): 8 of 13,851 conversations (11 with v3) |
| SFT long context (§2 row 6) | **available** | rows of 8k to 32k p1536 tokens in the sources above | ≥50,000 asked; OpenThoughts3 ≈1.14M, OpenCodeReasoning-2 ≈1.02M, OpenCode ≈349k, Terminal ≈304k, SWE-Zero ≈225k (after F2, est.) | | | | see [§4](#4-long-context-8k-to-32k-tokens) |

## 1. RL math pool v1: `rl-math-omr-aops-v1`

**Source.** `nvidia/Nemotron-RL-math-OpenMathReasoning`, file `train.jsonl` at revision
`219bf0170cd87cd5db2bbf33715ce9ea43a2c59c` (sha256 `cdcf89ed…1823`, 112,867 lines). Card: "mathematical problems and
solutions sourced from the AoPS forums … Only problems for which an answer was extracted are included"; licence CC BY
4.0, "ready for commercial use". The parent dataset (`nvidia/OpenMathReasoning`, card and arXiv 2504.16891 §2.1) uses
Qwen2.5-32B-Instruct "for all processing steps unless specified otherwise" (problem extraction, classification, answer
extraction); no closed or Llama model is named for problem or answer preparation. The paper's decontamination is
LLM-based and does not name the benchmarks, so we check it ourselves below. The repository's other file,
`validation.jsonl`, is 30 AIME 2024 problems; the builder never reads it.

**Not in Team 10's licence table yet.** The table has the parent `nvidia/OpenMathReasoning` (`TSAI reserves`), not this
RL release. It needs its own licence row before staging.

**Build steps and counts** (`build_rl_math_pool.py`, `summary.json`):

| Step | Rows dropped | Rows left |
|---|---:|---:|
| read | | 112,867 |
| clean (NFC; strip U+200B / U+FEFF / ghost markers; ZWJ/ZWNJ kept): 0 rows changed | 0 | 112,867 |
| exact duplicate (question lowercased, spaces collapsed) | 38 | 112,829 |
| F2, G9 fingerprints v2 full set (`2826a3b8…`), on question + answer | 733 | 112,096 |
| MATH (train, test), MATH-500, GSM8K (train, test), Omni-MATH: equal or one shared 13-word run (Kaggle, [§1.2](#12-math-gsm8k-and-omni-math-check-on-kaggle)) | 860 | 111,236 |
| v3 check ([§1.2](#12-math-gsm8k-and-omni-math-check-on-kaggle)): Team 9's fingerprint set v3 (#909) flags MATH test (584) and MMLU-Pro test (24) | 608 | 110,628 |
| answer guessable (one letter A-E, yes/no, true/false) | 315 | 110,313 |
| answer longer than the verifier's `MAX_ANSWER_CHARS` (200) | 1,675 | **108,638** |

Of the 108,638: **40,801** answers are read as exact numbers by Team 10's `rl/math/math_verifier.py`
(`parse_number`, unchanged, so the current verifier can score them today) and **67,837** are symbolic (a root, an
expression, an interval), which the verifier would only string-match. Team 10's target is 10,000 to 40,000 prompts, so
the number-answer rows alone cover it; the symbolic rows need a symbolic checker first (not built here).

- Prompt tokens (frozen p1536, `add_special_tokens=False`): 6,967,669 in all; question median 57, p95 128.
- Output: `rl_math_pool_v1.parquet` sha256 `43a7fc0e304ca105ef9486ea8f3ab36a4d349063244a1778de3c7d6464481c88`, and
  beside it the audit projection `rl_math_pool_v1_text.parquet` (`doc_id`, `text` = question + "\n\n" + answer, the
  text F2 checks; sha256 `53bc84016b7ac83efd95a75abcf3f7c620606e944c29d9ba4963ba38597d8da5`). Two runs on the same input
  gave byte-identical files (both parquets, `summary.json`, `pack_table_row.json`).
- **Required inputs.** The builder stops unless the drop list is the committed `rl_math_pool_v1_drop_list.json`
  (its default; sha256 `6162be20…`), the v3 drop list is the committed `rl_math_pool_v1_v3_drop_list.json` (sha256
  `d164efa2…`, made with v3 before its merge, `3f14c40a…`; the merged set gives the same 608 doc_ids, §1.2) and the
  fingerprint set is the agreed v2 full set (`2826a3b8…`); tests check
  each refusal.
- **Formal F2 on the built file**, on the audit projection: `decontam_check.py` full set, 0 of 108,638 flagged;
  `canary_scan.py`, 0 hits. The count-only evidence, tied to the parquet's sha256, with the exact commands and the
  tools' sha256: [`evidence/rl_math_pool_v1_f2_evidence.json`](evidence/rl_math_pool_v1_f2_evidence.json)
  (`tools/f2_evidence.py`; it exits 0 when F2 flagged 0 and the canary scan found 0 hits, 1 with the report still
  written when either found any, and 2 with nothing written when it could not finish: a tool failed, a check did not
  hold, or an input was missing).
- **pack_table row**: [`pack_table_post_training_v1.json`](pack_table_post_training_v1.json).
- The parquet is not in the repo (data files stay out); the command in [§7](#7-how-to-reproduce) rebuilds it and the
  sha256 checks it.

### 1.1 F2 before filtering (what the checks removed)

`decontam_check.py --max-items 100000` on the whole source (question + answer): 734 of 112,867 flagged (0.65%), 733 of
them unique questions. Nearly all are one shared run, not copies: 708 share less than 10% of the item's runs and 26
share 10% to 50%; none shares more.

| Benchmark | Docs | Distinct items |
|---|---:|---:|
| AIME 2025 | 477 | 13 |
| AIME 2024 | 457 | 11 |
| HLE | 61 | 30 |
| LiveCodeBench | 39 | 32 |
| Codeforces | 33 | 6 |
| MMLU | 12 | 11 |
| G5 held-out v1 | 2 | 1 |

(A doc can hit more than one benchmark.) The AIME hits come from 24 items, so they are probably AIME's stock wording
shared by many AoPS problems; under the formal rule (one shared run) they are removed anyway.

### 1.2 MATH, GSM8K and Omni-MATH check on Kaggle

Fingerprints v2 has no MATH, MATH-500 or Omni-MATH, and TSAI's 21 Nov ruling keeps benchmark data out of training
("MATH is benchmark data … benchmark data never trains the model, reserved or not"). So
[`kaggle_math_overlap.py`](kaggle_math_overlap.py) ran on Kaggle (CPU only, eval firewall: benchmark text never came to
the dev machine) with Team 10's `math500_guard.py` method: exact match of the normalised question, or any shared
13-word run. Benchmarks: `EleutherAI/hendrycks_math` @21a56338 (Team 10's pin; 7,500 train, 5,000 test),
`HuggingFaceH4/MATH-500` @6e4ed1a2, `openai/gsm8k` @740312ad (7,473 train, 1,319 test), `KbsdJames/Omni-MATH` @40ba231d
(4,428). Output: counts and doc_ids only ([`rl_math_pool_v1_drop_list.json`](rl_math_pool_v1_drop_list.json)).

**v3 check.** Team 9's fingerprint set v3 (#909; first run in review at `c2b8e4e7`, set `3f14c40a…`, 32 benchmarks,
12 of them not in v2) fingerprints MATH test with its solutions, and MMLU-Pro. On the pool built without this check
(`56394b30…`, 109,246 rows, built by the builder before this check, at `ba707256`) it flags 608 rows: 584 MATH test and
24 MMLU-Pro test; about half (326) share only one or two runs, and in most of them (at least 574) the runs lie in the
question text. The Kaggle check above compared questions with MATH problems only, as whitespace-split 13-word runs;
v3 also fingerprints MATH's solutions, splits words at punctuation, symbols and LaTeX, and covers MMLU-Pro, so it
sees runs the Kaggle check could not.
Their doc_ids are [`rl_math_pool_v1_v3_drop_list.json`](rl_math_pool_v1_v3_drop_list.json) (sha256 `d164efa2…`,
`tools/v3_check.py`, which runs #909's own `decontam_check.py` with the v3 set, unchanged), and the builder leaves
them out. On the rebuilt pool v3 flags 0 ([`evidence/rl_math_pool_v1_v3_check.json`](evidence/rl_math_pool_v1_v3_check.json)).
F2's pin stays v2 (`spec_v1/f2_rule.py`).

**Recheck with v3 as merged** (Team 9 asked for it on #909, 29 Nov, before Team 10 trains). #909 merged on 1 Dec at
`b9419514`, with set `db85c9a0…` and 35 benchmarks: it added INCLUDE, IndicSentiment and IndicXParaphrase, and the
other 32 sets and `decontam_check.py` (`fd5b31e4…`) are byte-identical to `c2b8e4e7`. `tools/v3_check.py` now pins
`db85c9a0…`. Each input was rebuilt and is byte-identical to the one first checked (sha256 in each evidence file), and
each result is the same, flagged doc_ids and item ids included; only the commit and set_sha256 differ:
- the pool built without the v3 drop list (`bf562d28…`, by the builder at `ba707256`): the same 608 doc_ids
  ([`evidence/rl_math_pool_v1_v3_drop_list_recheck.json`](evidence/rl_math_pool_v1_v3_drop_list_recheck.json)), so
  the committed drop list (made with `3f14c40a…`) and the builder's pin on it stay as they are;
- the built pool: 0 ([`evidence/rl_math_pool_v1_v3_check.json`](evidence/rl_math_pool_v1_v3_check.json));
- oasst2: 11 ([§3.1](#31-oasst2-conversation-level-profile)); xlam: 184 ([§3.2](#32-xlam-function-calling-60k-full-profile),
  the full xLAM audit of #1068).

The three sets the merge added flag nothing in any of them. Inputs, results and commands:
[`v3_recheck/summary.md`](v3_recheck/summary.md).

Rows flagged (exact / shared run / either), per candidate:

| Candidate | Rows | MATH train | MATH test | MATH-500 | GSM8K train | GSM8K test | Omni-MATH | Any |
|---|---:|---|---|---|---|---|---|---:|
| Nemotron-RL-math-OpenMathReasoning | 112,867 | 100 / 743 / 744 | 8 / 98 / 100 | 0 / 6 / 6 | 0 | 0 | 15 / 268 / 269 | 1,072 |
| Nemotron-RL-math-stack_overflow | 436,307 | 29 / 289 / 292 | 0 / 136 / 136 | 0 / 8 / 8 | 0 / 1 / 1 | 0 | 0 / 15 / 15 | 398 |
| Nemotron-RL-Math-v2 | 7,732 | 0 / 8 / 8 | 0 | 0 | 0 | 0 | 0 / 20 / 20 | 28 |
| DeepMath-103K | 103,022 | **5,529** / 5,162 / 5,859 | **2,909** / 2,947 / 3,307 | 0 / 63 / 63 | 0 | 0 | 0 / 34 / 34 | 8,529 |
| OpenR1-Math-220k (default) | 93,733 | 177 / 957 / 962 | 3 / 96 / 99 | 0 / 11 / 11 | 0 / 2 / 2 | 0 | 2 / 300 / 302 | 1,344 |
| Nemotron-SFT-Math-v4 (problems) | 545,431 | 78 / 489 / 489 | 0 / 122 / 122 | 0 / 10 / 10 | 0 | 0 | 20 / 227 / 227 | 768 |

GSM8K shows almost nothing in any candidate. MATH appears in all of them, as expected for AoPS-derived sets (AoPS
hosts the same contest problems).

### 1.3 Overlap with the SFT math candidates

Exact (normalised) question matches between the built pool and the SFT math sets Team 10 lists: 8,504 of the 108,638
rows (1,877 of the 40,801 number-answer rows) are also problems in `nvidia/Nemotron-SFT-Math-v4`; 126 in OpenR1-Math,
27 in DeepMath (a question matches when it is the same after lowercasing, collapsing runs of whitespace and trimming
the ends). If Team 10 runs SFT on Nemotron-SFT-Math-v4, it may want to drop those 8,504 from RL (RL on problems
seen in SFT teaches less). The 8,504 doc_ids are in
[`rl_math_pool_v1_sft_math_v4_overlap.json`](rl_math_pool_v1_sft_math_v4_overlap.json) (sha256
`2ae9b359c1622deb8ea2de6a97a9a6a7515c94e658aef27be39d6e7336df14bd`), with the
pool's sha256 and both sources' revisions (Nemotron-RL-math-OpenMathReasoning @219bf017, Nemotron-SFT-Math-v4
@84d42ad0, its 12 train files; `tools/sft_overlap_ids.py`). This is a lower bound (exact text only).

## 2. Other RL math candidates checked

| Candidate (revision) | Status | Why |
|---|---|---|
| `nvidia/Nemotron-RL-math-stack_overflow` @81ee8592 | partial | 436,307 rows, 110,976 exact-number answers after duplicates, F2 and the Kaggle check. CC BY-SA 4.0 (share-alike). The card does not name the model that extracted the problems and answers. Not in Team 10's table. |
| `open-r1/OpenR1-Math-220k` default @e4e141ec | partial | 93,733 rows from NuminaMath-1.5 problems. Its card says `cn_contest`, `inequalities` and `number_theory` are "manually curated … provided by our data partners" and `olympiads_ref` was parsed by hand; those give 4,809 exact-number rows (not MCQ). The `olympiads` part (68,089 rows) was parsed "using generic regular expressions and LLMs" (model not named); `amc_aime` (3,403) is contest text close to the AIME benchmarks. |
| `nvidia/Nemotron-RL-Math-v2` @804418c1 | not available | 7,732 rows; 3,984 are masked DAPO-Math / Skywork-OR1 placeholders (both `excluded` in Team 10's table); the rest mix AoPS, Math StackExchange and "vendor-purchased data" with no per-row source; "All problems and expected answers are verified for correctness using GPT-5.2". |
| `zwhe99/DeepMath-103K` @5cf055d1 | not available | Team 10's table has `TSAI reserves`. Two things found: (1) the Kaggle check finds **2,909 exact copies of MATH test problems** and 5,529 of MATH train ([§1.2](#12-math-gsm8k-and-omni-math-check-on-kaggle)); (2) the paper (arXiv 2504.11456, §3 Stage 4) says "Questions phrased conversationally were rewritten into a standardized format", with "GPT-4o to process the raw questions", so part of the question text is closed-model output, and there is no source column to drop it. F2 also flags 67 near-copies of MMLU items (coverage ≥ 0.5). |
| `nvidia/Nemotron-Cascade-RL-Math` @fcd07b14 | not available | 14,476 rows; by the card: 11,217 NuminaMath-CoT, 1,578 DeepScaleR, 1,257 AceReason-Math (all `excluded` in Team 10's table), 424 OpenMathReasoning. |
| `allenai/Dolci-RL-Zero-Math-7B` @93b5e498 | not available | DAPO-Math (excluded) and Klear-Reasoner math; ODC-BY. |
| `allenai/RLVR-GSM` @b1488451 | not available, I think | GSM8K train (7,473) and test (1,319). Team 10's table says `TSAI reserves`; GSM8K test is in fingerprints v2, and TSAI's 21 Nov MATH ruling ("benchmark data never trains the model") seems to cover the GSM8K train split too. For Team 10 to confirm. |
| `EleutherAI/hendrycks_math` (MATH train) | not available | TSAI, 21 Nov. |
| `KbsdJames/Omni-MATH` @40ba231d | not available | Released only as a benchmark (4,428 rows, one `test` split); Team 10's table: `needs TSAI decision`. |
| DeepScaleR, DAPO-Math-17k, Big-Math-RL-Verified, AceReason-Math, Skywork-OR1 math, Polaris | not available | `excluded` in Team 10's table (unknown, closed or Llama generators, or excluded sources). Team 10's request names DeepScaleR and RLVR-GSM in the RL math row; both are covered above. |

## 3. SFT rows

What was measured, per source: the revision (pinned); rows, with where the count comes from (parquet footers at the
revision, the card, or the dataset viewer; "≈" = file bytes divided by the mean bytes of the sampled rows, used only
where none of those has a count); the licence tag; and a sample of up to 500 rows (250 for SWE-rebench-openhands, one
row group) drawn with seed 0 from random row groups or random byte windows (`tools/sample_sft.py`). Tokens are frozen
p1536 over every message, the reasoning, tool-call arguments and the tool schemas, without ChatML special tokens (a
few per turn). F2 is `decontam_check.py`, full set, on the sample; it is a rate, not the formal check, which must run
on whatever is staged. "Tokens after F2" = rows × (tokens of the sample rows F2 keeps ÷ rows in the sample).
Generators and decisions are copied from Team 10's licence table (not re-read here); every source below already has
a row there.

**Code (request row 1)**

| Source @revision | Rows (source of the count) | Licence (Hub tag) | Generator (Team 10 table) | Team 10 decision | Mean / p50 / p90 tokens | F2 flagged (sample) | Tokens after F2 (est.) |
|---|---:|---|---|---|---|---:|---:|
| nvidia/OpenCodeReasoning-2 (python + cpp) @eadf5359 | 2,572,641 (parquet footers) | cc-by-4.0 | DeepSeek-R1 (MIT) solutions, QwQ-32B (Apache-2.0) critiques | allowed (TSAI 11 Nov) | 7,360 / 6,790 / 14,284 | 3.2% | 18.36B |
| nvidia/OpenCodeInstruct @8f3ba5ba | 5,000,000 (parquet footers) | cc-by-4.0 | Qwen2.5-32B-Instruct + Qwen2.5-Coder-32B-Instruct (Apache-2.0) | TSAI reserves | 420 / 374 / 642 | 2.8% | 2.04B |
| nvidia/Nemotron-SFT-OpenCode-v1 @556d5237 | 383,000 (card, 5 of 6 subsets (question_tool 76K not sampled)) | cc-by-4.0 | gpt-oss-120b + Qwen3-Coder-480B-A35B-Instruct (Apache-2.0) | TSAI reserves | 17,700 / 15,283 / 29,796 | 0.4% | 6.75B |
| open-r1/codeforces-cots `solutions_decontaminated` @39ac85c1 | 40,665 (parquet footers) | cc-by-4.0 | DeepSeek-R1 (MIT) | TSAI reserves | 13,534 / 14,132 / 22,374 | 47.2% | 0.27B |
| bigcode/commitpackft (py, js, ts, java, c++, go, rust) @fc56fe33 | ≈158,024 (bytes / sampled row bytes) | mit | none (human commits) | TSAI reserves | 404 / 409 / 643 | 0.0% | 0.06B |
| nvidia/Nemotron-SFT-Competitive-Programming-v2 @778afc98 | 844,935 (card) | cc-by-4.0, odc-by, mit | not named on the card | excluded (generator not named) | 47,807 / 47,322 / 94,796 | 44.4% | 19.58B |

**Agentic: SWE and terminal (row 2)**

| Source @revision | Rows (source of the count) | Licence (Hub tag) | Generator (Team 10 table) | Team 10 decision | Mean / p50 / p90 tokens | F2 flagged (sample) | Tokens after F2 (est.) |
|---|---:|---|---|---|---|---:|---:|
| nvidia/SWE-Zero-openhands-trajectories @7b3cd106 | 318,115 (viewer) | cc-by-4.0 | Qwen3-Coder-480B-A35B-Instruct (Apache-2.0) | TSAI reserves | 26,574 / 24,914 / 40,836 | 8.8% | 7.64B |
| nvidia/Nemotron-Cascade-SFT-SWE @b4ef73ff | 162,262 (viewer) | cc-by-4.0 | DeepSeek-R1-0528 (MIT) | TSAI reserves | 7,730 / 6,439 / 15,007 | 7.8% | 1.14B |
| nebius/SWE-rebench-openhands-trajectories @35455389 | 67,074 (viewer) | cc-by-4.0 | Qwen3-Coder-480B-A35B-Instruct (Apache-2.0) | TSAI reserves | 58,100 / 55,631 / 82,652 | 20.4% | 3.00B |
| nvidia/Nemotron-Terminal-Corpus @67a3e039 | 366,154 (parquet footers) | cc-by-4.0 | DeepSeek-V3.2 (MIT) | TSAI reserves | 12,885 / 12,147 / 18,965 | 0.4% | 4.69B |

**Tool calling (row 3)**

| Source @revision | Rows (source of the count) | Licence (Hub tag) | Generator (Team 10 table) | Team 10 decision | Mean / p50 / p90 tokens | F2 flagged (sample) | Tokens after F2 (est.) |
|---|---:|---|---|---|---|---:|---:|
| nvidia/Nemotron-Agentic-v1 `tool_calling` @650d5909 | 316,094 (card) | cc-by-4.0 | Qwen3-235B-A22B / Qwen3-32B (Apache-2.0), gpt-oss-120b | TSAI reserves | 3,781 / 3,336 / 7,398 | 1.0% | 1.18B |
| nvidia/Nemotron-SFT-Agentic-v2 `tool_calling` @7c804833 | 707,052 (card) | cc-by-4.0, apache-2.0, mit | DeepSeek-V3.2 (MIT), GLM-4.6 (MIT) | TSAI reserves | 5,980 / 3,049 / 13,457 | 0.4% | 4.21B |
| nvidia/Nemotron-Agentic-v1 `interactive_agent` @650d5909 | 19,028 (card) | cc-by-4.0 | as above | TSAI reserves | 5,847 / 4,808 / 10,636 | 0.0% | 0.11B |

**Math and general (row 5)**

| Source @revision | Rows (source of the count) | Licence (Hub tag) | Generator (Team 10 table) | Team 10 decision | Mean / p50 / p90 tokens | F2 flagged (sample) | Tokens after F2 (est.) |
|---|---:|---|---|---|---|---:|---:|
| open-thoughts/OpenThoughts3-1.2M @61bcf9d4 | 1,200,000 (viewer) | apache-2.0 | QwQ-32B (Apache-2.0) | TSAI reserves | 14,848 / 15,926 / 16,817 | 1.6% | 17.53B |
| nvidia/Nemotron-Science-v1 (RQA + MCQ) @82e1af46 | 226,334 (viewer) | cc-by-4.0 | gpt-oss-120b (Apache-2.0) | TSAI reserves | 3,694 / 1,847 / 9,037 | 0.0% | 0.84B |
| databricks/databricks-dolly-15k @bdd27f4d | 15,011 (viewer) | cc-by-sa-3.0 | none (human) | allowed (CC-BY-SA) | 174 / 105 / 382 | 0.0% | 0.00B |


Notes:
- **OpenCodeReasoning-2 ships without question text**: all 500 sampled rows have `question` = `-`; the questions come
  from TACO, APPS, code_contests and open-r1/codeforces (Team 10's #565 recipe rebuilds them). Its tokens above are the
  R1 generations only, and its F2 rate will rise once the questions are in: 204 of the 500 rows are Codeforces
  problems, and codeforces-cots, which has the questions, loses 47.2% (Codeforces 220, LiveCodeBench 125 of 500).
  Status: partial until the rebuild.
- **The agentic trajectories lose most to SWE-bench Live** (SWE-rebench-openhands 47 of 250 sampled, SWE-Zero 41 of
  500, Cascade-SFT-SWE 35 of 500).
- Nemotron-SFT-Competitive-Programming-v2 is `excluded` in Team 10's table (generator not named) and is listed only
  for its sizes.
- Rows of the target size: Team 10 asks for 400k to 600k code rows, 100k to 250k agentic trajectories, 150k to 300k
  tool-calling dialogues and 200k to 400k math / general rows. Every row has more than that in candidates; the
  choice of subset (and the 32,768-token cap) is Team 10's.

### 3.1 oasst2 (conversation-level profile)

`OpenAssistant/oasst2` @179dd21f (Apache-2.0, not gated), `data/` train and validation parquet; Team 10's row
`sft-oasst2` ("TSAI reserves") asks for the generator to be checked per conversation path. Profile:
[`evidence/oasst2_profile_v1.json`](evidence/oasst2_profile_v1.json) (`tools/oasst2_profile.py`), counts only.
- **Messages kept:** not deleted and review passed: 121,593 of 128,575 in train (4,155 deleted, 2,555 failed review,
  272 not reviewed), 6,247 of 6,599 in validation.
- **Generator, per message:** by the release's own flags, `synthetic` is false and `model_name` empty in all 135,174
  messages, so every turn is marked human-written; no usable conversation has a synthetic turn.
- **Conversations:** the top-ranked path through each message tree (lowest rank at each step), cut after its last
  assistant turn, usable when that leaves two or more turns: **13,159** in train and 692 in validation. Of these,
  9,757 and 537 already end on an assistant turn (a stricter rule); the trees hold 60,733 and 3,108 root-to-leaf
  paths. Team 10's eligibility ledger lists `sft-oasst2` at 9,548 rows, by a rule it does not state. In train: turns
  median 2, p90 4, max 6; frozen p1536 tokens of the turns' text median 328, p99 1,634, max 5,474, 5.39M in all (none
  at 8k or more, so no long-context rows).
- **Languages** (by the first turn): 26 in train; English 5,125 (2.07M tokens), Spanish 4,047, Russian 1,186, Chinese
  681, German 543. **No Hindi and no Bengali conversation:** the release has 0 Hindi messages and 1 Bengali message.
- **F2 and canaries, all 13,851 usable conversations** (turns joined with "\n\n"): 8 flagged (SWE-bench Live 3, MILU
  2, MMLU 1, HLE 1, IN22-Conv 1; their message-tree ids and item ids are in the profile), 0 canary hits. With v3 (#909,
  as merged) 11 are flagged, the 8 and 3 more (MATH, MBPP, TruthfulQA;
  [`evidence/oasst2_v3_check.json`](evidence/oasst2_v3_check.json)). Drop the 11 if oasst2 is staged.

### 3.2 xlam-function-calling-60k (full profile)

`Salesforce/xlam-function-calling-60k` @26d14ebf, `xlam_function_calling_60k.json` (96,116,570 bytes, sha256
`4ef5c6f0…`, pinned in the script), read with our Hub account after it accepted the dataset's terms (29 Nov). CC BY
4.0; TSAI allowed it for training on 29 Nov, to be recorded as "mixed generators: Mixtral and DeepSeek-V2-Chat, no
per-row column" with each licence (Team 10's licence row: Mixtral-8x22B-Instruct, Apache-2.0; DeepSeek-V2-Chat,
DeepSeek Model License). The file has only `id`, `query`, `answers` and `tools` in every row, so the generator of a
row cannot be told, as the ruling assumed. Profile: [`evidence/xlam_profile_v1.json`](evidence/xlam_profile_v1.json)
(`tools/xlam_profile.py`), counts only.
- **Rows:** 60,000, unique ids, 0 rows where `tools` or `answers` fail to parse as JSON. Tools per row median 3, max 8;
  calls per answer median 2, max 52.
- **Frozen p1536 tokens per row** (tools + query + answers): median 333, p99 1,042, max 2,677, 22.4M in all; most of it
  is the tool schemas (17.7M). No row reaches 8k.
- **F2 (v2, full set) on every row** (tools, query and answers joined with "\n\n"): 182 flagged, 164 of them BFCL v3
  (the function-calling benchmark in Team 9's plan; the runs lie in the user query), SWE-bench Live 13, HLE 4, MILU 1;
  0 canary hits. This is the same result as Team 10's own decontamination report (`sft/decontam_report.md`, #437:
  182 flagged, 59,818 kept) and its eligibility ledger, which already leave those rows out.
- **v3** (#909, as merged): 184 flagged, the same 182 and 2 more (MATH test 1, TruthfulQA 1;
  [`evidence/xlam_v3_check.json`](evidence/xlam_v3_check.json)), which a report pinned to v2 does not see. Leave out
  the 184 if xlam is staged; the doc_ids are in the two files.

## 4. Long context (8k to 32k tokens)

Team 10 asks for at least 50,000 rows of 8,192 to 32,768 tokens. Measured share of each sample in that band, and the
rows it implies after F2 (rows × share of the sample that is both in the band and kept by F2):

| Source | Share of sample in 8k-32k | Over 32k | Rows in band after F2 (est.) |
|---|---:|---:|---:|
| open-thoughts/OpenThoughts3-1.2M | 96.4% | 0.0% | 1,137,600 |
| nvidia/OpenCodeReasoning-2 (python + cpp) | 40.8% | 0.0% | 1,023,911 |
| nvidia/Nemotron-SFT-OpenCode-v1 | 91.6% | 6.0% | 349,296 |
| nvidia/Nemotron-Terminal-Corpus | 83.4% | 0.6% | 303,908 |
| nvidia/SWE-Zero-openhands-trajectories | 76.6% | 23.4% | 224,589 |
| nvidia/Nemotron-SFT-Agentic-v2 `tool_calling` | 13.8% | 2.8% | 96,159 |
| nvidia/Nemotron-SFT-Competitive-Programming-v2 | 16.6% | 64.8% | 62,525 |
| nvidia/Nemotron-Cascade-SFT-SWE | 34.8% | 0.2% | 49,328 |
| nvidia/Nemotron-Agentic-v1 `tool_calling` | 7.8% | 0.0% | 24,655 |
| nvidia/Nemotron-Science-v1 (RQA + MCQ) | 10.0% | 1.0% | 22,633 |
| open-r1/codeforces-cots `solutions_decontaminated` | 73.2% | 0.0% | 14,233 |
| nvidia/Nemotron-Agentic-v1 `interactive_agent` | 18.6% | 0.0% | 3,539 |

So the band is well covered; the long-CoT and agentic sources give most of it (OpenCodeReasoning-2's count is before its questions are added back, which makes its rows longer). SWE-rebench-openhands is almost all
over 32k (99.2% of its sample), so it does not help this band without cutting.

## 5. The 38 packs

The 38 packs are pre-training text (code, code-adjacent, English web, math web, science PDFs, Indic). None of them is
instruction, chat or RL data, so none answers a Team 10 row as it stands.

## 6. Differences from Team 10's request and licence table (findings, for Team 10 to check)

1. `nvidia/Nemotron-RL-math-OpenMathReasoning` (the source of pool v1) and `nvidia/Nemotron-RL-math-stack_overflow` are
   not in the licence table; each needs a row.
2. DeepMath-103K (`TSAI reserves`, "use") holds 2,909 exact MATH test problems and GPT-4o-rewritten questions
   ([§2](#2-other-rl-math-candidates-checked)).
3. The RL math row of the request names DeepScaleR (`excluded` in the table) and RLVR-GSM (GSM8K).
4. `nvidia/Nemotron-RL-math-OpenMathReasoning`'s `validation.jsonl` is AIME 2024; any tool that loads the repository
   whole would pull benchmark items onto the machine.
5. Fingerprints v2 has no MATH, MATH-500 or Omni-MATH; pools built from AoPS need the extra check in §1.2 (Team 10's
   `math500_guard.py` does the MATH-500 part for MATH train).
6. The RL code row asks for 3,500 to 20,000 tasks, and Team 10's own pinned training pool is 3,251, 3,199 after the
   free-reward exclusion (66 ids; Team 10's 23 Nov amendment). The 15 tasks over the 65,536-character output cap are
   not listed on main ([§8](#8-the-rl-code-pool-request-3-row-1)).
7. `sft-oasst2`: Team 10's row expects "sparse Hindi/Bengali" and possible synthetic nodes. In the 2023-11-05 release
   (`data/` parquet @179dd21f) there are no Hindi messages, one Bengali message and no conversation in either, and no
   synthetic node (`synthetic` false, `model_name` empty in all 135,174 messages); 8 conversations share runs with
   test items (SWE-bench Live, MILU, MMLU, HLE, IN22-Conv), 11 with v3 (#909)
   ([§3.1](#31-oasst2-conversation-level-profile)).
8. Fingerprints v2 has no MATH; v3 (#909) has MATH test with its solutions, and flags 608 rows of the pool built
   without it (584 MATH test, 24 MMLU-Pro test), none of which the Kaggle check had flagged: it matched questions
   with MATH problems as whitespace-split 13-word runs, while v3 splits at punctuation and symbols
   ([§1.2](#12-math-gsm8k-and-omni-math-check-on-kaggle)).
9. `sft-salesforce-xlam-60k`: our full F2 run agrees with Team 10's report (182 flagged, 164 BFCL v3, 59,818 kept);
   v3 (#909) flags 2 more (MATH test 1, TruthfulQA 1); and the file has no per-row generator column, as TSAI's ruling
   assumed ([§3.2](#32-xlam-function-calling-60k-full-profile)).

## 7. How to reproduce

From the repo root, with the lab venv (`.venv/bin/python`; pyarrow, tokenizers, huggingface_hub). Data goes to
`~/Workspace/era-v5-data/g1-pt/` (outside the repo). The frozen p1536 tokenizer is checked by sha256 in every script.

```bash
P=teams/01-data-a/post_training; T=$P/tools; D=teams/09-evaluation/decontam
# pin revisions, licence tags, file sizes and viewer row counts; save the cards
python $T/hub_info.py <cards_dir> nvidia/Nemotron-RL-math-OpenMathReasoning nvidia/Nemotron-RL-math-stack_overflow ...
# fetch the RL math candidates at their pinned revisions (train files only; big parquet sets by column)
python $T/fetch_math.py omr_rl so_rl rlmath_v2 deepmath openr1 sftmath_v4
# docs.parquet + stats.json per candidate (rows, duplicates, cleaning-contract counts, p1536 tokens)
python -I $T/prepare_pool.py omr_rl so_rl rlmath_v2 deepmath openr1 sftmath_v4
# F2 (formal tool, full set) and canary scan, per candidate; then the per-benchmark profile
python -s $D/decontam_check.py <pool>/docs.parquet --max-items 100000 > <pool>/f2_flagged.jsonl
python -s $D/canary_scan.py <pool>/docs.parquet
python -I $T/f2_profile.py <pool>/f2_flagged.jsonl
# answer types with Team 10's math_verifier.py, and exact overlap between candidates
python -I $T/answer_types.py teams/10-post-training/rl/math/math_verifier.py omr_rl so_rl rlmath_v2 deepmath openr1
python -I $T/overlap.py omr_rl so_rl rlmath_v2 deepmath openr1 sftmath_v4
# MATH / MATH-500 / GSM8K / Omni-MATH check: on Kaggle only (CPU kernel, internet on), never on the dev machine
#   kaggle kernels push -p <folder with kaggle_math_overlap.py and its kernel-metadata.json>
# build the RL math pool (twice: the files must be byte-identical), then the formal F2 on the built file
# (the committed drop list, the committed v3 drop list and the v2 set are required and checked by sha256)
python -s $P/build_rl_math_pool.py --jsonl <train.jsonl> --out <out>
python -s $P/build_rl_math_pool.py --jsonl <train.jsonl> --out <out2>
# formal F2 and canary on the audit projection, count-only evidence tied to the parquet's sha256
python -s $T/f2_evidence.py <out> $P/evidence/rl_math_pool_v1_f2_evidence.json
# the 8,504 doc_ids shared with Nemotron-SFT-Math-v4 (needs prepare_pool.py's omr_rl and sftmath_v4)
python -I $T/sft_overlap_ids.py <out>/rl_math_pool_v1.parquet $P/rl_math_pool_v1_sft_math_v4_overlap.json
# oasst2: conversation-level profile with F2 and canaries
python -s $T/oasst2_profile.py <work dir> $P/evidence/oasst2_profile_v1.json
# v3 check (#909, as merged), on an export of its merge commit (pyarrow 23.0.1, as pinned, for byte-identical inputs):
M=b9419514d9dbf093cdd324cffa753ba97b99c652   # #909's merge commit
#   git archive $M teams/09-evaluation | tar -x -C <export>
# the v3 drop list is made on the pool built without it: the builder at ba707256 (parquet 56394b30…, projection bf562d28…).
# The committed list was made at c2b8e4e7 (set 3f14c40a…); with the merged set the same command gives the same 608 doc_ids:
python -s $T/v3_check.py <export> $M <out of ba707256's builder>/rl_math_pool_v1_text.parquet $P/evidence/rl_math_pool_v1_v3_drop_list_recheck.json
python -s $T/v3_check.py <export> $M <out>/rl_math_pool_v1_text.parquet $P/evidence/rl_math_pool_v1_v3_check.json
python -s $T/v3_check.py <export> $M <work dir>/oasst2_conversations_text.parquet $P/evidence/oasst2_v3_check.json
# xlam (gated: needs a Hub token whose account accepted the terms, or HF_HUB_OFFLINE=1 on a <work dir> that holds
# raw/xlam_function_calling_60k.json): full profile with F2, canaries, then v3
python -s $T/xlam_profile.py <work dir> $P/evidence/xlam_profile_v1.json
python -s $T/v3_check.py <export> $M <work dir>/xlam_rows_text.parquet $P/evidence/xlam_v3_check.json
# SFT samples (500 rows each, seed 0), then F2 and canary on each sample
python -I $T/sample_sft.py ocr2 cf_cots oci opencode compprog_v2 commitpackft agentic_v1_tool agentic_v1_inter \
    agentic_v2_tool ot3 science_v1 dolly swe_rebench_oh cascade_swe swe_zero terminal
# tests of the builder
python -m pytest $P/tests -q
```

Without `--jsonl`, `build_rl_math_pool.py` downloads `train.jsonl` at the pinned revision itself and checks its
sha256. The parquet is not committed; its sha256 is in `pack_table_post_training_v1.json`.

## 8. The RL code pool (request §3, row 1)

The pool is Team 10's own, pinned in #564. Team 1 hands nothing new over yet; this section reads Team 10's records on
main so that the row in §0 has its status, counts and gap.

- **The split is Team 10's own.** From the 3,723 v1 rows, the close pool is 3,577 (116 statement-less and 30
  effort-suite tasks removed). The RL held-out set is 255 tasks, 252 of them in the close pool, and 82 pool tasks are in
  the SFT held-out split, 8 of them also held-out. So the training pool is 3,577 − 252 − 82 + 8 = 3,251. The id lists
  are private (the manifest holds their sha256), so Team 1 cannot re-derive the split. The counts agree across #564's
  request file, `rl_data_v1_close.json` and the 28 Nov staging recipe; the training-pool file's sha256 (`cd1aa76e…`)
  is the same in the request file, the staging recipe and `capstone/rl_job_v1.py`.
- **What is removed at training time** (`capstone/rl_job_v1.py`): the trained pool is the training pool minus the 66
  free-reward ids (`capstone/rl_exclusions_v1/free_reward_ids.txt`, sha256 `c9756895…`: 23 from the 18 Nov verifier
  audit and 43 found by `rl-data/free_reward_ids.py`) and the 55 effort-suite ids, which are already out of the close
  pool.
  - With the 66-id list the job removes 52 free-reward ids from the 3,251, a trained pool of **3,199**: the counts the
    job prints, as given in Team 10's 23 Nov amendment to `teams/10-post-training/jobs/2026-11-19-g10-rl-dryrun1.md`
    (the list at sha256 `c9756895…`, which `rl_job_v1.py` pins). The 18 Nov dry-run log was made with the 23-id list:
    18 removed, a trained pool of 3,233.
  - The 15 tasks whose expected output is longer than `stdio_check.py`'s 65,536-character cap per test can never score.
    Team 10's request names the count, but only 2 of the ids are on main (`jobs/2026-11-17-dt-then-rl-code.md`), so how
    many of them are in the training pool is not public.
- **Gap:** Team 10 asks for 3,500 to 20,000 tasks. The trained pool is 3,199, so it is at least 301 tasks short
  of the minimum. The request names what could fill it (verified Python, JS/TS and Go execution tasks, and SWE-rebench
  tasks); this reply does not survey them.
- **Python-2-only references:** the 1,519 codechef and hackerearth tasks in the close pool stay, as TSAI ruled at Gate 3
  (21 Nov).

Sources (all on main, under `teams/10-post-training/`): `jobs/2026-11-18-rl-data-v1-pool.md` (#564),
`rl-data/manifests/rl_data_v1_close.json`, `results/rl_data_v1_close.md`, `capstone/rl_job_v1.py`,
`capstone/rl_exclusions_v1/free_reward_ids.txt`, `jobs/2026-11-19-g10-rl-dryrun1.log`,
`jobs/2026-11-17-dt-then-rl-code.md`, `jobs/2026-11-28-g10-dryrun2-staging-recipe.md`,
`licences/licence_table.md` (`rl-code-code-contests`), `docs/data_request_teams1_2_v1.md` (§3).
