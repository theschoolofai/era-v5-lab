# Romanised cap and code-mixing on the Indic shards, v3 (29 Nov 2026)

Lab 5, Data B. Task 3: "Apply the romanised cap (`romanised/token_share.py`) on the full corpus." Lead item 6:
"Transliteration and code-mixing. What share of text is romanised or mixed with English? Cap and label it as the share
rule says, and report per language." The threshold file also answers design task 0(e) ("Write the thresholds in a file
so the result can be repeated"): `codemix_thresholds_v1.json`.

**Input.** The corpus-v1 shards do not exist yet: the production run stopped at dedup (#986). The full corpus that
exists today is TSAI's 18 sample-v0 Indic train shards of 16 Nov (p1536, sha256 `e6b93a93…25a64b`; 273,114 documents,
135,300,239 tokens with EOS). `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-fw2` and `ind-ta-sangraha-s` have no shard; they are
checked on their raw sample-v0 train parts in [Packs with no shard](#packs-with-no-shard). The rerun on corpus-v1 is one
command: [Rerun on corpus-v1](#rerun-on-corpus-v1).

## Result

- **Romanised (the cap).** 2 of 273,114 documents are romanised by the decided rule (more than half the words in
  romanised segments): `ind-bn-sangraha-v` `99c1c35039052c64` (162 tokens, a forum post in romanised Bengali) and
  `ind-kn-fw2` `5b549129d9f39541` (4,584 tokens, Kannada with its IAST transliteration and an English translation).
  Cap share: kn 0.0311%, bn 0.0011%, every other language 0%. The cap is 1% per language, so **nothing is dropped**;
  both documents are kept and labelled `romanised`.
- **Why so few.** Two in 273,114 is expected: every Indic pack is a one-language subset of its source, chosen by
  language label upstream. FineWeb-2 subsets are chosen by its GlotLID label, per language and script (`hin_Deva`,
  ...; `teams/02-data-b/mix/ke2_heldout_v1.md`, `teams/02-data-b/mix/word_cost_v1.md`). HPLT 3.0 comes from its
  `sorted/hin_Deva` release and Sangraha from its per-language folders (`verified/<iso3>/`, `synthetic/<lang_Script>/`;
  `teams/02-data-b/indic_sources_v1.md`). IndicCorp v2 is split by language upstream; how is not recorded in this repo.
  TSAI's README of the sample-v0 download also says "Romanised Indic is not in v0". The cap guards against sources
  added later. The detector's recall on known romanised documents is in
  [Recall](#recall-on-known-romanised-documents).
- **Code-mixed with English.** 6,648 documents (2.43%), 4,642,667 tokens (3.43%) have at least 10% of their words, and
  at least 5 words, in Latin letters outside romanised segments. Highest: mr 6.16% of tokens; lowest: bn 2.38%. Kept
  and labelled `code_mixed`.
- **English-heavy.** 288 documents, 252,839 tokens (0.19%) have more than half their words in Latin letters and enough
  English function words. Labelled `english_heavy`.
- **Other Latin-script text.** 47 documents, 59,649 tokens (0.04%): more than half Latin letters but not English. 29 are
  in `ind-kn-sangraha-v` (1.00% of its tokens); the ones read are Bible translations into non-Indian languages.
  Labelled `latin_other`.
- Tokens that contain a Latin letter: 1.36% of all Indic tokens (column `latin_token_share`).

## What the cap and the labels do, per language

Every document gets one label in the column **`script_mix`**: `native`, `code_mixed`, `english_heavy`, `latin_other` or
`romanised`. Romanised documents also get **`cap`** = `keep` or `drop`. Both are in `script_mix_labels.csv`, committed
here: one row per document that is not `native` (6,985 rows: 6,648 `code_mixed`, 288 `english_heavy`, 47
`latin_other`, 2 `romanised`), columns `pack_id`, `doc_id`, `script_mix`, `n_tokens`, `cap`; ids and counts only, no
text. sha256 in [Files](#files).

| lang | docs | tokens | romanised: kept docs (tokens) | romanised: dropped | cap share | code_mixed: docs, tokens (share of tokens) | english_heavy: docs, tokens (share) | latin_other: docs, tokens (share) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bn | 20,816 | 15,142,730 | 1 (162) | 0 | 0.0011% | 461, 359,866 (2.38%) | 40, 29,288 (0.19%) | 0, 0 (0.00%) |
| gu | 22,689 | 16,066,252 | 0 (0) | 0 | 0.0000% | 763, 524,491 (3.26%) | 87, 101,612 (0.63%) | 2, 326 (0.00%) |
| hi | 153,777 | 41,666,277 | 0 (0) | 0 | 0.0000% | 2,087, 1,465,730 (3.52%) | 24, 7,751 (0.02%) | 2, 94 (0.00%) |
| kn | 21,274 | 14,716,190 | 1 (4,584) | 0 | 0.0311% | 728, 418,628 (2.84%) | 56, 41,632 (0.28%) | 29, 47,465 (0.32%) |
| mr | 23,414 | 14,405,459 | 0 (0) | 0 | 0.0000% | 1,550, 888,067 (6.16%) | 24, 21,008 (0.15%) | 5, 4,435 (0.03%) |
| sa | 5,667 | 13,940,676 | 0 (0) | 0 | 0.0000% | 152, 399,743 (2.87%) | 2, 1,241 (0.01%) | 1, 69 (0.00%) |
| ta | 6,795 | 4,497,005 | 0 (0) | 0 | 0.0000% | 287, 160,326 (3.57%) | 22, 13,815 (0.31%) | 4, 3,544 (0.08%) |
| te | 18,682 | 14,865,650 | 0 (0) | 0 | 0.0000% | 620, 425,816 (2.86%) | 33, 36,492 (0.25%) | 4, 3,716 (0.03%) |
| **all** | **273,114** | **135,300,239** | **2 (4,746)** | **0** | **0.0035%** | **6,648, 4,642,667 (3.43%)** | **288, 252,839 (0.19%)** | **47, 59,649 (0.04%)** |

Command (90.0 s on one laptop core; it prints the table, then `0 dropped by the cap`):

```bash
cd teams/02-data-b/romanised
python3 cap_shards.py --shards-dir <folder with the 16 Nov sample-v0 shards> --tokenizer <p1536 tokenizer.json> \
    --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
    --thresholds codemix_thresholds_v1.json --out-dir out
```

Tokens per language are all tokens of the language's shards, translated `sangraha-s` packs included, as
`token_share.py` counts them. `ind-hi-hplt` is not one of the staged corpus-v1 packs; without it hi has 33,575,561
tokens and still 0 romanised documents.

What each label means and what happens to it:

| `script_mix` | rule (numbers in `codemix_thresholds_v1.json`) | what happens now | status |
|---|---|---|---|
| `romanised` | `doc_detector.decide`: more than 50% of all words are Latin words in romanised segments | kept while the language's romanised tokens are at most 1% of its tokens; above that, dropped at random with seed 0 until at or below 1% | decided (TSAI, 16 Nov, #481) |
| `code_mixed` | not romanised; Latin words outside romanised segments are at least 10% of all words and at least 5 words | kept, labelled | Data B proposal; no TSAI rule for code-mixed text (Gap) |
| `english_heavy` | Latin words outside romanised segments are more than 50% of all words, and at least 5% of the Latin words are English function words | labelled; keep, relabel or drop is task 0(d)'s rule | Gap: task 0 decides |
| `latin_other` | as `english_heavy`, with fewer English function words | labelled; another language, so a candidate for drop under task 0(d) | Gap: task 0 decides |
| `native` | everything else | kept | - |

A native document with a romanised heading or comment stays `native` or `code_mixed` (policy rule 3); its romanised
segments are counted for scale in `romanised_segment_tokens` (615 documents, 57,211 tokens, 0.042%).

## Per pack

From `codemix_share_v1.csv` (same command). Shares are of the pack's documents / tokens.

| pack | docs | tokens | Latin-letter tokens | romanised docs | code_mixed docs / tokens | english_heavy docs / tokens | latin_other docs / tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| ind-bn-fw2 | 10,704 | 7,127,920 | 0.80% | 0 | 1.66% / 2.09% | 0.29% / 0.32% | 0.00% / 0.00% |
| ind-bn-sangraha-v | 10,112 | 8,014,810 | 0.72% | 1 | 2.80% / 2.63% | 0.09% / 0.08% | 0.00% / 0.00% |
| ind-gu-fw2 | 22,689 | 16,066,252 | 1.74% | 0 | 3.36% / 3.26% | 0.38% / 0.63% | 0.01% / 0.00% |
| ind-hi-fw2 | 13,773 | 8,988,818 | 2.96% | 0 | 5.55% / 7.29% | 0.10% / 0.07% | 0.00% / 0.00% |
| ind-hi-hplt | 8,386 | 8,090,716 | 2.66% | 0 | 8.30% / 6.85% | 0.02% / 0.01% | 0.00% / 0.00% |
| ind-hi-indiccorp | 109,668 | 9,343,359 | 0.54% | 0 | 0.16% / 0.37% | 0.00% / 0.00% | 0.00% / 0.00% |
| ind-hi-sangraha-s | 7,467 | 5,988,971 | 0.09% | 0 | 0.01% / 0.00% | 0.05% / 0.00% | 0.00% / 0.00% |
| ind-hi-sangraha-v | 14,483 | 9,254,413 | 1.51% | 0 | 3.09% / 2.40% | 0.02% / 0.00% | 0.01% / 0.00% |
| ind-kn-fw2 | 7,735 | 4,737,714 | 1.75% | 1 | 4.80% / 4.24% | 0.50% / 0.47% | 0.00% / 0.00% |
| ind-kn-sangraha-s | 5,185 | 5,217,346 | 0.26% | 0 | 0.21% / 0.14% | 0.06% / 0.11% | 0.00% / 0.00% |
| ind-kn-sangraha-v | 8,354 | 4,761,130 | 2.37% | 0 | 4.14% / 4.41% | 0.17% / 0.28% | 0.35% / 1.00% |
| ind-mr-fw2 | 11,250 | 7,146,419 | 2.24% | 0 | 7.72% / 7.44% | 0.16% / 0.28% | 0.00% / 0.00% |
| ind-mr-sangraha-v | 12,164 | 7,259,040 | 1.60% | 0 | 5.61% / 4.91% | 0.05% / 0.02% | 0.04% / 0.06% |
| ind-sa-fw2 | 5,667 | 13,940,676 | 0.28% | 0 | 2.68% / 2.87% | 0.04% / 0.01% | 0.02% / 0.00% |
| ind-ta-sangraha-v | 6,795 | 4,497,005 | 1.48% | 0 | 4.22% / 3.57% | 0.32% / 0.31% | 0.06% / 0.08% |
| ind-te-fw2 | 5,670 | 4,758,086 | 1.93% | 0 | 4.46% / 4.53% | 0.46% / 0.72% | 0.00% / 0.00% |
| ind-te-sangraha-s | 4,419 | 4,781,160 | 0.17% | 0 | 0.18% / 0.07% | 0.00% / 0.00% | 0.00% / 0.00% |
| ind-te-sangraha-v | 8,593 | 5,326,404 | 1.42% | 0 | 4.18% / 3.88% | 0.08% / 0.04% | 0.05% / 0.07% |

- The translated `sangraha-s` packs have almost no Latin text (0.09% to 0.26% of tokens).
- `ind-hi-indiccorp` is mostly single sentences (109,668 documents, 85 tokens on average), so few reach 5 Latin words.
- For task 0: `ind-kn-sangraha-v` holds 29 `latin_other` documents and `ind-mr-sangraha-v` 5; the ones read are not
  Kannada or Marathi at all (see [Checked by eye](#checked-by-eye)).

## Packs with no shard

Raw sample-v0 train parts (no cleaning, no tokens, so document counts only and no cap):

| pack | docs | docs with romanised segments | romanised docs | code_mixed | english_heavy | latin_other |
|---|---:|---:|---:|---:|---:|---:|
| ind-ml-fw2 | 18,976 | 12 | 0 | 1,388 (7.31%) | 130 (0.69%) | 7 (0.04%) |
| ind-or-fw2 | 33,684 | 26 | 0 | 1,149 (3.41%) | 72 (0.21%) | 3 (0.01%) |
| ind-ta-fw2 | 6,766 | 9 | 0 | 302 (4.46%) | 44 (0.65%) | 3 (0.04%) |
| ind-ta-sangraha-s | 4,336 | 2 | 0 | 9 (0.21%) | 5 (0.12%) | 0 (0.00%) |

Command (27.6 s): `python3 cap_shards.py --parts-dir <folder with the four pack folders of part-00000.parquet>
--thresholds codemix_thresholds_v1.json --out-dir out_noshard`. In tokens, `token_share.py` on the same raw parts finds
0 romanised documents in ml (13,618,448 tokens), or (15,293,465) and ta (13,527,067, three packs).

Raw text has more Latin text than cleaned shards. The same run on all 22 raw parts (125.4 s) gives 3.24% `code_mixed`
documents, against 2.43% in the 18 shards. How much cleaning changes a pack differs: of the raw `code_mixed`
documents, 431 of 696 are `native` in the shard and 117 are not in it for `ind-sa-fw2`, but 762 of 892 (`ind-hi-fw2`)
and 862 of 915 (`ind-mr-fw2`) stay `code_mixed`. So these four rows may fall after cleaning, by an amount not known yet
(Gap until they have shards).

## Thresholds

`codemix_thresholds_v1.json`, read by `cap_shards.py`. The romanised rule and the cap are only recorded there:
`cap_shards.py` stops if they differ from `doc_detector.py`.

| key | value | why |
|---|---|---|
| `romanised` | majority 0.5, 2 distinct list words or 2 IAST letters per segment | decided rule, `romanised_policy_v1.md` |
| `cap`, `seed` | 0.01, 0 | decided cap (TSAI, 16 Nov, #481); seed as in the policy |
| `codemix_min_share` | 0.10 | Data B's judgement after reading 21 documents ([Checked by eye](#checked-by-eye)): between 5% and 10% the Latin words are mostly page furniture (subscribe and share buttons, menus, a site name); from 10% on they are mostly English phrases, English glosses of names, or embedded English quotes and tweets |
| `codemix_min_latin_words` | 5 | one or two Latin words in a short document (a brand, a name) is not code-mixing; it changes the share by 0.14 points (table below) |
| `english_heavy_min_share` | 0.5 | the same majority rule as for romanised text |
| `english_min_function_share`, `english_function_words` | 0.05; 38 words | separates English from other Latin-script text; words that romanised Hindi also uses (the, to, is, in, me, or, ...) are left out |

The code-mixed share depends on `codemix_min_share` (same command with only that value changed):

| lang | min share 0.05 | **0.10 (v1)** | 0.20 | 0.10, no minimum word count |
|---|---:|---:|---:|---:|
| bn | 3.82% / 4.27% | **2.21% / 2.38%** | 1.02% / 1.16% | 2.24% / 2.38% |
| gu | 6.22% / 6.26% | **3.36% / 3.26%** | 1.23% / 1.25% | 3.36% / 3.26% |
| hi | 3.00% / 7.94% | **1.36% / 3.52%** | 0.48% / 1.25% | 1.59% / 3.54% |
| kn | 6.54% / 6.55% | **3.42% / 2.84%** | 1.62% / 1.48% | 3.45% / 2.85% |
| mr | 13.04% / 12.98% | **6.62% / 6.16%** | 1.89% / 1.75% | 6.64% / 6.17% |
| sa | 4.66% / 3.70% | **2.68% / 2.87%** | 1.31% / 0.23% | 2.74% / 2.87% |
| ta | 9.60% / 9.35% | **4.22% / 3.57%** | 1.74% / 1.30% | 4.28% / 3.57% |
| te | 7.30% / 6.49% | **3.32% / 2.86%** | 1.33% / 1.12% | 3.38% / 2.87% |
| all | 4.96% / 7.17% | **2.43% / 3.43%** | 0.90% / 1.20% | 2.58% / 3.44% |

(share of documents / share of tokens; each column is one run of 90 to 100 s)

## Checked by eye

Doc ids only. 45 different documents read (`<pack>` `doc_id`; `0bd06db2c995af43` is in two groups), plus the two
romanised ones:

- Latin share 5-10% (6): `ind-sa-fw2` `f636893d721641c0`, `ind-gu-fw2` `c7ff1d3f57bab9e1`, `ind-ta-sangraha-v`
  `f4016a7690344bec`, `ind-hi-fw2` `b2eae13338259c61`, `ind-bn-fw2` `24ae951671f51d82`, `ind-kn-fw2`
  `f2d1e3cba2212cf7`. Four are page furniture or book and site names; two hold an English sentence or quote.
- Latin share 10-20% (8, `code_mixed`): `ind-hi-fw2` `e4eda2f261a3eff5`, `cbb98966ec70281e`; `ind-mr-fw2`
  `5c324ee117a40052`, `c4f00a94d523038f`, `f3f0aec5f9581b79`, `f00725d9cab54f5a`; `ind-ta-sangraha-v`
  `69b6f32220169574`; `ind-kn-fw2` `c907db6fa3fb4026`. English glosses of names in brackets, English words inside
  native sentences, embedded English tweets, English job titles; one (`cbb98966ec70281e`) is a dateline and share
  buttons.
- Latin share 30-50% (7, `code_mixed`): `ind-gu-fw2` `fc7662e839458a3c`, `d06dfe38f6bb8021`; `ind-hi-fw2`
  `b63cbc1aae152eac`, `e4be0e8c2c898ea1`, `11a7a730f705503a`; `ind-bn-sangraha-v` `a94d13e88868a000`,
  `cc4b9feccae04a8f`. Native text with English paragraphs (a parallel translation, quoted posts, site text).
- `english_heavy` (8 drawn, seed 0): `ind-te-fw2` `a2947b667ed5fb68`, `e3302b6ce0259728`; `ind-te-sangraha-v`
  `01a7d40bacd4adac`; `ind-gu-fw2` `956cd8d048bfcaeb`, `f410c17d2b8b894c`; `ind-hi-hplt` `6cb656f316fd0d23`;
  `ind-bn-fw2` `424c6eefd0137005`; `ind-hi-fw2` `0bd06db2c995af43`. All 8 are English, or native text with an
  English version longer than it.
- `latin_other` (8 drawn, seed 0): `ind-mr-sangraha-v` `086204650e7f23fb`, `a8e03eecd88c6de2`; `ind-kn-sangraha-v`
  `75f9c1a16a56851e`, `93089a2d4d0b5b0e`, `54948bbdb178c562`, `4853c2708d423844`; `ind-gu-fw2` `ecc1de0926f8a8ae`,
  `b25d36582585029d`. 6 are other languages (Bible translations, a product page in a Turkic language); 2 are English
  with no function words (a list of language names, a three-word comment line), so `latin_other` holds some English.
- More than 50% Latin before the English check (9): `ind-gu-fw2` `697619c41ceac645`; `ind-hi-fw2`
  `0bd06db2c995af43`; `ind-kn-sangraha-v` `2d3b7e3590446bfa`, `4b94d64bd5f92be7`, `b07edbe4799275ec`,
  `b68d9cf5aac9fd95`; `ind-bn-fw2` `7b2099603e4ec7c1`; `ind-mr-fw2` `d0aa9f6f14894c72`; `ind-kn-fw2`
  `b504e1b8d693c2c9`. 3 of the 9 are not English, which is why the English check was added.
- `romanised` (both): see [Result](#result). In `5b549129d9f39541` the romanised share (58%) also counts English words
  that share a segment with the IAST text.

## Recall on known romanised documents

The rule `cap_shards.py` uses (`doc_detector.decide`, word list), run once on the 100 labelled documents of
`testset_100.csv` (#213, part 1): 52 a reader marked D2, 33 after `checked_labels.csv`, and 48 no reader marked.
Command (0.5 s; it checks the packs against `packs_SHA256SUMS` and prints `21 packs match packs_SHA256SUMS; 100 test
documents`):

```bash
python3 recall_testset.py --packs-dir <folder with the week-1 ind-* sample packs>
```

| level | labels | known D2 | flagged | true pos | false pos | missed | precision | recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| contains (a romanised segment) | readers | 52 | 25 | 25 | 0 | 27 | 100% | 48% |
| contains (a romanised segment) | checked | 33 | 25 | 23 | 2 | 10 | 92% | 70% |

- These are the word-list rows of `eval_v2.md`, reproduced with the same code.
- At the majority level (the cap's rule, `script_mix` = `romanised`) 0 of the 100 documents are flagged; the highest
  romanised word share is 35% (`ind-hi-indiccorp` `62707cd1ddf37b45`). No test document is labelled mostly romanised,
  so this level has no recall to give (Gap). In review (#327), every week-1 document with more than half its words in
  Latin letters was English, another language or broken text, apart from a Kannada phrasebook well under half
  romanised; the closest case, `ind-te-fw2` `8cac6c338ccde963`, is about 40% romanised by a rough count
  (`romanised_policy_v1.md`).
- Most misses at the contains level are reader marks on English or names, or one or two romanised words in a title or
  comment (`README.md`; every miss is listed in `eval_v1.md`). One or two words cannot make a document mostly
  romanised, so these misses do not change the cap's count (Data B's reading, not measured).

## Compared with v2

v2 is `romanised_token_share_v2.csv` (#481): `token_share.py` on the 22 week-1 diagnosis packs. Two steps in between
use `token_share.py` from main unchanged: R3 on the 22 raw sample-v0 train parts, R4 on the 18 shards decoded to text
with `teams/09-evaluation/decontam/decode_shard.py` (all 18 pass its checks).

| lang | tokens v2 / v3 | romanised docs v2 / R3 / R4 / v3 | cap share v2 / v3 | docs with romanised segments v2 / R3 / R4 / v3 | romanised segment tokens v2 / R3 / R4 / v3 | segment share v2 / v3 |
|---|---:|---:|---:|---:|---:|---:|
| bn | 826,219 / 15,142,730 | 0 / 1 / 1 / 1 | 0.0000% / 0.0011% | 2 / 21 / 20 / 20 | 134 / 1,595 / 1,335 / 1,334 | 0.0162% / 0.0088% |
| gu | 375,135 / 16,066,252 | 0 / 0 / 0 / 0 | 0.0000% / 0.0000% | 3 / 64 / 64 / 64 | 98 / 3,800 / 3,785 / 3,825 | 0.0261% / 0.0238% |
| hi | 2,523,352 / 41,666,277 | 0 / 0 / 0 / 0 | 0.0000% / 0.0000% | 22 / 490 / 405 / 405 | 1,085 / 42,533 / 33,552 / 33,589 | 0.0430% / 0.0806% |
| kn | 1,185,943 / 14,716,190 | 0 / 1 / 1 / 1 | 0.0000% / 0.0311% | 1 / 36 / 36 / 36 | 81 / 12,035 / 12,032 / 12,027 | 0.0068% / 0.0817% |
| ml | 341,786 / - | 0 / 0 / - / - | 0.0000% / - | 0 / 12 / - / - | 0 / 1,010 / - / - | 0.0000% / - |
| mr | 680,066 / 14,405,459 | 0 / 0 / 0 / 0 | 0.0000% / 0.0000% | 1 / 49 / 49 / 49 | 40 / 6,801 / 3,115 / 3,208 | 0.0059% / 0.0223% |
| or | 211,193 / - | 0 / 0 / - / - | 0.0000% / - | 0 / 26 / - / - | 0 / 1,496 / - / - | 0.0000% / - |
| sa | 1,505,274 / 13,940,676 | 0 / 0 / 0 / 0 | 0.0000% / 0.0000% | 4 / 50 / 12 / 12 | 310 / 7,185 / 433 / 433 | 0.0206% / 0.0031% |
| ta | 1,159,694 / 4,497,005 | 0 / 0 / 0 / 0 | 0.0000% / 0.0000% | 4 / 29 / 18 / 18 | 710 / 4,044 / 2,334 / 2,333 | 0.0612% / 0.0519% |
| te | 1,267,496 / 14,865,650 | 0 / 0 / 0 / 0 | 0.0000% / 0.0000% | 2 / 12 / 11 / 11 | 466 / 533 / 458 / 462 | 0.0368% / 0.0031% |
| all | 10,076,158 / 135,300,239 | 0 / 2 / 2 / 2 | 0.0000% / 0.0035% | 39 / 789 / 615 / 615 | 2,924 / 81,032 / 57,044 / 57,211 | 0.0290% / 0.0423% |

Every difference, and where it comes from:

1. **Data.** v2: 22 week-1 packs of 500 raw documents (11,000). v3: 18 cleaned sample-v0 shards (273,114). The two
   samples share no document (sample-v0 README, rule 3).
2. **Packs.** v3 has no ml and or (no shard) and only `ind-ta-sangraha-v` for ta; the four missing packs are in
   [Packs with no shard](#packs-with-no-shard). Both include `ind-hi-hplt` and the `sangraha-s` packs.
3. **Romanised documents, 0 to 2, and cap share, 0% to 0.0035%.** Both documents are in the raw parts (R3), so the
   bigger sample finds them; cleaning keeps them (R4). Neither is near the cap.
4. **Tokens.** v3 counts the shard's tokens, one EOS per document included (as the manifests and `share_split.py`);
   `token_share.py` encodes without EOS. On the same shards: 135,300,239 = 135,027,125 (R4) + 273,114 documents. The
   two romanised documents: 162 and 4,584 tokens in v3, 161 and 4,583 in R4.
5. **Documents with romanised segments, 39 to 615.** The sample is 25 times bigger. R3 to R4 (cleaning): hi 490 to 405,
   sa 50 to 12, ta 29 to 18 (ta also loses `ta-fw2` and `ta-sangraha-s`), bn 21 to 20, te 12 to 11.
6. **Romanised segment tokens.** Counted differently: `token_share.py` tokenizes each segment alone (URLs removed);
   `cap_shards.py` counts the shard tokens that overlap the segment, in context. On the same shards the difference is
   +167 tokens of 57,044 (+0.29%; per language -5 to +93).
7. **Segment share, 0.029% to 0.042%.** Up in hi, kn, mr; down in bn, gu, sa, ta, te. From raw to cleaned (R3 to R4)
   the segment tokens fall most, relative to R3, in sa (7,185 to 433) and mr (6,801 to 3,115).
8. **Highest romanised word share in a document:** 35% (v2, `ind-hi-indiccorp` `62707cd1ddf37b45`) to 58% and 57%
   (the two romanised documents).
9. **Unchanged:** the detector (`detector.py`, `doc_detector.py` from main), its thresholds, the tokenizer (p1536), the
   cap (1%) and the seed (0). `token_share.py` from main reproduces v2 byte for byte on the week-1 packs (with
   `tokenizers` 0.22.2), and `share.py` reproduces `romanised_share_v1.csv` and `romanised_share_by_pack_v1.csv`.
10. **Script.** `token_share.py` reads text packs and needs the `tokenizers` library; `cap_shards.py` reads the token
    shards, decodes them with the standard library (equal to `decode_shard.py` on all 273,114 documents), and adds the
    labels and the cap.

## Rerun on corpus-v1

**Done on 30 Nov:** the corpus-v1 results (10 romanised documents of 1,310,700, 0.0015%, nothing dropped;
code-mixed 3.09% of tokens) are in `romanised_cap_corpus_v1.md`, with `romanised_token_share_v4.csv`,
`codemix_share_v2.csv` and `script_mix_labels_v4.csv`.

One command, from this folder, once TSAI posts the corpus-v1 shards:

```bash
python3 cap_shards.py --shards-dir <corpus-v1 shards folder> --tokenizer <p1536 tokenizer.json> \
    --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
    --thresholds codemix_thresholds_v1.json --out-dir corpus_v1
```

- It reads every `ind-*` train shard under the folder, in any layout, and stops if a shard does not match its manifest.
- Outputs: `romanised_token_share_v3.csv`, `codemix_share_v1.csv` and `script_mix_labels.csv` in `corpus_v1/`. Commit
  the first two as `romanised_token_share_v4.csv` and `codemix_share_v2.csv`, next to these.
- If a language is over 1%, the rows with `cap` = `drop` in `script_mix_labels.csv` are the documents to remove.
- Time: 0.67 s per million tokens on one core here (90.0 s for 135.3M); larger shards scale with tokens (an estimate).
- Needs Python 3 with numpy and pyarrow; no `tokenizers`.

## Limits

- The word list misses romanised words that are not on it (`romanised_policy_v1.md`, Limits), so the romanised counts
  are a lower bound.
- `code_mixed` sees only English in Latin letters. English words written in Indic script are not counted, and English
  names in brackets are.
- `latin_other` holds some English without function words (2 of 8 read).
- Validation shards are not checked: the cap is for the training corpus (policy rule 1).
- The four packs with no shard are measured before cleaning.

## Files

| file | what |
|---|---|
| `cap_shards.py` | labels and cap on the shards (or raw parts); uses `doc_detector.py` and `detector.py` |
| `test_cap_shards.py` | 18 tests: labels, cap, byte map, segment tokens, and `read_shard`'s refusals on tiny synthetic shards (wrong tokenizer, payload sha256, token count, document count, no EOS at a document end, a special id or an id outside the vocab inside a document) (`python3 test_cap_shards.py`) |
| `recall_testset.py` | recall of the document decision on the known D2 documents of `testset_100.csv` |
| `codemix_thresholds_v1.json` | every threshold of the labels and the cap |
| `romanised_token_share_v3.csv` | per language: `token_share.py`'s columns and the cap result |
| `codemix_share_v1.csv` | per pack, per language and all: documents and tokens of each label |
| `script_mix_labels.csv` | every shard document that is not `native`: 6,985 rows (plus a header) of `pack_id`, `doc_id`, `script_mix`, `n_tokens`, `cap`; ids and counts only. sha256 `7699b9fb0f92af306d4eb36c888a580a8ad4184f11ceb4d4d8d09ab2f134f54e`. Written by the command in [What the cap and the labels do](#what-the-cap-and-the-labels-do-per-language); a rerun gives the same bytes |
