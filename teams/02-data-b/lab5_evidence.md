# Data B, Lab 5: evidence list

TSAI's Lab 5 brief for Team 2 (G2, Sat 28 Nov 2026). Due Wed 2 Dec, 7:00 AM IST; 70% of the work by day 3 (Mon 30 Nov).
The Data B lead keeps this file and updates it as each pull request lands.

**Inputs until corpus v1.** TSAI's sample-v0 p1536 shards of 16 Nov: 18 Indic packs, tokenizer sha256
`e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`. ml, or, `ta-fw2` and `ta-sangraha-s` have no shard.
The corpus-v1 production run started on 29 Nov and stopped at dedup (#986). Every number marked *sample-v0* is rerun
on the corpus-v1 shards when TSAI posts them.

**Status:** *done* = merged on main · *in review* = PR open · *working* = no PR yet · *blocked* = waits for an input.

## Design tasks from TSAI

| # | Task | Owner | PR or file | Command, log or hash | TSAI's check | Status (29 Nov, 23:30 IST) |
|---|---|---|---|---|---|---|
| 0 | Language truth (a to e, d2) | Keshava (`keshavamurali`) (one check: IndicLID, GlotLID v4, stop words). Readers for (c): hi Ritesh (`riteshverma`), bn Sourav (`sourav-dhar`), kn Keshava, te Jeevan (`oddjoker91`) and Shankar, ta Srinivasan (`truesrini`) | bn marker words #1012; the `marker_vote` fix, asked on #872 | first numbers Mon 30 | the confusion tables, the per-pack purity table, the threshold file | working. No reader yet for mr, sa, ne, ml, or |
| 1 | How Indic text enters every batch (unit of the share, floor) | Shankar | #1038: `mix/share_unit_v1.md`, `.csv`, `.py` | `share_unit_v1.py --shards-dir <shards> ...`, 60.2 s; bytes/token hi 8.48, mr 9.42, ta 10.20, sa 6.16 (*sample-v0*) | `mix/indic_share_v1.md` | TSAI approved. Proposes a byte split and a supply-capped floor; TSAI decides |
| 2 | What a word costs | Rajiv (`rjvim`) | #923 | `python word_cost.py --docs 100000 --out out --ke2`, 1,277 s; `ke2_words_v1.csv` sha256 `10313459…5565` | TSAI approved #923 on 29 Nov | TSAI approved. Data B re-review passed at `cecbc656` |
| 3 | Stop waste in the Indic path | Utkarsh (`ut101295`) | | | rows, seconds, tokens/s/core per stage on a 1% sample | working |
| 4 | Two unit types on bits per byte, 2 seeds | Jeevan (`oddjoker91`) | | | bits per byte as in #971 (`metric_v1`), on the same held-out bytes | working |
| 8 | Post-training data (Indic) for Team 10 | hi Riya (`riyaagrahari`), bn Sourav (`sourav-dhar`), te Shankar (`shankarpandala`) and Aj N (`ANkumar-ai`), the rest Shankar | #938, #970 (merged); #1004; RL templates #932 (hi F2, F4); te, ta, kn, mr, gu, ml, or, pa (+ as): #1039 | #1039 CSV: 342 rows with dataset id, revision, count method; `long_docs_v1.py`, 0.11 s: native staged 485 docs 8k–32k, 6.76M tokens | Team 10's `data_request_teams1_2_v1.md` §4 | TSAI approved; fetch and count scripts added (`inventory_v1/`). Human-written SFT 14–28% of 150k–300k; or has none; no human-written math or code reasoning |

## Tasks

| # | Task | Owner | PR or file | Command, log or hash | TSAI's check | Status |
|---|---|---|---|---|---|---|
| 1 | Dataset list and supply check (Indic, code-adjacent) | Shankar | #1037: `supply/supply_v1.md`, `.csv`, `.py` | `supply_v1.py ...`, 1 s; staged Indic 108.4B tokens; 8% of 20T at 3 reads needs 533.3B: 425.0B short; Sanskrit read a 4th time past 18.7B training tokens | Team 1's D1 (#959); TSAI: unique tokens per Indic language; 3 reads (G6, 28 Nov) | TSAI approved |
| 2 | `share_split.py` on the real Indic shards; the split file for Team 6 | Shankar | #1038: `mix/indic_share_v2.csv`, `share_split_v2.py`, 6 tests | `share_split_v2.py ...`, 0.07 s; 127,209,523 tokens counted; sums to 8.00 (*sample-v0*, interim) | TSAI, 28 Nov: translated `sangraha-s` inside the 8%, 0.3-point floor, label "from the corpus-v1 staged packs", sample-v0 numbers in a separate column | TSAI approved; the final file waits for the corpus-v1 shards (same command) |
| 3 | Romanised cap on the full corpus | Shankar | #1041: `romanised/cap_shards.py`, `romanised_token_share_v3.csv`, 10 tests | `cap_shards.py ...`, 87.6 s; 2 of 273,114 docs romanised (kn 0.0311%, bn 0.0011%), 0 dropped (*sample-v0*) | 1% cap (`romanised_policy_v1.md`) | in review |
| 4 | Clean rules, pack_table rows, parquet for new sources | Shankar | #1037: `supply/new_sources_v1.md` | `supply_v1.py` (task 4 columns): no new source for corpus v1; 6 staged packs have no clean rule | TSAI, 22 Nov: the 38 packs are the corpus-v1 sources | TSAI approved. TSAI ruling (#1037): the 6 packs with no clean rule pass corpus-v1 with the universal rules only, marked "not testable"; before corpus-v2 each needs a pack rule or a written reason |
| 5 | ml, or, ta (no shard yet) | Shankar | #1037: `audit/no_shard_check_v1.md`, `.csv`, `.py` | `no_shard_check_v1.py ...`, 19.8 s; 94–99.5% of docs ≥ 90% own script; F1 does not cover the 4 packs; `ind-ta-fw2` gold 218, harm PASS | | TSAI approved. Ruled (#1037): "not testable" for corpus-v1, as above |

## Lead additions

| # | Item | Owner | PR or file | Status |
|---|---|---|---|---|
| 5 | Indic quality score | Sourav (`sourav-dhar`) | | working |
| 6 | Transliteration and code-mixing, per language | Shankar | #1041: `codemix_share_v1.csv`, `codemix_thresholds_v1.json` (also design 0(e)) | in review. Code-mixed 3.43% of tokens (mr 6.16%); no TSAI rule for code-mixed text (Gap) |
| 7 | Indic instruction and reasoning data, 11 languages | Shankar | #1039 (with #938, #970) | in review |

## Pending items named in the brief

| Item | Status |
|---|---|
| Marathi pack #795 | read: `fw2` #818, `sangraha-v` #868; `gate3_indic.md` updated in #1035 (TSAI approved) |
| Indic RL template OKs #781 | hi F1 and F6 signed off (`riteshverma`). hi F2 and F4: #932. te F1 and F6: Shankar writes the text (TSAI rule: written by people only) |

## For Team 4 (KE2)

| Request | PR | Status |
|---|---|---|
| R1, R2, R5 | #923 | TSAI approved |
| R4 names, R6 misspellings | te #978 (Aj N (`ANkumar-ai`)), bn #969 (Sourav (`sourav-dhar`)), hi, sa and mr #1013 (Rajiv (`rjvim`)), ta Srinivasan (`truesrini`) | Data B reviews posted 29 Nov on #978, #969, #1013 (changes requested). mr has no Marathi reader yet: TSAI says not for training or scoring until one reads it |
