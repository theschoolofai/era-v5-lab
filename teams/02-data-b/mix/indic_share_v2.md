# Native Indic share of every batch, v2 (29 Nov 2026): the split file for Team 6

Lab 5, Team 2 task 2: "Rerun `share_split.py` on the real Indic shards. Give Team 6 the per-language split file."
The file is `indic_share_v2.csv`.

**Status: interim.** The corpus-v1 shards do not exist yet (TSAI's corpus-v1 run stopped at dedup, #986). These
numbers come from TSAI's sample-v0 shards of 16 Nov (the 18 shards v1 used), counting only the 21 packs staged for
corpus v1. When the corpus-v1 shards land, the command at the end rewrites the file. The `source` column says which
shards a row comes from.

## TSAI's ruling and what v2 does

TSAI in CAP, 28 Nov 19:07 UTC: "yes, the four translated `sangraha-s` packs count inside the 8 percent Indic share.
Keep the 0.3-point floor for ml and or as you wrote, and recompute the shares with the staged packs of corpus v1 (ta
grows, hi shrinks without `ind-hi-hplt`). Please label `indic_share_v1.csv` as "from the corpus-v1 staged packs" and
keep the sample-v0 numbers in a separate column, so nobody mixes the two."

| Ruling | In v2 |
|---|---|
| sangraha-s counts inside the 8% | hi, kn and te sangraha-s shards are counted (also shown in `translated_tokens`). `ind-ta-sangraha-s` is staged but has no shard. |
| 0.3-point floor for ml and or | Every language with a staged pack gets 0.3 points, also with no shard yet. ml and or get the floor only. |
| staged packs of corpus v1 | Only the 21 packs in `staged_corpus_v1_indic.txt` count. The `ind-hi-hplt` shard is ignored (not staged). |
| label the source, keep sample-v0 numbers apart | `source` column; v1's 16 Nov value in `share_of_batch_pct_v1_sample_v0`. |

## The split of the 8%

| lang | packs counted | tokens (of them translated) | share of tokens | **share of every batch, v2** | v1, 16 Nov | staged, no shard yet |
|---|---|---:|---:|---:|---:|---|
| hi | fw2, indiccorp, sangraha-s, sangraha-v | 33,575,561 (5,988,971) | 26.39% | **1.62** | 1.97 | |
| gu | fw2 | 16,066,252 | 12.63% | **0.93** | 1.05 | |
| bn | fw2, sangraha-v | 15,142,730 | 11.90% | **0.89** | 1.01 | |
| te | fw2, sangraha-s, sangraha-v | 14,865,650 (4,781,160) | 11.69% | **0.88** | 0.77 | |
| kn | fw2, sangraha-s, sangraha-v | 14,716,190 (5,217,346) | 11.57% | **0.88** | 0.75 | |
| mr | fw2, sangraha-v | 14,405,459 | 11.32% | **0.87** | 0.98 | |
| sa | fw2 | 13,940,676 | 10.96% | **0.85** | 0.95 | |
| ta | sangraha-v | 4,497,005 | 3.54% | **0.48** | 0.51 | ind-ta-fw2, ind-ta-sangraha-s |
| ml | none | 0 | 0 | **0.30** | 0 | ind-ml-fw2 |
| or | none | 0 | 0 | **0.30** | 0 | ind-or-fw2 |
| **all** | 17 of 21 staged packs | **127,209,523** (15,987,477) | 100% | **8.00** | 7.99 | |

Rule, as in v1: 0.3 points per language (10 x 0.3 = 3.0), the other 5.0 points in proportion to tokens. Tokens are the
manifests' `token_count` (frozen p1536 tokenizer, EOS included). The 2-decimal column now adds up to exactly 8.00
(largest-remainder rounding); the exact values are in `share_of_batch_pct_unrounded`.

## Why the numbers moved from v1

- **hi 1.97 to 1.62:** `ind-hi-hplt` (8,090,716 tokens) is not staged, and `ind-hi-sangraha-s` (5,988,971) now counts.
- **kn 0.75 to 0.88, te 0.77 to 0.88:** their sangraha-s shards now count (kn 5,217,346, te 4,781,160 tokens).
- **ml and or 0 to 0.30:** the floor (TSAI). It takes 0.6 points, so the proportional pool falls from 5.6 to 5.0 points
  and every other language loses a little.
- **ta 0.51 to 0.48:** TSAI expects ta to grow. It does not grow here, because two of its three staged packs
  (`ind-ta-fw2`, `ind-ta-sangraha-s`) have no shard yet. Data B's estimate, not a measurement: if they give as many tokens per
  raw sample byte as `ind-ta-sangraha-v`, ta has about 13.5M tokens and about 0.79 points (and hi about 1.53).

## Languages and packs with no shard

- **ml, or:** 0.30 each (the floor only) until their shards exist. In the sample, `ind-ml-fw2` and `ind-or-fw2` each hold
  about 137.5 MB of raw train text, as much as `ind-gu-fw2` (137.4 MB, which became 16.1M tokens and 0.93 points). So both are expected to land well above
  the floor on the rerun, and the others to go down (Data B's inference from `sample_manifest.json`).
- **ta:** counted from `ind-ta-sangraha-v` only (floor plus its proportional part). The other two packs are listed in
  `staged_without_shard`.

## Read before using

- **The proportional part follows the sample, not supply.** Sample v0 gives each language a fixed byte quota (hi 7%,
  sa 1.5%, the eight others about 2.3% each of the 6 GB sample: `tok-sample-v0/README.md`, `sample_manifest.json`),
  shared equally among that language's packs. So these shares mostly restate TSAI's sampling plan after cleaning and
  tokenization. #986 says the corpus-v1 run reads the staged sample-v0 parts; if so, corpus v1 will show the same
  pattern (Data B's reading of #986).
- **Romanised cap 1%:** unchanged (`romanised/romanised_policy_v1.md`). It is applied on the full corpus by
  `romanised/token_share.py` (task 3). It is not part of this split.
- **Team 8:** `metrics_logger/composition.py` on main puts `ind-*-sangraha-s` in the `indic_translated` lane, outside
  `indic_share`. Under the ruling, the `indic_share` alarm must count `indic_translated` inside the 8%. That change is
  Team 8's.
- **The unit:** this file still splits by tokens, as v1 does. TSAI asked for a recompute, not a new method. Design
  task 1 (`share_unit_v1.md`) proposes bytes and gives the token percents that would carry a byte split
  (`token_pct_for_byte_split`). Team 6 should not switch until TSAI agrees.

## Columns of `indic_share_v2.csv`

The first five have v1's names and meaning: `lang`, `packs` (packs whose shard tokens are counted; `no shard` if none),
`native_tokens` (native-script tokens counted in the 8%, now including the translated sangraha-s packs),
`share_of_native_tokens`, `share_of_batch_pct` (percent of every batch; the column adds up to 8.00).
New columns, at the end: `source`, `translated_tokens`, `staged_without_shard`, `share_of_batch_pct_unrounded`,
`share_of_batch_pct_v1_sample_v0` (v1's value of 16 Nov: sample v0, hplt counted, sangraha-s left out, no floor for ml
and or).

## Commands

Run from `teams/02-data-b/mix/`. `<shards>` is the folder with the shard files (searched recursively). Standard library only.

This run, sample-v0 shards (0.06 s wall time, `/usr/bin/time -p` real):

```
python3 -I share_split_v2.py --shards-dir <shards> --staged staged_corpus_v1_indic.txt \
    --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --total 8 --floor 0.3 \
    --compare indic_share_v1.csv --out indic_share_v2.csv
```

Last lines of its output:

```
source: dataset_version=sample shards of the corpus-v1 staged packs (17 of 21 staged packs have a shard); interim: rerun on the corpus-v1 shards
ignored shards: ind-hi-hplt-train-000000 (not staged)
tokens counted 127,209,523 (translated 15,987,477); sum of share_of_batch_pct 8.00 (unrounded 8.000000)
```

**Rerun on the corpus-v1 shards: the same single command**, with `--shards-dir` set to the corpus-v1 shard folder. The
script reads only the manifests, stops if one names another tokenizer, counts only `train` shards of staged packs, and
writes the new `source` into every row. If the corpus-v1 shards use another tokenizer, change `--tokenizer-sha256`.

Checks:

- `python3 -I test_share_split_v2.py`: 6 tests pass (floor for a language with no shard, the 8.00 sum after rounding,
  staged packs only, translated packs counted, wrong tokenizer stops the run), 0.08 s.
- v1 reproduced: main's `share_split.py` on the same 18 manifests gives a file byte-identical to `indic_share_v1.csv`
  (`cmp`), so the change from v1 to v2 comes only from the ruling, not from the data.

## Not known yet

- Gap: corpus-v1 shards; the tokens of ml, or, `ind-ta-fw2` and `ind-ta-sangraha-s`.
- Gap: supply per language and the V5 run size, so the check "share x run size <= 3 reads of the supply" cannot be made
  (`share_unit_v1.md`, floor section).
