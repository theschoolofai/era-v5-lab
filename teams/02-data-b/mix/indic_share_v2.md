# Native Indic share of every batch, v2 (30 Nov 2026): the split file for Team 6

Lab 5, Team 2 task 2: "Rerun `share_split.py` on the real Indic shards. Give Team 6 the per-language split file."
The file is `indic_share_v2.csv`.

**Status: final on corpus v1.** TSAI posted the corpus-v1 shards on 30 Nov (G1, 03:53 UTC: 70 train and 33 validation
shards, p1536). All 21 Indic packs staged for corpus v1 have a train shard (22 shards: `ind-gu-fw2` has two),
`dataset_version: corpus-v1`, lane `indic`. Every downloaded file matched its manifest sha256. The `source` column says
"dataset_version=corpus-v1 shards of the corpus-v1 staged packs (21 of 21 staged packs have a shard)". The interim file
of 29 Nov (sample-v0 shards) is replaced. Its values are in the table below for comparison only.

## TSAI's ruling and what v2 does

TSAI in CAP, 28 Nov 19:07 UTC: "yes, the four translated `sangraha-s` packs count inside the 8 percent Indic share.
Keep the 0.3-point floor for ml and or as you wrote, and recompute the shares with the staged packs of corpus v1 (ta
grows, hi shrinks without `ind-hi-hplt`). Please label `indic_share_v1.csv` as "from the corpus-v1 staged packs" and
keep the sample-v0 numbers in a separate column, so nobody mixes the two."

| Ruling | In v2 |
|---|---|
| sangraha-s counts inside the 8% | The four sangraha-s shards (hi, kn, te, ta) are counted, also shown in `translated_tokens`. |
| 0.3-point floor for ml and or | Every staged language gets 0.3 points. ml and or now have shards, so they also get a proportional part. |
| staged packs of corpus v1 | Only the 21 packs in `staged_corpus_v1_indic.txt` count. Corpus v1 has no `ind-hi-hplt` shard. |
| label the source, keep sample-v0 numbers apart | `source` column; v1's 16 Nov sample-v0 value in `share_of_batch_pct_v1_sample_v0`. |

## The split of the 8%

| lang | packs (train shards) | tokens (of them translated) | share of tokens | **share of every batch, v2** | v2 interim, sample v0 (29 Nov) | v1, sample v0 (16 Nov) |
|---|---|---:|---:|---:|---:|---:|
| hi | fw2, indiccorp, sangraha-s, sangraha-v | 134,542,579 (21,674,856) | 18.87% | **1.24** | 1.62 | 1.97 |
| gu | fw2 (2 shards) | 75,820,794 | 10.63% | **0.83** | 0.93 | 1.05 |
| bn | fw2, sangraha-v | 66,403,173 | 9.31% | **0.77** | 0.89 | 1.01 |
| mr | fw2, sangraha-v | 65,928,044 | 9.24% | **0.76** | 0.87 | 0.98 |
| ml | fw2 | 66,119,701 | 9.27% | **0.76** | 0.30 | 0 |
| or | fw2 | 65,328,447 | 9.16% | **0.76** | 0.30 | 0 |
| kn | fw2, sangraha-s, sangraha-v | 62,471,324 (20,372,492) | 8.76% | **0.74** | 0.88 | 0.75 |
| te | fw2, sangraha-s, sangraha-v | 61,210,549 (16,136,495) | 8.58% | **0.73** | 0.88 | 0.77 |
| ta | fw2, sangraha-s, sangraha-v | 60,675,345 (17,616,014) | 8.51% | **0.73** | 0.48 | 0.51 |
| sa | fw2 | 54,681,523 | 7.67% | **0.68** | 0.85 | 0.95 |
| **all** | 21 packs, 22 shards | **713,181,479** (75,799,857) | 100% | **8.00** | 8.00 | 7.99 |

Rule, as in v1: 0.3 points per language (10 x 0.3 = 3.0), the other 5.0 points in proportion to tokens. Tokens are the
manifests' `token_count` (frozen p1536 tokenizer, EOS included), train shards only. The 2-decimal column adds up to
exactly 8.00 (largest-remainder rounding); the exact values are in `share_of_batch_pct_unrounded`. The interim column is
not in the CSV: the single command writes the CSV from the shards it reads, and adding the interim values would need a
second input. They are the interim file of 29 Nov (#1038), kept in this table only.

## Why the numbers moved

- **ml and or 0.30 to 0.76:** they now have shards (66.1M and 65.3M tokens). They get the floor plus a proportional part
  like the others.
- **ta 0.48 to 0.73:** `ind-ta-fw2` (24,982,426 tokens) and `ind-ta-sangraha-s` (17,616,014) now have shards. TSAI's
  "ta grows" holds (v1: 0.51). The interim estimate of about 0.79 was too high.
- **hi 1.62 to 1.24:** `ind-hi-hplt` is not staged, and the other nine languages are now much closer to Hindi in size.
- **The other seven down 0.10 to 0.17 points (hi 0.38):** ml, or and ta now take 2.25 points between them, up from
  1.08 in the interim file.
- **The languages are close in size.** Nine languages hold 54.7M to 75.8M tokens each, and hi holds 134.5M. So the split
  is close to the floor plus an equal part: 0.68 to 0.83 points, and hi 1.24. The corpus-v1 shards hold 3.38 to 5.12
  times the tokens of the sample-v0 shards of the same pack (e.g. `ind-hi-fw2` 8,988,818 to 40,071,956). The even sizes look like a staging
  plan per language rather than supply (Data B's reading; Gap: TSAI's staging plan for corpus v1 is not published).

## Read before using

- **Romanised cap 1%:** unchanged (`romanised/romanised_policy_v1.md`). On corpus v1 it drops nothing
  (`romanised/romanised_cap_corpus_v1.md`). It is not part of this split.
- **Team 8:** `metrics_logger/composition.py` on main puts `ind-*-sangraha-s` in the `indic_translated` lane, outside
  `indic_share`. Under the ruling, the `indic_share` alarm must count `indic_translated` inside the 8%. The four
  translated packs are 10.6% of the counted tokens (75,799,857 of 713,181,479). That change is Team 8's.
- **The unit:** this file splits by tokens, as v1 does. Design task 1 (`share_unit_v1.md`) proposes bytes and gives the
  token percents that would carry a byte split (`token_pct_for_byte_split`). Team 6 should not switch until TSAI agrees.
- **Validation shards** (21 Indic, 12,860 documents, 7,283,577 tokens) are not counted: the split is for training
  batches.

## Columns of `indic_share_v2.csv`

The first five have v1's names and meaning: `lang`, `packs` (packs whose shard tokens are counted), `native_tokens`
(native-script tokens counted in the 8%, the translated sangraha-s packs included), `share_of_native_tokens`,
`share_of_batch_pct` (percent of every batch; the column adds up to 8.00). New columns at the end: `source`,
`translated_tokens`, `staged_without_shard` (now empty for every language), `share_of_batch_pct_unrounded`,
`share_of_batch_pct_v1_sample_v0` (v1's value of 16 Nov: sample v0, hplt counted, sangraha-s left out, no floor for ml
and or).

## Commands

Run from `teams/02-data-b/mix/` on main. `<corpus-v1 shards>` is the folder with the downloaded corpus-v1 Indic train
shards (the script reads only the manifests). Standard library only. Wall time 0.02 s (`/usr/bin/time -p` real):

```
python3 -I share_split_v2.py --shards-dir <corpus-v1 shards> --staged staged_corpus_v1_indic.txt \
    --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --total 8 --floor 0.3 \
    --compare indic_share_v1.csv --out indic_share_v2.csv
```

Last lines of its output:

```
source: dataset_version=corpus-v1 shards of the corpus-v1 staged packs (21 of 21 staged packs have a shard)
ignored shards: none
tokens counted 713,181,479 (translated 75,799,857); sum of share_of_batch_pct 8.00 (unrounded 8.000000)
```

Checks:

- `python3 -I test_share_split_v2.py`: 6 tests pass, 0.08 s.
- Every downloaded shard file (22 `.bin`, 22 `.idx.npy`, 22 `.docs.parquet`) matched the sha256 in its manifest.
- The 22 train manifests match TSAI's `shards_summary.json` part by part (tokens and documents; every Indic part
  `written`, none truncated).

## Not known yet

- Gap: supply per language and the V5 run size, so the check "share x run size <= 3 reads of the supply" cannot be made
  (`share_unit_v1.md`, floor section).
- Gap: TSAI's staging plan (why the languages are close in size).
