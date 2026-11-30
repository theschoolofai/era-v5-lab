# Indic and code-adjacent supply, v1 (Lab 5, Team 2 task 1)

Lab 5 brief, Team 2 task 1: "Same dataset list and supply check as Team 1, for Indic and code-adjacent parts."
TSAI in G1, 29 Nov: there is no fixed mix yet; the one fixed number is the Indic share, 8% of every batch, with the
translated sangraha-s packs inside the 8%; give unique tokens per Indic language.

Definitions are Team 1's (PR #959, head `43854e4`, open): **unique tokens** = the tokens of a source, counted once,
before repeats; Stage 1 = **20T** tokens. #959 does no hash dedup. Here an exact dedup of each sample document's token
sequence is added as a check. **Reads: 3 per source in pre-training (TSAI, G6 28 Nov)**: "'3 repeats' means the data is
read 3 times in total"; the brief: "up to 3 repeats per source in pre-training, up to 4 epochs per dataset". #959 uses 4.

## In short

- **25 packs**: 22 Indic and 3 code-adjacent, all in the 38. **24 are staged for corpus v1**; `ind-hi-hplt` is not
  (TSAI, G1 24 Nov, `staged_packs_33.json`). **No new source** (see `new_sources_v1.md`).
- **Sample v0** (p1536): Indic staged 328,327 docs, 165.1M tokens; code-adjacent 126,097 docs, 104.7M tokens.
  Exact dedup finds 4 repeated documents (1,338 tokens, all in `ind-sa-fw2`) and none across packs.
- **Full source** (#959's counts): Indic staged **108.4B** tokens (85.3B native, 23.1B translated). 8% of 20T at
  3 reads (TSAI, G6 28 Nov) needs 533.3B unique, so Indic is **425.0B short**; the staged supply carries 1.63% of 20T.
- **Per language, at the v2 split (`indic_share_v2.csv`, #1038), Sanskrit runs out first**: its 0.85% of every batch
  needs 8.5M tokens per 1B, and FineWeb-2 Sanskrit holds 59M. Past **20.9B training tokens** Sanskrit is read a 4th
  time. Gujarati is next (504B), then Odia at the floor (597B). Every language is short for 20T. (At the v1 split,
  before the 28 Nov ruling: Sanskrit 18.7B, Gujarati 446B, Odia 597B.)
- **Code-adjacent**: 11.0B tokens, at most 0.16% of 20T at 3 reads (#959: 0.22% at 4 reads).

## 1. Dataset list (one row per pack)

Licence: `pack_table.json` on main (Team 10's Stage 0 licence table). Staged: `staged_packs_33.json`. Sample: TSAI's
16 Nov p1536 shards; where there is none, Team 1's 19 Nov rehearsal (`shards.log`, same 86 raw parts; for ml, or,
ta-fw2, ta-sangraha-s the text had no pack rule applied). Sample tokens include one EOS per document.
Full source: #959's `dataset_list.csv`, "Gap" if absent.

| Pack | Source | Licence | Lang | Kind | Staged v1 | TSAI shard | Sample docs | Sample tokens | Full source (B) |
|---|---|---|---|---|---|---|---:|---:|---:|
| cadj-commits | bigcode/commitpackft | MIT (per file) | code | code-adj. | yes | no | 69,524 | 31,256,675 | 0.35 |
| cadj-notebooks | HuggingFaceTB/issues-kaggle-notebooks | Apache-2.0 | code | code-adj. | yes | no | 15,482 | 37,130,664 | 1.40 |
| cadj-stackexchange | bigcode/starcoder2data-extras | CC-BY-SA-4.0 | en | code-adj. | yes | no | 41,091 | 36,295,685 | 9.22 |
| ind-bn-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | bn | native | yes | yes | 10,704 | 7,127,920 | 10.99 |
| ind-bn-sangraha-v | ai4bharat/sangraha | CC-BY-4.0 | bn | native | yes | yes | 10,112 | 8,014,810 | 9.43 |
| ind-gu-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | gu | native | yes | yes | 22,689 | 16,066,252 | 1.56 |
| ind-hi-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | hi | native | yes | yes | 13,773 | 8,988,818 | 15.21 |
| ind-hi-hplt | HPLT 3.0 | CC0 packaging / web terms | hi | native | **no** | yes | 8,386 | 8,090,716 | 35.69 |
| ind-hi-indiccorp | ai4bharat/IndicCorpV2 | CC-BY-4.0 | hi | native | yes | yes | 109,668 | 9,343,359 | 9.15 |
| ind-hi-sangraha-s | ai4bharat/sangraha | CC-BY-4.0 | hi | translated | yes | yes | 7,467 | 5,988,971 | 5.73 |
| ind-hi-sangraha-v | ai4bharat/sangraha | CC-BY-4.0 | hi | native | yes | yes | 14,483 | 9,254,413 | 11.13 |
| ind-kn-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | kn | native | yes | yes | 7,735 | 4,737,714 | 1.45 |
| ind-kn-sangraha-s | ai4bharat/sangraha | CC-BY-4.0 | kn | translated | yes | yes | 5,185 | 5,217,346 | 5.85 |
| ind-kn-sangraha-v | ai4bharat/sangraha | CC-BY-4.0 | kn | native | yes | yes | 8,354 | 4,761,130 | 2.10 |
| ind-ml-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | ml | native | yes | no | 18,822 | 13,560,007 | 2.38 |
| ind-mr-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | mr | native | yes | yes | 11,250 | 7,146,419 | 2.59 |
| ind-mr-sangraha-v | ai4bharat/sangraha | CC-BY-4.0 | mr | native | yes | yes | 12,164 | 7,259,040 | 3.51 |
| ind-or-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | or | native | yes | no | 33,683 | 15,326,730 | 0.60 |
| ind-sa-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | sa | native | yes | yes | 5,667 | 13,940,676 | 0.06 |
| ind-ta-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | ta | native | yes | no | 6,760 | 4,369,657 | 3.83 |
| ind-ta-sangraha-s | ai4bharat/sangraha | CC-BY-4.0 | ta | translated | yes | no | 4,334 | 4,658,285 | 5.60 |
| ind-ta-sangraha-v | ai4bharat/sangraha | CC-BY-4.0 | ta | native | yes | yes | 6,795 | 4,497,005 | 5.13 |
| ind-te-fw2 | HuggingFaceFW/fineweb-2 | ODC-By 1.0 | te | native | yes | yes | 5,670 | 4,758,086 | 1.75 |
| ind-te-sangraha-s | ai4bharat/sangraha | CC-BY-4.0 | te | translated | yes | yes | 4,419 | 4,781,160 | 5.94 |
| ind-te-sangraha-v | ai4bharat/sangraha | CC-BY-4.0 | te | native | yes | yes | 8,593 | 5,326,404 | 4.40 |

Hub paths, revisions, access and fallbacks of the same 25 sources are in #959's `dataset_list.csv`; they are not
repeated here. Exact-dedup columns, per-pack licence text and all counts are in `supply_v1.csv`.

## 2. Supply per language (staged packs; translated = sangraha-s)

| Lang | Staged packs | Sample tokens, native | Sample tokens, all | Full source native, all 38 (B) | Full native, staged (B) | Full all, staged (B) |
|---|---|---:|---:|---:|---:|---:|
| hi | fw2, indiccorp, sangraha-v, sangraha-s | 27,586,590 | 33,575,561 | 71.18 | 35.48 | 41.22 |
| bn | fw2, sangraha-v | 15,142,730 | 15,142,730 | 20.42 | 20.42 | 20.42 |
| ta | fw2, sangraha-v, sangraha-s | 8,866,662 | 13,524,947 | 8.96 | 8.96 | 14.56 |
| te | fw2, sangraha-v, sangraha-s | 10,084,490 | 14,865,650 | 6.15 | 6.15 | 12.08 |
| kn | fw2, sangraha-v, sangraha-s | 9,498,844 | 14,716,190 | 3.56 | 3.56 | 9.40 |
| mr | fw2, sangraha-v | 14,405,459 | 14,405,459 | 6.10 | 6.10 | 6.10 |
| ml | fw2 | 13,560,007 | 13,560,007 | 2.38 | 2.38 | 2.38 |
| gu | fw2 | 16,066,252 | 16,066,252 | 1.56 | 1.56 | 1.56 |
| or | fw2 | 15,326,730 | 15,326,730 | 0.60 | 0.60 | 0.60 |
| sa | fw2 | 13,940,676 | 13,940,676 | 0.06 | 0.06 | 0.06 |
| **all** | 21 Indic packs | | **165,124,202** | 121.0 (incl. hplt) | **85.3** | **108.4** |

## 3. The 8% at the v2 split, per 1B training tokens, against supply

Share: `mix/indic_share_v2.csv` (#1038, on main), which applies TSAI's ruling of 28 Nov: the translated sangraha-s packs
count inside the 8%, ml and or get the 0.3-point floor, and only the corpus-v1 staged packs count. v2 is interim (from
the sample-v0 shards; `ta` counts only `ind-ta-sangraha-v`). Reads: 3 (TSAI, G6 28 Nov). "Max run" = 3 x full staged
supply / share: the longest run before that language is read a 4th time. "20T needs" = share x 20T / 3.

**The rows add up to 8.00 with v2**, because the floor is inside the split. The first version of this file used v1's
split and gave ml and or the floor on top of it; those rows summed to 8.59, not 8, so they were not additive.

| Lang | Share % (indic_share_v2, #1038) | Needs per 1B (M) | Unique per 1B at 3 reads (M) | Sample covers, 1 read (B) | Max run at 3 reads, native (B) | Max run at 3 reads, all staged (B) | 20T needs unique, 3 reads (B) | Short, all staged (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hi | 1.62 | 16.2 | 5.40 | 2.07 | 6,571 | 7,633 | 108.0 | 66.8 |
| gu | 0.93 | 9.3 | 3.10 | 1.73 | **504** | **504** | 62.0 | 60.4 |
| bn | 0.89 | 8.9 | 2.97 | 1.70 | 6,884 | 6,884 | 59.3 | 38.9 |
| kn | 0.88 | 8.8 | 2.93 | 1.67 | 1,213 | 3,205 | 58.7 | 49.3 |
| te | 0.88 | 8.8 | 2.93 | 1.69 | 2,096 | 4,119 | 58.7 | 46.6 |
| mr | 0.87 | 8.7 | 2.90 | 1.66 | 2,104 | 2,104 | 58.0 | 51.9 |
| sa | 0.85 | 8.5 | 2.83 | 1.64 | **20.9** | **20.9** | 56.7 | 56.6 |
| ta | 0.48 | 4.8 | 1.60 | 2.82 | 5,600 | 9,098 | 32.0 | 17.4 |
| or | 0.30 | 3.0 | 1.00 | 5.11 | **597** | **597** | 20.0 | 19.4 |
| ml | 0.30 | 3.0 | 1.00 | 4.52 | 2,376 | 2,376 | 20.0 | 17.6 |
| **all** | 8.00 | 80 | 26.7 | | | | **533.3** | **425.0** |

What it says:
1. **The split is set by sample tokens, not by supply** (v1 and v2 alike; `indic_share_v2.md` says so too). TSAI drew
   sample v0 at about 2.3% of bytes per language (1.5% Sanskrit, 7% Hindi; `sample_manifest.json`), so the split gives
   Sanskrit and Gujarati close to 1% each, while their full sources are the two smallest. *(Data B's reading.)*
2. **Sanskrit limits any run longer than 20.9B tokens** at the v2 split and 3 reads. Gujarati limits it at 504B, Odia
   (at the floor) at 597B. At the v1 split, before the 28 Nov ruling, the three were 18.7B, 446B and 597B.
3. **At 20T every language is short**, even before Sanskrit: the smallest gap is Tamil, 17.4B with translated text.
4. Translated text helps only te, kn, ta and hi (23.1B in all).

Fixes inside the rule *(Data B's proposals; TSAI decides)*: (a) add a source for the short languages: Sangraha verified
gu 3,648M, ml 2,731M, sa 1,329M, or 1,177M tokens (card counts, not p1536; `indic_sources_v1.md` E3), FinePDFs and
IndicCorp v2 (E4, E1). These are new sources: TSAI ruled the 38 packs are the corpus-v1 universe (22 Nov,
`approved_inputs.json`), so each needs a ruling first. (b) a per-language cap at 3 reads in the next split, with the
rest of the 8% moved to languages with supply. Cost of (b): the language falls under its share once the run is longer
than its "max run". (c) a smaller Indic share: fixed by TSAI, so not ours.

## 4. Where Team 2 differs from #959

| Item | #959 | Team 2 | Why |
|---|---|---|---|
| `ind-hi-hplt` | counted: Hindi 71.2B native, Indic 144.1B | not counted in staged totals: Hindi 35.5B, Indic **108.4B** | not staged for corpus v1 (TSAI, G1 24 Nov) |
| Reads per source | 4 | **3** | TSAI, G6 28 Nov: "'3 repeats' means the data is read 3 times in total" |
| Indic gap at 20T | 256B at 4 reads, with hplt | **425.0B at 3 reads, without hplt** | 3 reads needs 533.3B unique, not 400B; supply 108.4B, not 144.1B. Run with `--repeats 4`, the script gives #959's 255.9B (all 38) and 291.6B (staged) |
| 8% check | Indic total only | per language at the v2 split (#1038) | the binding limit is per language (Sanskrit, 20.9B at 3 reads) |
| Sample-v0 tokens | not given | measured p1536, per pack | from the shards |
| Full-source counts | measured from Hub metadata | **taken from #959 unchanged** | not re-measured; one spot check: FineWeb-2 `san_Deva/train` is one file of 88,005,869 bytes on the Hub API (#959: 89,616,714 stored, train and test) |

#959 uses 4, the epoch count. TSAI caps epochs at 4 per dataset over pre-training and mid-training together, while the
per-source cap for pre-training is 3 reads (brief, Team 1 task 1; TSAI, G6 28 Nov).

## 5. How the numbers were made

```
cd teams/02-data-b/supply
ARROW_DEFAULT_MEMORY_POOL=system python3 -I -B supply_v1.py --repo ../../.. --shards <TSAI 16 Nov p1536 shards> \
    --share ../mix/indic_share_v2.csv --full <#959 dataset_list.csv @43854e4> --raw <sample-v0 root> --out supply_v1.csv
```
`--repeats` is left at its default, 3. Run 30 Nov 2026 on main `a485a151` (#1038 merged), numpy 2.4.4, wall time 3 s
(`--raw` only adds the task 4 columns; the pack rows are the same as on main `4464cddb`). Last lines:
```
split indic_share_v2.csv: sum of the file's shares 8.00; sum of the shares used 8.00 (floor used for: none)
total indic all 38: sample docs 336,713, sample tokens 173,214,918, full source 144.1B, at most 2.16% of 20T at 3 reads; 8% of 20T at 3 reads needs 533.3B unique, short 389.3B
total indic staged: sample docs 328,327, sample tokens 165,124,202, full source 108.4B, at most 1.63% of 20T at 3 reads; 8% of 20T at 3 reads needs 533.3B unique, short 425.0B
total indic staged native: sample docs 306,922, sample tokens 144,478,440, full source 85.3B, at most 1.28% of 20T at 3 reads; 8% of 20T at 3 reads needs 533.3B unique, short 448.1B
total code-adjacent: sample docs 126,097, sample tokens 104,683,024, full source 11.0B, at most 0.16% of 20T at 3 reads
cross-pack exact duplicates over the 18 TSAI shards: 0 documents; wrote supply_v1.csv
```
Comparison with #959: the same command with `--repeats 4` (wall time 1 s, output not committed) prints
`total indic all 38: ... at most 2.88% of 20T at 4 reads; 8% of 20T at 4 reads needs 400.0B unique, short 255.9B`.
Comparison with v1's split: the same command with `--share ../mix/indic_share_v1.csv` (wall time under 1 s, output not
committed) prints `split indic_share_v1.csv: sum of the file's shares 7.99; sum of the shares used 8.59 (floor used for: ml, or)`.
The script checks each shard against its manifest (header, token and document counts, EOS at the end of every document)
before counting. The 18 TSAI shard counts equal `indic_share_v1.csv` (native packs) and #523's audit.

## 6. Gaps

- **Corpus-v1 token counts**: TSAI's production run stopped at dedup (#986); no corpus-v1 shard exists. Every
  "full source" number is #959's estimate from Hub metadata (text bytes / G3 bytes per token), an upper bound because
  fw2, Sangraha and IndicCorp can overlap.
- **Run length**: not decided. The 20T column uses Team 1's Stage 1 budget from the brief.
- **The split is interim**: `indic_share_v2.csv` comes from the sample-v0 shards and counts no tokens for ml, or,
  `ind-ta-fw2` and `ind-ta-sangraha-s` (no shard yet). It is rerun on the corpus-v1 shards (#1038), and section 3 with it.
- Sample-v0 tokens of ml, or, ta-fw2 and ta-sangraha-s had no pack rule applied (see `../audit/no_shard_check_v1.md`).
