# Per-source caps for the first 1T tokens (TSAI closure item 2, 4 Dec)

TSAI's closure list for 02 Data B (G2, Fri 4 Dec 19:20 IST), item 2: "Per-source caps for the first 1T tokens, added
to the source list for every lane (tokens or bytes per source). Due Sat 09:00 IST."

`source_list_v1_caps_1t.csv` has one row per row of `source_list_v1.csv` (79), in the same order, keyed by
`pack_id`. It gives each source's cap in tokens (`cap_tokens_b`) and the bytes to read (`stored_gb_to_read`), with
`unique_tokens_to_shard_b`, `reads_in_first_1t` and `shortfall_tokens_b`. It is a separate file because
`source_list_v1.csv` is written by `source_list_v1.py` from the Hub; the caps come from a different input.

```
python -I teams/02-data-b/supply/caps_1t_v1.py         # writes the CSV, prints the tables below
python -I -m pytest teams/02-data-b/supply/test_caps_1t_v1.py -q -p no:cacheprovider   # 11 passed
```

## Lane shares of the first 1T

| Lane | Share | Where it comes from |
|---|---:|---|
| indic | 8.00 | Decided: native Indic is 8% of every batch (Lab 5 brief, 28 Nov). Per language by `mix/indic_share_v2.csv` (#1094). |
| code (code-adjacent inside it) | 50.00 | TSAI in G2, 4 Dec 11:16 IST: "The Stage 1 plan needs code as half of the first data". TSAI's "code is only 137 GB" counts the 3 code-adjacent packs, so they are in this group. |
| english | 26.65 | **Gap: placeholder.** |
| math | 11.77 | **Gap: placeholder.** |
| science | 3.58 | **Gap: placeholder.** |

**Gap.** TSAI's lane weights for the other 92% come with the 5 Dec decisions (G6, 28 Nov). Until then, the 42% left is
split in the ratio of Team 1's D6 proxy mix W1 (#1046: english 33.5, math 14.8, science 4.5), which is not a TSAI
decision. When the weights come, change `lane_shares_1t_v1.csv` and rerun; nothing else changes.

## Rules

1. **Group.** An Indic source belongs to its language; the language gets its `indic_share_v2.csv` share of the 8%.
   Code-adjacent belongs to code. Every other lane is one group.
2. **Demand.** Inside a group, a queued source gets the group's tokens times its share of the group's supply, so every
   source in a group is read the same number of times.
3. **Cap = min(demand, 3 x supply).** TSAI to G6, 28 Nov: "3 repeats" means read 3 times in total. What the cap cuts
   off is the shortfall. It is reported, not moved to another source.
4. **Unique tokens to shard = min(cap, supply).** Stored GB = those tokens / the row's tokens per stored GB.
5. **Not queued (cap 0):** the 29 rows that #1223 proposes or holds. TSAI has not approved their download.
6. **Supply (p1536 tokens)**, first rule that applies:
   - (a) Team 1's `dataset_list.csv`, `tokens_p1536`: the 38 packs.
   - (b) Team 1's `new_sources_preliminary.csv` rows of the same hub_id, at their tokens per stored GB: opc-annealing, Nemotron-CC-Math (rate of `3;4plus` applied to the row's 260 GB with `4plus_MIND`), open-web-math, smollm cosmopedia-v2, peS2o.
   - (c) The card's count when the row has no size: Nemotron-CC 4.4T and synth 1.9T. These are not p1536.
   - (d) **Estimate:** the group's tokens per stored GB over the (a) and (b) rows. This covers stack-v3, swallow-code-v2, Nemotron-CC-Code, Nemotron-Pretraining-Code-v2, Ling-Coder (code 0.622 B/GB), swallow-math-v2 (math 0.355) and finephrase (English 0.434). Each is marked in `supply_basis`.

## Result

| Lane (group) | Share of first 1T | Status | Demand (B) | Cap (B) | Shortfall (B) | Supply (B) | Unique to shard (B) | Stored GB to read | Queued sources |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| indic | 8.00% | decided | 80.0 | 63.5 | 16.5 | 144.1 | 52.8 | 156.6 | 22 |
| code | 50.00% | TSAI (G2 4 Dec 11:16 IST) | 500.0 | 500.0 | 0.0 | 3,813.8 | 500.0 | 804.5 | 15 |
| english | 26.65% | placeholder (Gap) | 266.5 | 266.5 | 0.0 | 13,776.7 | 266.5 | 333.2 | 6 |
| math | 11.77% | placeholder (Gap) | 117.7 | 117.7 | 0.0 | 461.7 | 117.7 | 331.8 | 5 |
| science | 3.58% | placeholder (Gap) | 35.8 | 35.8 | 0.0 | 1,269.2 | 35.8 | 72.5 | 2 |
| **all** | 100.00% | | 1,000.0 | **983.5** | 16.5 | 19,465.4 | 972.8 | 1,698.6 | 50 (+29 not queued) |

- Code, English, math and science fit with room to spare: code reads 13.1% of each source, English 1.9%, math 25.5% and science 2.8%.
- English "Stored GB" leaves out Nemotron-CC (122 B of the cap), whose size was not read.

| Indic language | Share | Demand (B) | Supply (B) | Reads needed | Cap (B) | Shortfall (B) |
|---|---:|---:|---:|---:|---:|---:|
| hi | 1.24% | 12.40 | 76.91 | 0.16 | 12.40 | 0.00 |
| gu | 0.83% | 8.30 | 1.56 | 5.31 | 4.69 | 3.61 |
| bn | 0.77% | 7.70 | 20.42 | 0.38 | 7.70 | 0.00 |
| mr | 0.76% | 7.60 | 6.10 | 1.25 | 7.60 | 0.00 |
| ml | 0.76% | 7.60 | 2.38 | 3.20 | 7.13 | 0.47 |
| or | 0.76% | 7.60 | 0.60 | 12.73 | 1.79 | 5.81 |
| kn | 0.74% | 7.40 | 9.40 | 0.79 | 7.40 | 0.00 |
| te | 0.73% | 7.30 | 12.08 | 0.60 | 7.30 | 0.00 |
| ta | 0.73% | 7.30 | 14.56 | 0.50 | 7.30 | 0.00 |
| sa | 0.68% | 6.80 | 0.06 | 115.25 | 0.18 | 6.62 |

**Indic falls 16.5B short of 8% in the first 1T.** gu, ml, or and sa need more than 3 reads, which is the same gap as
Team 1's `unique_tokens.md` §4b. If all four are read 3 times inside the first 1T, nothing is left of them for the rest
of Stage 1, because the 3 reads cover all of pre-training. TSAI decides which of these to use:
- allow more reads for these four languages;
- move the 16.5B to languages with room inside the 8% (hi 0.16 reads, bn 0.38, ta 0.50, te 0.60, kn 0.79);
- lower their shares.

This file applies none of them.

## Read before using

- **Overlap.** The English supply counts Common Crawl text more than once (dclm, fineweb-edu and Nemotron-CC real).
  Team 1 counts only dclm. With 1.9% of each source read, this does not move a cap. The global dedup drop list removes
  repeated documents.
- **tsai-only rows** (gated code, the NVIDIA rows, dclm, Nemotron-CC) have caps like the others. TSAI's worker reads them.
- **The estimates (d)** are rates, not counts. A measured p1536 count for those rows replaces them in `supply` (rule (a) or (b)).

| Input | File | sha256 |
|---|---|---|
| source list | `teams/02-data-b/supply/source_list_v1.csv` | `2e0af747658032abae6362bfe892fb459783176a75360677e727f7a568bd37bb` |
| lane shares | `teams/02-data-b/supply/lane_shares_1t_v1.csv` | `d2d75469e599567d79ef864a58602ad21b805f77c3167f36c68344b53e42a0ca` |
| Indic split | `teams/02-data-b/mix/indic_share_v2.csv` | `1e1ecc1637a75a8191dc8a1817af0b8f717c0a5db8b59d3b188e0bf3477fa504` |
| Team 1 dataset list | `teams/01-data-a/supply/dataset_list.csv` | `f07e101da34152c17e6c548ffd8e43b04d4d7bf051b2d1d8f439b269811023d5` |
| Team 1 new sources | `teams/01-data-a/supply/new_sources_preliminary.csv` | `effbcf6f8442b2ac10efd1eaca41d6a3e938e442299b1851ce6c9b5451f6863f` |
