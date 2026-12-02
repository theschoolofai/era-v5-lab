# Stop waste in the Indic path (Lab 5, design task 3)

TSAI's brief (G2, 28 Nov): "Dedup by hash before cleaning, clean once, count romanised text once, and measure rows,
seconds and tokens per second per core for each stage on a 1% sample."

Input: TSAI's corpus-v1 Indic train shards (22 shards, 21 staged packs, 1,310,700 documents, 713,181,479 tokens with
EOS; p1536 `e6b93a93…`), every file checked against its manifest. The cleaner is Data A's production cleaner,
`teams/01-data-a/spec_v1_1/clean.py`, sha256 `b9e78f73…`: the one `pipeline/clean.json` pins and corpus v1 ran with.
The romanised count is `romanised/cap_shards.classify` with `codemix_thresholds_v1.json` (`485044ff…`), as in #1041.

## Answer

1. **Dedup by hash before cleaning.** Data A's `run_pipeline.py` runs clean, then overlap, then dedup, so every copy is
   cleaned before it leaves. An exact hash is cheap next to the cleaner: 137M tokens per second per core against
   1.61M, so a hash stage before clean pays for itself once **1.18%** of the input tokens are exact copies (1.61 /
   137), before counting the overlap, MinHash and F2 work the copies also cost. Corpus v1 is below that line:
   - In the Indic shards there is nothing left to find: **0 exact copies** in all 1,310,700 documents, within a pack
     or across packs, because Data A's dedup (H1) removed them.
   - Before that dedup, Data A's corpus-v1 run had 12,085 extra exact copies in 4,102,241 cleaned documents (**0.29%**),
     and 0.05% outside `cadj-commits` (`teams/01-data-a/pipeline/passes_design_v1.md` §6, #1083). These are documents
     counted after the cleaner; copies among the 106,189 documents the cleaner drops are not in them.

   So on corpus v1 the clean-stage saving would not pay for a hash of every document. It pays for a source with more
   than 1.18% exact copies by tokens: `cadj-commits` lost 3.1% of its documents to H1, but it is not Indic, and the
   Indic clean rate does not apply to it. Data A's `text_hash` (#898) cannot simply move before clean: it is the
   sha256 of the cleaned, normalised dedup key, and the clean job writes it. A stage before clean needs a new hash of
   the raw text. TSAI ruled on #898 that the combined exact-hash and MinHash flow is a separate follow-up after #807.
   Proposal: add a raw-text hash before clean only for a new source whose exact-copy share is above 1.18%.
2. **Clean once.** A second pass of the same cleaner over corpus-v1 text changes **2 of 13,220** documents and drops
   none. Both are `ind-mr-sangraha-v` documents, changed by `DB-C2-010` (156 characters removed) and `DB-C1-012` (95
   characters removed): each removes more text on its second pass, and a third pass changes nothing. Every other
   document is unchanged, and all 13,218 unchanged documents re-encode to their shard ids exactly. So the shards
   never need a second clean or a new tokenizing pass; a second clean of the corpus-v1 Indic text would cost about
   443 core-seconds and change 0.015% of documents. The two rules should give the same text on a second pass (loop
   until nothing changes, or widen the pattern); the ids are below for their author. They are medicines 231
   (`DB-C1-012`) and 254 (`DB-C2-010`) in `teams/01-data-a/spec_v1_1/sheets/specv1_1.md`. Data A notes on #1157 that
   `clean.py` and its spec are frozen on main, so the fix waits until they are unfrozen. Data A's pipeline cleans the
   raw text once and never cleans shards, so this does not affect building corpus v2.
3. **Count romanised text once.** The script-mix count costs as much as the whole cleaner (1.71M tokens per second per
   core, 4.2 CPU seconds per 1% sample against 4.5 for clean). Data B counts letters by script in three separate
   scripts today, each reading the text again: the cap (`romanised/cap_shards.py`, #1041), the language check
   (`audit/lang_label_check.py`, #1061) and the quality score (`quality/indic_quality.py`, #1126). Each extra count
   costs at least the count stage: 418 core-seconds on corpus v1. Extrapolated to the 533.3B unique Indic tokens of
   `supply/supply_v1.md` (the same rate, not measured at that size), it is 87 core-hours. Proposal: one count pass
   writes a sidecar next to each shard (doc_id, script_mix, letters per script; ids and counts only) and the other
   two read it.
4. **Tokenize once.** Encoding is the dearest stage (0.91M tokens per second per core) and decoding the cheapest after
   the hash (23.2M). Data B's passes read the shard ids and decode them (#1041, #1094), so they never tokenize again.
5. **The whole path** (read, hash, clean, count, tokenize) runs at 425k tokens per second per core: 1,678 core-seconds
   for the corpus-v1 Indic text. Extrapolated to the 533.3B unique Indic tokens of `supply/supply_v1.md` (the same
   rate, not measured at that size), it is about **348 core-hours** (for example, 11 hours on 32 cores).

The 1% sample is representative: it holds 1.009% of the tokens and 1.009% of the documents, and 2.40% of its documents
are code-mixed against 2.47% on all of corpus v1 (#1041).

## Per stage (1% sample, all languages)

| stage | documents in | out | tokens in | CPU s | documents/s | tokens/s/core | corpus v1 (s) | 533.3B, extrapolated (core-h) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| read (decode ids) | 13,220 | 13,220 | 7,194,055 | 0.310 | 42,699 | 23,236,161 | 30.7 | 6.4 |
| hash (sha256 of text) | 13,220 | 13,220 | 7,194,055 | 0.053 | 251,685 | 136,961,790 | 5.2 | 1.1 |
| clean (unique docs) | 13,220 | 13,220 | 7,194,055 | 4.469 | 2,958 | 1,609,671 | 443.1 | 92.0 |
| count (script mix) | 13,220 | 13,220 | 7,194,055 | 4.216 | 3,136 | 1,706,332 | 418.0 | 86.8 |
| tokenize (p1536) | 13,220 | 13,220 | 7,194,055 | 7.875 | 1,679 | 913,569 | 780.7 | 162.2 |

`clean_all`, the "as now" order (every sampled document cleaned, copies included), took 4.482 s for the same 13,220
documents: with no copies in the sample, the two orders do the same work, and the 0.3% gap is run-to-run noise. The
scan of every document (the manifest sha256 checks, the content keys, the full duplicate count) took 5.3 CPU s for all
713M tokens. The last two columns are the measured rate applied to 713,181,479 tokens and, as an extrapolation, to
the 533.3B tokens of `supply/supply_v1.md`.

Every rate here is from **one run**. The read stage took 0.3 s and the hash stage 0.05 s, so their rates carry the
most timer noise; the clean, count and tokenize stages took 4 to 8 s each.

## Per language (1% sample)

| lang | docs | tokens | clean tokens/s/core | count tokens/s/core | tokenize tokens/s/core | second clean changed | code_mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| bn | 826 | 726,533 | 1,974,355 | 1,791,034 | 965,336 | 0 | 18 |
| gu | 923 | 795,802 | 2,509,190 | 1,783,965 | 957,559 | 0 | 30 |
| hi | 5,852 | 1,365,679 | 1,040,516 | 1,644,992 | 921,733 | 0 | 62 |
| kn | 845 | 584,982 | 1,029,485 | 1,684,070 | 866,204 | 0 | 33 |
| ml | 741 | 626,496 | no rule | 1,506,025 | 800,956 | 0 | 41 |
| mr | 902 | 614,707 | 2,615,830 | 1,625,899 | 876,104 | 2 | 43 |
| or | 1,454 | 719,503 | no rule | 1,716,843 | 916,747 | 0 | 37 |
| sa | 209 | 524,734 | 1,207,090 | 2,324,187 | 1,181,448 | 0 | 2 |
| ta | 726 | 574,370 | 17,892,589 | 1,523,225 | 807,940 | 0 | 24 |
| te | 742 | 661,249 | 550,965 | 1,783,328 | 930,973 | 0 | 27 |
| all | 13,220 | 7,194,055 | 1,609,671 | 1,706,332 | 913,569 | 2 | 317 |

- The cleaner has no rule for `ind-ml-fw2` and `ind-or-fw2` (and for `ind-ta-fw2` and `ind-ta-sangraha-s`; only
  `ind-ta-sangraha-v` has rules): these are packs of TSAI's "universal rules only" ruling on #1037. Their clean
  time is 0.001 s, so the CSV's rate for them is not a cleaner rate.
- Telugu is the slowest language to clean (551k tokens per second per core, a third of Bengali's speed), then Kannada
  and Hindi. Telugu's share of the clean stage is the one to profile first.

## The two rules that change text on a second pass

| doc_id | pack | rule (author, PR) | characters removed on the second pass | third pass |
|---|---|---|---:|---|
| `ind-mr-sangraha-v_00034520` | `ind-mr-sangraha-v` | `DB-C2-010` (`patilvijay23`, #19) | 156 | no change |
| `ind-mr-sangraha-v_00037341` | `ind-mr-sangraha-v` | `DB-C1-012` (`patilvijay23`, #19) | 95 | no change |

Both rules are in `indic_rules/medicine_indic.md` and Data A's spec copy. The text is not copied here; the ids and
`waste/indic_path_v1.py` reproduce it.

## What this cannot tell

- The exact-copy share by tokens before the cleaner: #1083 counts copies by documents, after the cleaner. Item 1
  compares that document share with a break-even point in tokens. Copies among the documents the cleaner drops are
  not counted anywhere (Gap).
- The cleaner's input here is corpus-v1 text with an empty `url`; a rule that reads the URL does nothing in the second
  pass. A rule that changes text twice is the finding; a rule that reads the URL could change more.
- Rates are from one run on one core of an Apple-silicon CPU (Python 3.13.13, tokenizers 0.22.2). CPU seconds vary by
  a few percent from run to run, so the counts reproduce exactly and the seconds do not. A cloud CPU core is usually
  slower.

## Command

```bash
python3 -I teams/02-data-b/waste/indic_path_v1.py --shards-dir <corpus-v1 shards> \
    --tokenizer <p1536 tokenizer.json> \
    --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b \
    --cleaner teams/01-data-a/spec_v1_1/clean.py \
    --cleaner-sha256 b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10 --out-dir out
```

Run with `ARROW_DEFAULT_MEMORY_POOL=system` on this Mac. Wall time 27.1 s. Last lines:

```
scan of every document (sha256 checks, keys, sample): 1310700 docs, 713181479 tokens, 5.3 CPU s; exact copies: 0 within a pack, 0 across packs
sample: 1 in 100 by content: 13220 docs; cleaner clean.py b9e78f73ec5b; thresholds sha256 485044ff56a8
stage | docs_in | docs_out | tokens_in | cpu_s | docs_per_s | tokens_per_s_per_core
read | 13220 | 13220 | 7194055 | 0.310 | 42699 | 23236161
hash | 13220 | 13220 | 7194055 | 0.053 | 251685 | 136961790
clean | 13220 | 13220 | 7194055 | 4.469 | 2958 | 1609671
clean_all | 13220 | 13220 | 7194055 | 4.482 | 2950 | 1605232
count | 13220 | 13220 | 7194055 | 4.216 | 3136 | 1706332
tokenize | 13220 | 13220 | 7194055 | 7.875 | 1679 | 913569
wall time 27.1 s
```

`python3 test_indic_path_v1.py`: 4 tests on tiny shards written in a temporary folder (copies leave at the hash stage
before the cleaner sees them; a copy in another pack is counted across packs; a document the cleaner keeps re-encodes
to its ids; the cleaner's sha256 is checked). All pass in 0.14 s.

## Files

| File | What |
|---|---|
| `indic_path_v1.py` | the measurement; how the 1% sample is drawn (by content, so copies stay together) is in its docstring |
| `test_indic_path_v1.py` | 4 tests |
| `indic_path_v1.csv` | per stage, per language and all: documents in and out, tokens, CPU seconds, rates, the cleaner's keep/fix/drop, the script-mix labels |
| `indic_path_v1_dups.csv` | exact copies on every document, per pack (all 0) |
