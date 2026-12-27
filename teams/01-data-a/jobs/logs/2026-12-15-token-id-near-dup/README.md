# Near-duplicates from the shards' token ids, outside the clean stage (15 Dec 2026)

Team 1 evidence. It follows #1803 (`../2026-12-10-signing-cost/`), which found that signing inside the clean stage cannot
reach 1x: even compiled, the H1 key and number digest in Python set a floor near 1.6x on prose, and code tokens cost
several times the clean stage. This folder asks a different question: can near-duplicate detection read the token ids
the shard writer already wrote, in a separate pass after parts are committed, and still make v1's decisions?

**Scope: H2 only.** v1 has three tiers: H1 (exact copies, the sha256 of the normalised H1 key), H2 (near copies,
MinHash + LSH and the lane rules) and H3 (translations, sentence encoders; measured, never in a run). This folder tests
H2 from token ids. H1 stays with its key (section 3, finding 4); H3 is out of scope, since translations share no tokens.

**Nothing in the run changes.** No pipeline file is edited; the run of record keeps `"minhash": false` (#1582). Whether a
separate dedup channel runs at all is TSAI's decision.

Machine for every number: one 16-CPU machine (WSL). IDs, counts and timings only; no document text.

## Method

- **Ids:** made as `shard_writer.py`'s p1536 path makes them (`encode_batch_fast`, `add_special_tokens=False`; the EOS
  is not a shingle). `verify_ids.py` checks that these are the shards' own ids.
- **Shingles:** k consecutive ids, hashed (polynomial mod 2^64, then splitmix64), as a set per document (`k = 8`).
- **MinHash, LSH, Jaccard:** main's `dedup/minhash_overlap.py` (`hash_params`, `signature`, `band_pairs`,
  `exact_jaccard`), 128 hashes, 32 bands x 4, seed 20261122, max bucket 2000. Only the shingles differ from v1.
- **Reference:** v1's overlap run on the cleaned tokenizer sample v0 (`overlap_tsai`): 1,416,236 documents, 38 packs,
  33,016 stored pairs (word Jaccard >= 0.5) and its duplicate decisions (`overlap_matches.csv`: H1 98, H2 2,613). This
  sample reaches 33,014 of the pairs and 2,612 of the H2 matches: 2 pairs and 1 match have a document outside it
  (`pairs_skipped_doc_not_in_sample`, `v1_match_documents_not_in_sample` in the summaries).
- **Lanes follow v1's domains** (`overlap_rules.domain`): `code-*` is code (Pygments rule); `cadj-*` (commits,
  notebooks, StackExchange) is prose to v1, so it is its own lane, `code-adjacent`, not code.
- **v1's guards** apply to token matches as in v1: prose, both documents >= 50 words; math, identical signed number
  multisets; H1 bypasses them. v1's code guard (>= 20 nonblank lines after comment removal) needs Pygments and is not
  applied.

## Results

### 1. The trial's ids are the shards' ids

`verify_ids.py` on all 86 p1536 shards of the D3 freeze proof: **14,057 of 14,057 documents** re-encode to the shard's
payload exactly ([`results/verify_ids.txt`](results/verify_ids.txt)).

### 2. Token Jaccard on v1's own pairs, no LSH

[`results/pair_jaccard_summary.md`](results/pair_jaccard_summary.md): for each lane and token threshold, the share of
v1's H2 matches reached / the pairs v1 compared but did not match that pass. k = 8:

| Lane (v1 rule) | v1 H2 | 0.60 | 0.65 | 0.70 | 0.80 | Correlation with word Jaccard |
| --- | --- | --- | --- | --- | --- | --- |
| Indic (prose) | 695 | 100% / 174 | 96% / 93 | 75% / 64 | 42% / 6 | 0.86 |
| Code-adjacent (prose) | 1,272 | 98% / 4,290 | 96% / 3,182 | 93% / 2,184 | 78% / 561 | 0.79 |
| English (prose) | 34 | 91% / 59 | 85% / 34 | 79% / 14 | 53% / 0 | 0.24 |
| Math | 36 | 97% / 395 | 94% / 235 | 94% / 141 | 94% / 35 | 0.91 |
| Code (Pygments) | 565 | 2% / 57 | 2% / 31 | 2% / 18 | 2% / 4 | 0.34 |

Here "extras" are counted before the guards. k = 5 and k = 10 behave alike.

### 3. The full pass with LSH

[`results/token_lsh_summary.md`](results/token_lsh_summary.md), 1,432,552 documents (the local copy of the sample holds
one part twice, see below), thresholds: Indic, English, code-adjacent 0.60; math 0.80; code 0.50.

| Lane | v1 H2 found | v1 H1 found | Extras after v1's guards | of which word Jaccard 0.5 to 0.8 |
| --- | --- | --- | --- | --- |
| Indic | **695 of 695 (100%)** | 8 of 11 | 182 (532 removed by the 50-word guard) | 174 |
| Code-adjacent | **1,246 of 1,272 (98%)** | 43 of 45 | 4,491 | 4,285 |
| English | **31 of 34 (91%)** | 3 of 18 | 60 | 59 |
| Math | **34 of 36 (94%)** | | 9 (27 removed by the number guard) | 0 (all 9 >= 0.8) |
| Cross-lane | 10 of 10 | | 140 | 108 |
| Code | 13 of 565 (2%) | 12 of 24 | 270 | 116 |

### 4. Cost

[`results/cost_3_workers.md`](results/cost_3_workers.md): 3 workers on the 16 CPUs (little contention), en-dclm,
code-js-ts and ind-hi-indiccorp. Shingles and MinHash signatures per part, against #1803's clean stage with signing off
on the same pack's raw part:

| Part | This pass (shingle + signature) | #1803, clean stage, signing off | Ratio |
| --- | --- | --- | --- |
| en-dclm part 0 (45,369 cleaned documents) | 69.9 s | 77 s (9 Dec), 106 s (11 Dec) | about 0.7x to 0.9x |
| code-js-ts part 0 (85,595 cleaned documents) | 65.1 s | 42.8 s (11 Dec) | about 1.5x |

The two per-part times are from the run's console lines for those parts; `results/cost_3_workers.md` keeps the lane
totals over the 8 parts.

Per MB of cleaned text: 0.29 s (en-dclm), 0.27 s (code-js-ts), 0.21 s (ind-hi-indiccorp). The comparison is rough
(cleaned parts here, raw parts in #1803, other days), but it gives the order: **the separate pass costs about as much
CPU as the clean stage, on other cores; the clean stage itself does nothing new.** The NumPy signature is about 80% of
the pass, so a compiled MinHash kernel applies there. The encode (about twice the pass) is not a cost of the real pass:
the shards hold the ids. The full run's per-MB figures (12 workers, 0.5 to 0.9 s/MB) are slowed by contention and are
not comparable.

## Findings

1. **Wherever v1 uses its word rule (prose, Indic, code-adjacent, math), token-id shingles reproduce v1's near-duplicate
   decisions: 91 to 100% of H2**, from a pass that reads committed shards; the clean stage stays at 1x.
2. **Most extras that pass v1's guards have word Jaccard 0.5 to 0.8:** near copies under a 0.60 token threshold, looser
   than v1's 0.80 word threshold. That is a threshold choice per lane: code-adjacent at 0.70 keeps 93% with half the
   extras (section 2).
3. **Code does not carry over (2%).** v1's code rule (Pygments 5-grams, comments removed, a string literal as one token)
   means something else. code-rust's matches, for example, are mostly generated files (one component template, a
   different long string literal): token Jaccard about 0.3, v1's code Jaccard 0.85 or more.
4. **H1 stays with the H1 key.** 66 of 98 found: v1's key casefolds and normalises; token ids keep case and spacing.

## Open

- English has 34 H2 matches in the whole sample: thin, and its token/word correlation is low (0.24).
- The extras that pass the guards have not been read.
- The thresholds were chosen on this sample only.
- The main run's indic3 dictionary ids, not p1536: the same method, not yet measured.
- Where such a pass would run, and when its drop list must exist (before the stage that uses it, since it is part of
  `config_sha256`). A narrower first use is a near-copy held-out check (#1990), which needs no all-pairs MinHash.

**Local sample note:** the local copy of the sample used here holds `train/ind-gu-fw2/part-00000_part1.parquet`, a
byte-identical copy of `part-00000.parquet` added after v1's run (v1 did not read it). The pass skipped its 22,773
same-id candidate pairs (`candidates_with_one_doc_id_twice`); no figure above includes them.

## Files

| File | What |
| --- | --- |
| `tokshingle_common.py` | ids as the shard writer makes them, token shingles, lanes, v1-run loading |
| `verify_ids.py` | step 1: re-encode real shards' documents and compare with their payloads |
| `pair_jaccard.py` | step 2: token Jaccard on every v1 pair and match, per lane and threshold |
| `token_lsh.py` | step 3: the full timed pass (sign per part, LSH, exact Jaccard, comparison with v1) |
| `test_tokshingle.py` | unit tests of the shingles and helpers (no data needed) |
| `results/` | the summaries the commands below wrote (local paths reduced to names) |

## Commands

From the repository root, in the trainer environment (`tokenizers`, `pyarrow`, `pandas`). `TOK` is
`teams/03-tokenizer/release/tokenizer.json`; `SAMPLE` the cleaned tokenizer sample v0 (`train/`, `heldout/`); `V1` v1's
overlap run on it (`overlap_docs.parquet`, `overlap_pairs.csv`, `overlap_matches.csv`); `D3` a shard stage's output
(`shards/`, and `final/` its input); `OUT` a folder outside the repository. Keep the per-pair CSVs outside the repository.

```bash
F=teams/01-data-a/jobs/logs/2026-12-15-token-id-near-dup
python3 $F/verify_ids.py --tokenizer $TOK --shards $D3/shards --input-root $D3/final
python3 $F/pair_jaccard.py --repo . --tokenizer $TOK --sample $SAMPLE --v1 $V1 --k 5 8 10 --out $OUT/pairs
python3 $F/token_lsh.py --repo . --tokenizer $TOK --sample $SAMPLE --v1 $V1 --k 8 \
    --thresholds indic=0.6 english=0.6 code-adjacent=0.6 math=0.8 science=0.6 code=0.5 \
    --work $OUT/work --out $OUT/lsh --workers 12
python3 -m pytest -q $F/test_tokshingle.py
```

Step 3 keeps the MinHash signatures in `$OUT/work` (about 1.5 GB); a rerun with other `--thresholds` reuses them.
