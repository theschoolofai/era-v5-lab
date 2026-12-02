# Row ranges in MinHash step 1: what corpus-v1's production run shows (30 Nov 2026)

Evidence for #807 from TSAI's returned files of the corpus-v1 run (`corpus_v1_returned_files.tar.gz`, sha256
`3ce97cf81a95ba968a204469e6f18d5b19bb7455766ae604a611a16fcb6767bb`: `overlap_summary.json`, `logs/overlap.log`,
`clean_job_summary.json`). The production run used main's `minhash_overlap.py`, without row ranges: one task per part.
Counts and times only; no document text.

## The run

| | corpus-v1 |
|---|---|
| Parts, documents | 66 parts (one per pack and split: 33 train, 33 held-out), 4,102,241 documents |
| Workers | 16 |
| Step 1 (signatures) | **5,254.4 s** of the stage's 5,639.9 s (LSH 174.1 s, word verification 142.3 s, rules 29.0 s) |
| Peak RSS | largest worker **4.07 GB** in step 1 (4.37 GB later); main 11.5 GB (rules stage) |

## Why one part sets step 1's wall time

| Part (train) | Rows |
|---|---:|
| `code-js-ts` | 461,200 |
| `ind-hi-indiccorp` | 438,767 |
| `code-java` | 338,768 |
| `code-go` | 307,173 |
| an even share of 4,102,241 rows over 16 workers | 256,390 |

With one task per part, even the best order (largest first) leaves the worker holding `code-js-ts` with **1.80 times
an even share** of the rows. Split into row ranges of 20,000 rows (#807's default `chunk_rows`), the 66 parts become
**253 tasks**, and largest-first scheduling of them is within 0.1% of an even share.

**Estimate, not a measurement:** if step 1's time follows rows, it falls from 5,254 s to about **2,900 s** (5,254 ×
1.000 / 1.80). Time follows text length rather than rows, and the largest parts are long code files, so the real gain
could be larger or smaller; the log has no per-part times to check it against. A worker also holds only one row range
at a time instead of a whole 461k-row part, which bounds its memory (4.07 GB here; 0.8–0.9 GB on the sample's parts).

## Already measured on the sample (25 Nov)

`../2026-11-25-minhash-row-ranges/sample_check.log`: the 47 cleaned train parts of sample v0 (1,395,320 documents),
2 workers, `chunk_rows` 20,000: 95 tasks, the same signatures and outputs as without row ranges (byte-identical
`overlap_matches.csv`).
