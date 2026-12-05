# R2 v3 check (#972 follow-up)

Run on 1 Dec 2026 on R2's four released files (`ke2-r2-v0` release on sourav-dhar's fork, `ke2_r2_heldout_text.tar`,
sha256 `550435c3…`). Each `docs.parquet` matches the sha256 in `../r2_summary.json`. Fingerprints: Team 9's set v3,
#909 merged at `b9419514`, set `db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150`, full set. R2's F2
ran on v2 (`2826a3b8…`), which stays the pinned F2 set.

## Results

| Lane | Docs | v2 flagged | v3 flagged | Evidence |
|---|---:|---:|---:|---|
| english | 4,198 | 0 | 0 | `english_v3_check.json` |
| code-adjacent | 1,379 | 0 | 0 | `code-adjacent_v3_check.json` |
| math | 430 | 0 | **4** | `math_v3_check.json` |
| science | 60 | 0 | 0 | `science_v3_check.json` |

| doc_id | Pack | v3 items |
|---|---|---|
| `725e7e35774f7d2c` | `math-finemath` | `math:test:4256` |
| `ac9274f296892c69` | `math-finemath` | `math:test:3211` |
| `b625848c5d3498d8` | `math-finemath` | `math:test:829` |
| `f170dccc77af0948` | `math-megamath` | `math:test:2677`, `math:test:3443`, `math:test:3507` |

All 4 are MATH test, which v2 does not fingerprint. Proposed: leave them out by `doc_id`. The math lane goes from 430
to 426 docs, or from 151 to 150 with the staged packs only (`math-finemath` is not staged). The release is not
repacked here; that is for the R2 owner and Team 4 to decide.

The v2 column was rerun on the same files with `decontam_check.py` on `fingerprints/v2` (full set), and gives 0 in
every lane, as R2's F2 step did.
