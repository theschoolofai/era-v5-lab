Name: Tanmay Sharma
GitHub: tanmays369
Team: 09 Evaluation (rotation)

G9 Lab 5, tasks 1 and 5. Closes **all 12** benchmarks in `results/known_failures.md` that had no fingerprint rows — 11 as active sets, HellaSwag as `skip` per TSAI's ruling.

`v2` is untouched (`2826a3b8…d22a`) and is still what the checkers use by default, so every existing result reproduces.

## Review fixes (TSAI, #909)

1. **Opaque ids.** TruthfulQA and MuSR used `id = "{question}"`, which wrote item text into the committed TSV of a public repo. Both now use the row number, and both sets are rebuilt. Checked: **no id in any v3 shard exceeds 8 words** (longest is one word). Fingerprints hold hashes only.
2. **Quoted item removed** from the README.
3. **Version pinning.** `fpset.VERSION` is the newest set (**v3**); new `fpset.DEFAULT_VERSION` is **v2** and is what `decontam_check.py`, `canary_scan.py`, `check_jsonl.py` and `check_shards.py` use when `--fingerprints` is omitted. **The corpus-v1 F2 step therefore cannot silently switch v2→v3.** The README has the full table.
4. **New test** `test_v2_still_ships_and_resolves_to_g9_v2`: asserts v2 still ships, keeps `set_sha256 2826a3b8…`, and stays the checker default.
5. **Machine and ownership named** for every measured number in the README. The 38-pack false-hit measurement is assigned to `tanmays369`, to run before any gate, because the presigned sample link returns HTTP 403.

## Review fixes (Rahul, 18:35 — all six)

1. **MATH licence said "gated". It is disabled.** Hugging Face set `hendrycks/competition_math` to `disabled` on **2025-01-15** after a DMCA takedown from **Art of Problem Solving** (notice dated 2025-01-02). The MIT grant covers Hendrycks et al.'s release, not the competition problems' own provenance. Built from `EleutherAI/hendrycks_math`, a copy of the same files that is still served. **This is the same disclosure shape as HellaSwag — hashes and row numbers only, no item text — so whether MATH stays `active` is TSAI's call, not mine.** MATH was rebuilt with `--only math`; all 8 TSVs are byte-identical, only the licence string in `math/MANIFEST.json` changed.
2. README v3 table: **12,364,348** hashes and **205 MB**.
3. README DeepMath line: 302 of 3,000 is **10.1% of the sample** and at most **2.9% of the 10,302-row shard**. Dropped the claim that it "matches" Team 10's 2,118 exact copies — those measure different things.
4. `fpset.py`: "the **12** Lab 5 sets".
5. Every `Measured on v3` bullet names the machine and says final or not. pytest is now **199 passed, 2 skipped**, with the install line — it collects only 145 and reports 144 without `tokenizers`.
6. `check_shards.py` docstring and `build_fingerprints.py` usage say `DEFAULT_VERSION`.

## What changed

| | v2 | v3 |
|---|---|---|
| Benchmarks | 20 | **32** |
| Items | 133,285 | **159,594** |
| Hashes | 8,940,301 | **12,364,348** |
| Size | 149 MB | **205 MB** |
| Largest file | 4.00 MB | 4.00 MB (guard is 5 MB) |

Added, each pinned to a revision and file `sha256`: ARC-Challenge, ARC-Easy, MMLU-Pro, Belebele (hi/te/ta), MuSR, BBH, TruthfulQA, HumanEval, HumanEval+, MBPP, MBPP+, **MATH**.

**MATH was added after #931** (Rahul's lead-8 fixed-item list).

### `set_sha256` (v3): `3f14c40a1505b1337a49bf4b4abe1e68ea4054bc43896f920931b6ce57e8da4b`

This has moved three times and the reason matters if you already quoted one:

| Hash | Why it changed |
|---|---|
| `2a235987…` | first push |
| `876f3b86…` | two sets rebuilt with opaque ids, then MATH added |
| **`3f14c40a…`** | MATH licence text corrected, MATH rebuilt. **No hash, item or id changed** — only manifest text. |

Results quoted against `876f3b86…` do not need re-running for correctness; only the manifest text differs.

## Verification

| Check | Result |
|---|---|
| Registry ↔ built set | 32 active, 32 built, zero mismatch |
| Recall, real item text checked back (50 per set) | ARC-C 94%, MMLU-Pro / HumanEval / MBPP / BBH **100%** |
| False hits, `cadj-stackexchange` (500 real docs) | **identical to v2** — same single `swe_bench_live` hit, same offset 1944, coverage 0.019 |
| `pytest teams/09-evaluation/decontam/tests -q` | **199 passed, 2 skipped** |
| Item text in any id | **none** (longest id is one word) |
| v2 unchanged | verifies, `set_sha256 2826a3b8…` |
| MATH rebuild | 8 TSVs byte-identical, 5,000 items, 638,110 n-grams |

Totals recomputed from the 32 per-set `MANIFEST.json` files: 159,594 items, 12,364,348 item grams, 3 canaries.

## HellaSwag — as TSAI ruled

`status = "skip"`, no item text published anywhere, internal scoring allowed. **Public tables are TSAI's decision,** so its numbers are not quoted in this PR or the README.

`skip` here is a **fingerprints-table** status: do not build a set, do not publish item text. It is not the same field as the `excluded` column in Team 10's `licences/licence_table.md` (#960), which answers whether data is admitted to training. HellaSwag is `excluded` there and `skip` here at the same time, and the entry now says so in `benchmarks.toml`, matching the note Sai Teja added on #960 for @RohanShravan's re-read.

## Known limitation

Items under 8 words have no n-gram (`short_min`, documented). **218 of TruthfulQA's 817** and **176 of ARC-Easy's 2,376** remain uncovered. 1,939 items across v3 are in this class.

## Not measured here

The v2 baseline is **20 flagged of 19,000 documents (0.11 %)** across the 38 sample packs. Not re-run on v3 — the sample link is expired (HTTP 403). Assigned to `tanmays369`, before any gate.
