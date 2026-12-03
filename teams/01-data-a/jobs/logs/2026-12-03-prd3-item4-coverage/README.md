# PRD-3 item 4, gold coverage and strategy: runs and tests (3 Dec 2026)

The follow-up to `2026-12-03-prd3-item4`: existing gold mapped to the B2 packs (`build_gold_coverage.py`), the
readiness table rebuilt with each pack's proposed gold tier, a regression mode in `b2_harm.py`
(`--reference-pack`) and a targeted reading list (`b2_reading_list.py`). Run from the repository root on one laptop,
CPU only, with Python 3.12, on branch `g1-b2-prd3-cleaning-quality`. The builders read committed files only; the tools
were tested on synthetic fixtures, because no B2 gold exists yet.

## Inputs and scripts (git blob IDs)

| File | Blob |
|---|---|
| `spec_v1_1/results/cleaner/harm_2026_11_23/reports.json` (main's per-rule harm results) | `86673eab875a` |
| `onboarding/results/prd3-gold-harm-v1/gold_plan.csv` (item 4) | `7a6b3de9eddc` |
| `onboarding/results/prd3-terms-v1/terms_attribution.csv` (item 2) | `404243b400f1` |
| `onboarding/results/prd3-transfers-v1/rule_transfers.csv` (item 3) | `c51856336571` |
| `build_gold_coverage.py` | `3a7bfafd6e49` |
| `build_readiness.py` | `e23e1ce93d67` |
| `b2_harm.py` | `79973c379cb5` |
| `b2_reading_list.py` | `eba7d8f10ae1` |
| `b2_gold.py` (unchanged) | `0f26541957a2` |
| `tests/test_b2_harm.py` | `dca22b536174` |
| `tests/test_b2_reading_list.py` | `92b541d5528f` |
| `tests/test_b2_gold.py` (unchanged) | `0d28d459600b` |

Paths without `teams/` are under `teams/01-data-a/`; the scripts are in `onboarding/` and its `results/` folders.

## Runs

Every command and its output is in `run.txt`.

| Stage | Wall time (s) | Result |
|---|---:|---|
| `build_gold_coverage.py` | 0.10 | 175 packs: 131 R+T, 27 R+N, 17 blocked; 3,945 documents to read, 79 reviewers at 100 reviews each |
| `build_readiness.py` | 0.23 | 175 packs, none ready, 18 with a BLOCKED gate (unchanged); the gold gate now names each pack's tier |
| the three tools' tests | 3.53 | 16 passed |
| onboarding tests | 27.61 | 465 passed, 2 subtests passed |

| Output | sha256 |
|---|---|
| `gold_coverage.csv` | `b9b12600890c8f43b6bfd2062c7f96064ee4a13670544ff93857a32dd9e65003` |
| `pack_readiness.csv` | `96e406f0cf11e420e287edb5a22978706ad5925d265c7f78b04601ddd68c150a` |

A second run of both builders gave the same two hashes. The builders loop over metadata rows (175 packs); the tools
loop over a sample's or a gold set's documents. None runs on a GPU, so no sync check applies.

## Tests

```
python3 -m pytest teams/01-data-a/onboarding/tests -q --disable-warnings -p no:cacheprovider
465 passed, 2 subtests passed in 26.86s
```

Output: `tests.txt`. New: one regression test in `test_b2_harm.py` and three in `test_b2_reading_list.py`.
