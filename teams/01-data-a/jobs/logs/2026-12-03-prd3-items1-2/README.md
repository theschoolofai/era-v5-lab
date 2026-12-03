# PRD-3 items 1 and 2: builder runs and tests (3 Dec 2026)

Two builders under `teams/01-data-a/onboarding/results/` read committed metadata files and write one CSV each:
`prd3-metadata-v1/build_reconciliation.py` (item 1: B2's metadata and licences against B1) and
`prd3-terms-v1/build_terms.py` (item 2: generator terms and attribution as recorded). Neither reads document text.

Every run started from the repository root on one laptop, CPU only, with Python 3.12, on branch
`g1-b2-prd3-cleaning-quality` over base `d425d76f` (`g1-b2-production-readiness`).

## Inputs and builders (git blob IDs)

| File | From | Blob |
|---|---|---|
| `onboarding/results/cleaning-decisions-v2/pack_cleaning_decisions.csv` | B2 | `82d262077fae` |
| `onboarding/results/new-source-prep-v1/metadata.json` | B2 | `6fbe807b9e70` |
| `onboarding/inventory/new_sources_43854e40.csv` | B2 (older intake) | `928236f476dd` |
| `supply/new_sources_preliminary.csv` | B1 (#959, `7c142847`) | `77afba04fe29` |
| `supply/b2_candidates.csv` | B1 (#959, `7c142847`) | `b37f68135675` |
| `teams/10-post-training/licences/licence_table.md` | G10 (read only) | `377bf2992a4e` |
| `onboarding/results/prd3-metadata-v1/build_reconciliation.py` | item 1 builder | `a6cf6e88321e` |
| `onboarding/results/prd3-terms-v1/build_terms.py` | item 2 builder | `38b86c67de6c` |

Paths without `teams/` are under `teams/01-data-a/`.

## Run

```
/usr/bin/time -p python3 -I teams/01-data-a/onboarding/results/prd3-metadata-v1/build_reconciliation.py
/usr/bin/time -p python3 -I teams/01-data-a/onboarding/results/prd3-terms-v1/build_terms.py
```

Output: `run.txt`.

| Stage | Wall time (s) | Result |
|---|---:|---|
| item 1 builder | 0.10 | `reconciliation.csv`: 28 rows |
| item 2 builder | 0.07 | `terms_attribution.csv`: 37 rows, 175 packs |
| onboarding tests | 27.28 | 449 passed, 2 subtests passed |

| Output | sha256 |
|---|---|
| `reconciliation.csv` | `773f2c361798d815442db2cc3841c072ef0df978dfbdd5521239a0d7878092e6` |
| `terms_attribution.csv` | `f7899ea910f6e4f6abeb7a8b01b80abf33da98fb3b9507cec3ec012db08cea8d` |

Two runs from a cold start gave the same two hashes.

The builders loop over metadata rows only (175 packs, B1's source rows, the lines of G10's table); neither reads
documents or tokens. There is no GPU code, so no sync check applies.

## Tests

```
python3 -m pytest teams/01-data-a/onboarding/tests -q --disable-warnings -p no:cacheprovider
449 passed, 2 subtests passed in 26.64s
```

Output: `tests.txt` (the run was wrapped in `/usr/bin/time -p`). The suite has no test of the two builders; their
outputs are checked by the hashes above.
