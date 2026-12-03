# PRD-3 item 3: runs and tests (3 Dec 2026)

Item 3's three scripts, and the OpenWebMath pilot reproduction that part D needs, run from the repository root on one
laptop, CPU only, with Python 3.12, on branch `g1-b2-prd3-cleaning-quality`. Every output folder under `out/` was new.
The cleaner is `spec_v1_1/clean.py` at sha256 `b9e78f73…`, loaded in memory after its pin check and never written.

| Script | Part | Output |
|---|---|---|
| `onboarding/results/prd3-transfers-v1/build_transfers.py` | A: per-pack rule transfers | `rule_transfers.csv` |
| `onboarding/results/prd3-privacy-v1/probe_phone_address.py` | B: phone and address probe | `probe_results.csv` |
| `onboarding/results/prd3-owm-idempotence-v1/diagnose_second_pass.py` | D: OpenWebMath second pass | `second_pass.json` |

Part C (`prd3-transfers-v1/da_c8_002_exception.md`) is a document, with no script.

## Inputs and scripts (git blob IDs)

| File | Blob |
|---|---|
| `spec_v1_1/clean.py` (read only) | `fee7cc6b7344` |
| `onboarding/cleaning_trial.py` | `9cea4ef324a7` |
| `onboarding/source_profiles.py` | `14a0327727a9` |
| `onboarding/candidate_privacy.py` | `16efeebbd832` |
| `onboarding/integration_proposal.py` | `eaff979832e6` |
| `onboarding/results/cleaning-decisions-v2/pack_cleaning_decisions.csv` | `82d262077fae` |
| `onboarding/results/review-import-v1/review_ledger.json` | `e514848cc3b2` |
| `onboarding/results/new-source-prep-v1/metadata.json` | `6fbe807b9e70` |
| `build_transfers.py` | `bacf9ad738ee` |
| `probe_phone_address.py` | `2d0bef1c413f` |
| `diagnose_second_pass.py` | `373894eb8b36` |

Paths are under `teams/01-data-a/`. The OpenWebMath input is `data/train-00000-of-00114-5a023365406cb9c4.parquet` of
`open-web-math/open-web-math` at revision `2467608a`, sha256 `18d7ef70…`, kept in the ignored `out/b2-input/`.

## Runs

Every command and its output is in `run.txt`.

| Stage | Wall time (s) | Result |
|---|---:|---|
| OpenWebMath conversion (1,000 rows, 4 parts) | 3.04 | manifest `143a2cb3…`, the pilot's |
| pinned trial (`cleaning_trial.py`) | 30.37 | second-pass changes 1 (shared), 1 (megamath), 2 (finemath), as committed |
| `build_transfers.py` | 0.32 | 175 rows |
| `probe_phone_address.py` | 0.41 | 488 cases |
| `diagnose_second_pass.py` | 19.14 | 4 cases: DA-D3-005 (3 profiles), DA-C3-005 (finemath) |
| onboarding tests | 25.31 | 449 passed, 2 subtests passed |

| Output | sha256 |
|---|---|
| `rule_transfers.csv` | `308b3bb129204f8efe7f25bb16a047990542b05b2ef06c615bc7305049d7f366` |
| `probe_results.csv` | `ad1a6e2355d556051fa5839b7e5a1864785ab704fa4a25eb0334577c7a5d3317` |
| `second_pass.json` | `51586e1117a2a974709ddaa7736fcced5b23304bb8d05dc07b43f30a54ac69df` |

A second run of the three scripts gave the same three hashes. The diagnostic replays three profiles over 1,000
documents rule by rule, twice, which is most of its 19 s. The scripts loop over metadata rows, synthetic cases and
the pilot's documents; none runs on a GPU, so no sync check applies.

## Tests

```
python3 -m pytest teams/01-data-a/onboarding/tests -q --disable-warnings -p no:cacheprovider
449 passed, 2 subtests passed in 24.64s
```

Output: `tests.txt`. The suite has no test of item 3's scripts; their outputs are checked by the hashes above.
