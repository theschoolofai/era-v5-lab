# PRD-3 item 3: runs and tests (3 Dec 2026)

Item 3's three scripts, and the OpenWebMath pilot reproduction that part D needs, run from the repository root on one
laptop, CPU only, with Python 3.12, on branch `g1-b2-prd3-cleaning-quality`. Every output folder under `out/` was new.
The cleaner is `spec_v1_1/clean.py` at sha256 `b9e78f73…`, loaded in memory after its pin check and never written.

| Script | Part | Output |
|---|---|---|
| `onboarding/results/prd3-transfers-v1/build_transfers.py` | A: per-pack rule transfers | `rule_transfers.csv` |
| `onboarding/results/prd3-privacy-v1/probe_phone_address.py` | B: phone and address probe | `probe_results.csv` |
| `onboarding/results/prd3-owm-idempotence-v1/diagnose_second_pass.py` | D: OpenWebMath second pass | `second_pass.json` |
| `onboarding/results/prd3-privacy-v1/probe_markup_da_f1_005.py` | B: markup test, added after TEJASKUMAR-REDDY-J's answer of 3 Dec | `probe_markup_results.csv` |
| `onboarding/results/prd3-privacy-v1/price_real_reads.py` | B: real-data pass, step 0 (Parquet footers only) | `price.csv` in the ignored `out/` |
| `onboarding/results/prd3-privacy-v1/count_real_rows.py` | B: real-data pass, read and count | `real_row_counts.csv`, `real_rows_evidence.json` |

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
| `probe_markup_da_f1_005.py` | `ffc248c27028` |
| `price_real_reads.py` | `f8e1c58da378` |
| `count_real_rows.py` | `ad03b17983f1` (sections 15 on; sections 9–11 ran `965a9a5e459b`, before the gated-read and reuse options) |
| `onboarding/adapters.py` (`RangeFile`) | `a2ae316417b9` |
| `onboarding/stratified_sampling.py` (`sample_reader`) | `c78c6db10868` |
| `onboarding/output_safety.py` | `906eb3b8ef04` |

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
| `probe_markup_da_f1_005.py` (sections 4 and 5) | 1.55 | 5,263 cases |
| onboarding tests, after the markup test (section 7) | 24.47 | 449 passed, 2 subtests passed |
| `price_real_reads.py`, footers only (section 8) | 87.43 | 45,588,939 footer bytes; 15 of 34 packs readable; picks match B2's record |
| `count_real_rows.py`, read and count (section 9) | 291.65 | 44,623 rows, 233,700,448 bytes read; counts superseded |
| `count_real_rows.py --from-rows`, recount (section 10) | 39.12 | the same rows; every row aligned |
| `count_real_rows.py --from-rows`, second recount (section 11) | 43.17 | same two hashes; reading sheets identical |
| onboarding tests, after the real-data pass (section 13) | 26.81 | 449 passed, 2 subtests passed |
| `price_real_reads.py`, footers only, after access to the bigcode sources (section 14) | 161.42 | 59,582,652 footer bytes; 27 of 34 packs readable (`jupyter-scripts` priced, not read: no sampling design); picks match B2's record |
| `count_real_rows.py --include-gated … --reuse-rows …`, gated read and count of all packs (section 15) | 348.35 | 72,246 rows from 26 packs; 170,251,805 new bytes read |
| `count_real_rows.py --from-rows`, two recounts of section 15's rows (section 16) | 118.39, 116.68 | the same counts as section 15; the same evidence in both recounts; reading sheets identical |
| onboarding tests, after the gated read (section 18) | 25.67 | 449 passed, 2 subtests passed |
| onboarding tests, full suite after item 4's commit (section 19) | 25.65 | 461 passed, 2 subtests passed |

The read in section 9 is network-bound (49 s of CPU in 292 s). Its counts skipped rows that already held upstream
placeholders, so section 10 recounts the saved rows with those placeholders blanked. The read used B2's caps, raised to
16 MiB per asset (32 MiB per pack, 400 MiB in all), because one FineWeb asset needs 15.2 MB with its footer.

Section 15 reads only the 11 gated bigcode packs, after their terms were accepted on the Hub, and takes the 15 open
packs from section 9's saved rows. Its per-asset cap is 32 MiB, because literate-haskell and rmarkdown read six groups
from one file (20.5 and 26.0 MB). Its summary's `remote_bytes_read` (403,952,253) adds the reused packs' bytes from
section 9 to the 170,251,805 bytes read in section 15. Its counts, for 26 packs, replace those of sections 10 and 11.
The committed outputs are those of the recounts in section 16. Their counts file is byte-identical to section 15's.
Their evidence file differs from section 15's only in marking each pack as recounted from saved rows.

| Output | sha256 |
|---|---|
| `rule_transfers.csv` | `308b3bb129204f8efe7f25bb16a047990542b05b2ef06c615bc7305049d7f366` |
| `probe_results.csv` | `ad1a6e2355d556051fa5839b7e5a1864785ab704fa4a25eb0334577c7a5d3317` |
| `second_pass.json` | `51586e1117a2a974709ddaa7736fcced5b23304bb8d05dc07b43f30a54ac69df` |
| `probe_markup_results.csv` | `a827a4ba41048370eb8b19038be17d0518c18cd48685996851e967eb01778b48` |
| `real_row_counts.csv` | `e30011b5999075af07af4d17cafc73cf07a6baa775e96b161c127a503d95a6e4` |
| `real_rows_evidence.json` | `62668c740559c24f3d252f562c60c599bc5b4914e7de9fc2cce62d46d8deb651` |

A second run of the three scripts gave the same three hashes. The markup test also gave the same hash on a second run,
and `probe_results.csv` was unchanged after it. The diagnostic replays three profiles over 1,000
documents rule by rule, twice, which is most of its 19 s. The scripts loop over metadata rows, synthetic cases and
the pilot's documents; none runs on a GPU, so no sync check applies. The static speed audit of the markup test
(section 6 of `run.txt`) has no hit.

`count_real_rows.py` runs the pinned cleaner's F1 rules one row at a time, because they are per-document functions;
44,623 rows take about 40 s of CPU, and 72,246 rows about 115 s. The static speed audit of the two real-data scripts
(sections 12 and 17) has no hit.

## Tests

```
python3 -m pytest teams/01-data-a/onboarding/tests -q --disable-warnings -p no:cacheprovider
449 passed, 2 subtests passed in 24.64s
```

Output: `tests.txt`. The suite has no test of item 3's scripts; their outputs are checked by the hashes above.

The runs after the markup test, the open read and the gated read are sections 7, 13 and 18 of `run.txt`. They used
`python3 -B` and left out item 4's two test files (`test_b2_gold.py`, `test_b2_harm.py`), which were not committed
then. Section 19 runs the full suite after item 4's commit (`54c792fb`): 461 passed, 2 subtests passed.
