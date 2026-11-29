# F1 ligature-email follow-up to #948

Vijay Patil (`patilvijay23`), Data A. Candidate change; not adopted for corpus-v1.

## Change

The accepted cleaner misses an e-mail address in math-megamath document
`24eb58a1f92356ad`: U+FB01 occurs inside the local part. The old ASCII-only
pattern relied on DA-A5-002 folding it first. #948 deferred that fold to comply
with the NFC-only rule and accepted this miss as a separate follow-up.

The shared F1 now recognises Latin ligatures U+FB00–U+FB06 in the local part
and domain. Only matched mailbox keys are expanded for the existing role/domain
exemptions. The matcher replaces original spans, preserving source characters
outside those spans. No whole-text normalization, fullwidth expansion, phone
pattern change, pack-scope change or English F1 change is included. Code still
requires a tree-sitter comment or string.

- Baseline cleaner SHA-256:
  `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10`.
- Candidate cleaner SHA-256:
  `cfa71ff3962f506eb484ca230a49c2d0904fb1ebaa3ecd025b60522209b770a4`.
- The frozen sheet and production/job pins are unchanged. Adoption requires a
  separate reviewed decision; do not restart the active job for this draft.

## Reproduce

From the repository root, using Python 3.12 and the pinned cleaner requirements
in `teams/01-data-a/spec_v1/requirements.txt`. The integration tests also use the
job's pinned NumPy 2.4.3, pandas 2.3.3, SciPy 1.15.3, tokenizers 0.23.3 and
PyTorch 2.13.0 (the CPU wheel was used here).
`PACKS` is the directory of the original 38 500-document pack files; `SAMPLE`
contains tokenizer-sample parts and its `sample_manifest.json`.

```sh
git show 0f97471d:teams/01-data-a/spec_v1_1/clean.py > /tmp/f1_baseline.py
python3 teams/01-data-a/spec_v1_1/build/build_clean.py --out /tmp/f1_rebuilt.py
cmp teams/01-data-a/spec_v1_1/clean.py /tmp/f1_rebuilt.py
python3 -m pytest teams/01-data-a/spec_v1_1/tests -q -p no:cacheprovider
python3 -m pytest teams/01-data-a/pipeline/tests/test_clean_job.py teams/01-data-a/jobs/2026-11-19-first-training/tests -q -p no:cacheprovider
python3 teams/01-data-a/tools/validate_f1_ligatures.py \
  --baseline /tmp/f1_baseline.py \
  --candidate teams/01-data-a/spec_v1_1/clean.py \
  --packs "$PACKS" \
  --gold teams/01-data-a/gold teams/02-data-b/gold \
  --sample-root "$SAMPLE" --out /tmp/f1_ligatures_validation.json
```

The validation script writes IDs, counts and hashes only. It compares both
cleaners on all supplied pack-sample documents and their gold IDs, then on a
stable approximately 1% selection (`sha256(doc_id) mod 100 == 0`) of the local
tokenizer sample, with the reported regression ID included explicitly. It
records mismatches against the sample manifest rather than treating changed
local files as canonical sample-v0. It also records candidate idempotence
findings; these alone do not establish which were present in the baseline.

## Validation results

- Rebuild: byte-identical to the candidate file and its SHA-256 above.
- Cleaner suite: **2,003 passed, 26 subtests passed**, 21.87 seconds
  ([log](cleaner_tests.txt)). This includes 42 new regression cases.
- Cleaner-job and production-job tests: **149 passed**, 42.57 seconds
  ([log](downstream_tests.txt)). The synthetic shard check uses the pinned G6
  baseline tokenizer in test mode; this is not a production p1536 run.
- All **19,000 documents in the 38 original samples**: identical old/new full
  cleaner outcomes. All **4,768 gold documents in 33 testable packs** retain
  identical outcomes; the shared F1 changes or drops zero gold documents.
- Raw full-cleaner gold statuses remain **29 PASS, 4 FAIL, 5 NOT_TESTABLE**.
  Existing failures: en-nemotroncc (2 changed), ind-te-sangraha-v (2 changed),
  math-finemath (1 changed, 1 dropped), sci-finepdfs (4 changed, 1 dropped).
  No gold IDs were removed and no existing failures are waived.
- The local tokenizer-sample snapshot has **86 parts / 1,311,680 rows**.
  The deterministic selection plus explicit regression check tested **13,062
  documents**. Only `24eb58a1f92356ad` changes: keep → fix, one additional
  `<EMAIL>` tag. None of the selected kept outputs changes on a second pass.
- **Snapshot limitation:** six local files differ from `sample_manifest.json`:
  train and heldout parts for cadj-commits, cadj-notebooks and cadj-stackexchange.
  All 86 part paths are present. Thus this is a local-snapshot comparison,
  not an authenticated rerun over every original tokenizer-sample document.
  Input hashes, missing-part checks, changed IDs and gold outcomes are in
  [validation.json](validation.json). Total comparison time: 168.427 seconds,
  including both cleaners, hashing and file reads; not a throughput benchmark.

This is a cleaner comparison, not a new end-to-end cleaning/dedup/F2/sharding
run or production validation. The five packs without gold remain NOT_TESTABLE.
Review, canonical-sample revalidation as required by TSAI, and an explicit
adoption/pin decision remain before production use.
