# Corpus-v1 job amendment: cleaner pin and same-job validation

This is local validation for #973, amending the existing #599 job request; no new
production job was submitted or run. #718 and #728 previously amended the same
request. TSAI accepted cleaner `b9e78f73…` in #948 and required same-job train and
validation shards, fraction 1.0, in the review of #952.

Active scope SHA256:
`1e23375b6b84ac84ffff05bf017e735ea7877b4761d301ad131c75e46385adfb`.

## Validation setup

- Local branch: `g1-corpus-v1-job-pin-948`, starting at `a57e9ec3`.
- Prospective integration tree: `/tmp/pr973-integration`, the same base with #952
  at `8bcbc0f258952d6eab0dd28263c2b985812f6eda` applied, plus the #973 job changes.
  #952 was still unmerged when tested; its runtime changes are not included in #973.
- Python 3.12.12 from `/home/vijay/envs/llm/bin/python` on Linux.
- `job_tests.txt`: job tests on the branch without #952; the integration test
  explicitly skips because validation-shard support is absent: **48 passed,
  1 skipped**.
- `combined_tests.txt`: job, stage-argument, inventory, reconciliation,
  shard-runner and shard-pipeline tests in the prospective combined tree:
  **259 passed**, no skips. Warnings are the existing pytest plugin deprecation
  and multiprocessing fork warnings.

Commands, from each tree's root:

```bash
python -m pytest -q teams/01-data-a/jobs/2026-11-19-first-training/tests
python -m pytest -q teams/01-data-a/jobs/2026-11-19-first-training/tests teams/01-data-a/pipeline/tests/test_stage_args.py teams/01-data-a/pipeline/tests/test_inventory_check.py teams/01-data-a/pipeline/tests/test_reconcile_shards.py teams/01-data-a/shards/tests/test_run_shards.py teams/01-data-a/shards/tests/test_pipeline_shards.py
git diff --check
```

## Generated bundles and smoke run

`validation_summary.json` records metadata and hashes only:

- Fresh synthetic 38-pack and 33-pack manifests/inventories/configs use the
  active scope hash and `split: all` / fraction 1.0. The manifests record the
  split policy; inventory hashes bind to the generated manifest bytes.
- Old-scope manifests, stale split policies, heldout `not_sharded` expectations,
  missing splits and incompatible staged parts are rejected in the tests.
- The combined smoke uses six synthetic documents in four parts of one approved
  pack. All 63 pipeline checks pass, including inventory, real shard-file
  verification and reconciliation. Both train and validation shards share one
  cleaning-pipeline hash. The heldout parts exercise `written`, `empty` and
  `all_left_out`, with no `not_sharded` or `not_in_slice` outcome.
- The smoke adopts synthetic upstream clean/overlap/dedup fixtures and uses the
  existing fake F2. The raw ledger, shard writer/verifier and reconciliation run
  for real. It uses G6's cached baseline tokenizer under `any_tokenizer` and
  `dataset_version: test`; it does not claim a production p1536 rehearsal.

No raw documents, token payloads or model weights are committed. Production raw
inputs remain on TSAI's side: regenerate their bundles and confirm the final
execution revision/state with TSAI after #952 and #973 merge. Revalidate that
merged checkout before production, retain old logs as historical evidence, and
include validation sharding in the existing time/storage budget. B4's independent
leak check and D4 mixing remain separate work.
