# Corpus attribution: attribution_v1

**Owner:** Vijay Patil (`patilvijay23`), Data A.
**Status:** builder implemented and hardened; local validation refreshed. TSAI production execution pending. Dataset revision disposition implemented per TSAI's 1 December ruling.
**Production job owner:** Kunal (`kunal2016`); lead acceptance: Vijay Patil.
**Decision:** TSAI's 29 November 2026 ruling, recorded here by the Data A lead.
**Due:** no specific deadline stated in the ruling.

## Problem and decision

Corpus-v1 staging kept four columns: `doc_id`, `text`, `pack_id` and `lang_label`.
The staged parts do not contain `url` or `source`, and there is no side manifest
for those fields yet. TSAI confirmed that the raw packs retain both fields and
that `doc_id` joins each staged document back to its raw row.

Data A will build one side table, `attribution_v1`, for every document that
survives into the corpus-v1 shards. It records the source credits for
StarCoderData's attribution-required rows and for web text.

This work does not block training and does not change the corpus-v1 shards.
For corpus-v2, staging will retain `url` and `source` in the parts.

## Deliverables

- `attribution_v1`: `doc_id`, `pack_id`, `url`, `source`, `dataset`, `dataset_revision`,
  `licence`, `licence_source`, taken from the raw
  packs for the documents selected by the actual run's ledger and written
  shard inventory.
- A SHA-256 for each delivered table file, with a manifest if the table is
  partitioned, and total and per-pack row counts reconciled to the run ledger.
- A reproducible build command, input revisions and file hashes, reconciliation
  report and log. Record the actual run identity; sample evidence is separate.
- A small corpus-v2 staging change that retains `url` and `source`, with a
  check that both fields survive staging and a note of the new schema.

## Build and validation plan

1. Obtain the actual corpus-v1 run ledger, shard manifests/document maps,
   reconciliation outputs and raw-pack inventory with hashes. Confirm the
   execution revision and input identity before choosing documents.
2. Select documents actually written into shards. The ledger's `final = kept`
   alone is insufficient: the shard writer can leave a document out. Use the
   ledger-to-shard reconciliation and document maps to identify the written set,
   covering both train and validation shards produced by the run.
3. Join the selected documents to their raw rows using `pack_id` and `doc_id`.
   Preserve the raw `url` and `source` values. Report missing fields, null values,
   missing matches and conflicting or duplicate matches explicitly; do not invent
   attribution or silently discard unmatched documents. Resolve these findings
   before declaring the record complete.
4. Check that the table contains exactly the written document set, with one row
   per document and no documents dropped by cleaning, deduplication, F2 or the
   shard writer. Reconcile total and per-pack counts against the ledger's
   written subset and shard document maps. Account separately for ledger-kept
   documents left out by the writer.
5. Deliver the table, hashes, counts, command and reconciliation evidence through
   the run's artifact channel. Keep raw data out of Git; commit the builder,
   checks, documentation and count/hash evidence.
6. Implement and validate the corpus-v2 staging change separately from the active
   corpus-v1 run. Retain all existing required fields and their values.

The [builder](attribution_v1.py) writes a sorted, Zstandard-compressed Parquet side table
only after validation passes. A new output directory is mandatory; failed builds retain
JSON diagnostics without a deliverable Parquet. Reconciliation is mandatory and its
shard-summary, manifest and document-map hashes must match the current run.
The expected run defaults to `first-training-v1`; samples require an explicit
`--expected-run-id` override, and missing or different run IDs fail before raw reads. Raw reads
use an explicit frozen inventory (file paths, pack IDs, row counts and SHA-256), with
required metadata checks and bounded Arrow batches. Identical duplicates fail the
exactly-one-match contract. Required credit metadata and unique approved pack definitions
are checked. Missing URLs use TSAI's approved `not in source data` placeholder.

The [production request](../jobs/2026-12-01-attribution-v1.md) records the invocation,
resource sizing and acceptance targets. [Historical D3 evidence](../jobs/logs/2026-11-30-attribution-v1-sample/README.md)
and [fresh hardening validation](../jobs/logs/2026-11-30-attribution-v1-hardening/README.md)
are separate from actual production acceptance. No production attribution table or hash
is claimed. TSAI ruled on 1 December that all 38 unavailable source revisions are recorded
as `not in source data`. The builder writes that literal into each affected row's
`dataset_revision`; available revisions are preserved. The pinned input manifest retains
its original nulls, and the summary records the disposition and affected packs.
Corpus-v2 metadata retention belongs in a separate follow-up PR.

## Completion tracking

- [x] Batch 1: require reconciliation and matching input hashes; validate raw inventory
  and credit fields; reject all duplicate joins; publish only passing builds; add regressions.
- [x] Batch 2: complete attribution and shard-reconciliation regression evidence,
  script hash and job paths, and implementation review preparation.
- [ ] Deferred D3 refresh (Kunal): rerun with original shard/raw inputs and a reviewed frozen
  inventory when available. Inputs are absent locally; historical evidence remains labelled.
  Explicitly deferred from implementation review, with regressions covering the current builder. Synthetic fake metadata provides no
  throughput evidence. This does not establish real-data acceptance.
- [ ] Batch 3 (TSAI/Kunal): confirm original untrimmed raw availability and frozen inventory;
  execute the job; return summary, console log and artifact location.
- [ ] Batch 4 (Vijay/G10/G11): verify counts, artifact SHA-256 and per-row revision disposition;
  hand off reviewed licence/release evidence and close corpus-v1 acceptance.
- [ ] Batch 5 (separate PR): retain staging URL/source for corpus-v2, add preservation/schema
  tests, verify downstream compatibility, and merge the follow-up.

PR #1047 covers implementation approval and the executable job request. Actual corpus-v1
results belong in a results PR; production execution alone need not hold implementation approval.

## Acceptance checklist

- [ ] Builder and reproducible invocation reviewed.
- [ ] Actual raw inputs, ledger and shard inventory identified and hashed.
- [ ] Written documents match attribution rows exactly; per-pack and total counts
  reconcile, with no missing or ambiguous raw-row joins.
- [ ] Missing/null attribution findings resolved or explicitly dispositioned by
  TSAI, with affected counts recorded.
- [ ] Table files and SHA-256/count evidence delivered and reviewed.
- [ ] Corpus-v2 staging retains both fields and passes its preservation check.

## Existing contracts

- [Ledger](ledger.py): per-document stage decisions and final-part locations.
- [Shard reconciliation](reconcile_shards.py): the ledger-to-written-shard check,
  including documents kept by the pipeline but left out of shards.
- [Pipeline guide](README.md): run manifests, stage adoption and reconciliation.
- [Shard format](../shards/shard_format_v1.md): shard manifests and document maps.
