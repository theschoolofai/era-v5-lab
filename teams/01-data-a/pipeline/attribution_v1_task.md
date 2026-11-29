# Corpus attribution: attribution_v1

**Owner:** Vijay Patil (`patilvijay23`), Data A.
**Status:** task opened; builder and production evidence pending.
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

- `attribution_v1`: `doc_id`, `pack_id`, `url`, `source`, taken from the raw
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

The output encoding, partition layout and artifact paths will be recorded with
the builder once the actual inputs are available. No production table, counts
or hashes are claimed by this task document.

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
