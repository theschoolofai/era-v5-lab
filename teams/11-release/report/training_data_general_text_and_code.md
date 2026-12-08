# Run report: Training Data: General Text and Code (first draft)

**Date:** 8 Dec 2026
**Owner of this section:** Data A, with Evaluation
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Training Data: General Text and Code

### Source inventory and selection

Data A's source inventory recorded existing packs and additional candidates, with their access terms, stated licences and estimated supply.
The inventory grouped sources by domain and marked where candidate material might overlap with existing packs.
These estimates informed source selection. Corpus composition uses the sources and splits confirmed by the run records.

### Source onboarding and admission

For selected candidates, Data A recorded source revisions where available and mapped source fields to the text and metadata used by the converter.
Bounded pilots tested conversion and proposed cleaning rules on samples.
The pilot evidence describes candidate readiness. Source selection, acquisition, cleaner adoption, production execution and training admission each require a recorded decision.

The streamed queue uses source file lists, a source registry and caps by data category.
The sealed admission record ties admitted parts to that queue.
The committed records identify which of those parts produced corpus outputs.
The list of sources, revisions and subsets admitted for the main run is [text: waiting for TSAI].

### Cleaning and quality validation

[text: waiting for Data A]

### Deduplication

[text: waiting for Data A]

### Tokenisation and sharding

[text: waiting for Data A]

### Streaming and committed artefacts

[text: waiting for Data A]

### Evaluation contamination checks

[text: waiting for Data A and Evaluation]

### Corpus composition

The composition table uses committed shard manifests for the executed queue.
It reports the train and validation splits separately. Token totals include end-of-document markers. Content-token totals have a separate field.

| Measure | Train | Validation |
|---|---|---|
| Admitted sources, revisions and selected subsets | [text: waiting for TSAI] | [text: waiting for TSAI] |
| Documents written | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Shards committed | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Stored shard bytes | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Tokens including end-of-document markers | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Content tokens, where available | [number: waiting for TSAI] | [number: waiting for TSAI] |
| Token totals and shares by source, data category and language label | [number: waiting for TSAI] | [number: waiting for TSAI] |

### Limitations

Source labels describe the collection. An individual document can differ from its source label.
The onboarding trials cover bounded samples. Coverage and findings for the executed run are [text: waiting for TSAI].

---

## Review record (remove before publishing)

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Inventory and onboarding | Data A | [Source inventory](../../01-data-a/supply/README.md) and [candidate evidence](../../01-data-a/onboarding/results/README.md) | Data A: pending |
| Admission and composition | Data A | [Streamed data card](../../01-data-a/data_card_v1.md) and [stream admission](../../02-data-b/pipeline/stream_v1.md) | Data A: pending |
| Cleaning, deduplication, shards and streaming | Data A | [Streamed data card](../../01-data-a/data_card_v1.md) and [runbook](../../01-data-a/pipeline/RUNBOOK_streamed_run.md) | Data A: pending |
| Contamination checks | Data A, Evaluation | [Streamed data card](../../01-data-a/data_card_v1.md) and [held-out leakage design](../../01-data-a/shards/leak_check_design.md) | Data A and Evaluation: pending |

- [ ] Team leads reviewed the draft text.
- [ ] Release checked the text and evidence.
- [ ] TSAI approved the text and any reported numbers.
