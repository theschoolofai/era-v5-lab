# Run report: Training Data: General Text and Code (first draft)

**Date:** 9 Dec 2026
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

The streamed run applies no deduplication. This section states what the run applies, what it leaves out and what follows.

The cleaning step runs with MinHash switched off. The decision of 7 Dec 2026 records this ([#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)).
The cleaner writes no MinHash signature files, and the batch overlap job is skipped.
The decision record gives its reasons. The corpus sources are clean, and the signatures cost time and memory in the clean stage.
It also names the cost. Without signatures there is no global drop list.
The shard writer reads the cleaned parts directly. There is no remove list, and the loader gets no drop list.
Provenance records overlap, deduplication and apply as `minhash_disabled`, with an empty drop-list hash.

The streamed run also applies no cross-language matching.
TSAI decided on 4 Dec 2026 that the global drop list covers exact and near copies only ([#1415](https://github.com/theschoolofai/era-v5-lab/pull/1415)).
The Hindi and English removal belongs to the November batch corpus. It does not apply to the streamed run.

Exact copies, near copies and translations can therefore remain in the corpus.
They can also sit on both sides of the split between training and validation.
The per-source caps allow a source to be read more than once in training ([#1406](https://github.com/theschoolofai/era-v5-lab/pull/1406)).
Those repeat reads come from the caps. They are not copies that a matching step found.

Other checks depend on deduplication.
The shard stage runs with `--no-f2` under the decision of 4 Dec 2026 ([#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392)).
In this mode the shard writer records the benchmark check as `not run by decision` in each part manifest, with an empty fingerprint-set hash.
So this pipeline measured no benchmark hits, and the report does not count them as zero. Evaluation's own checks are in the Evaluation section.
Survivor loss does not apply, because deduplication produced no groups and the benchmark check produced no drop report.

Data A's B4 check compares the train shards with the validation shards.
It looks for the same document, the same token ids and the same normalised text. It does not look for near copies.
On a small test corpus it found no leak, and it found a leak that Data A planted.
Whether B4 ran on the executed shards is [text: waiting for TSAI].

Data A built and tested the following methods. The streamed run applies none of them.

| Method | What Data A built | Tested on | Streamed run |
|---|---|---|---|
| Exact copies | A hash of normalised text, compared across packs and splits | An early sample of the packs, called sample v0 | Not applied |
| Near copies | Shingle similarity with rules for prose, code and mathematics | Sample v0 | Not applied |
| MinHash and LSH | Candidate pairs from sketches, decided by the exact rules | Sample v0 | Off by #1582 |
| Global drop list | One drop list from signature files, with no shard rewritten | Parts of sample v0 and a rehearsal store | No signatures, so no list |
| Sharded global job | Near copies within a lane and exact copies across lanes | The full sample and rehearsal stores | Not run |
| Cross-language matching | Sentence encoder candidates, confirmed by sentence alignment | Known translation pairs and the batch corpus | Not applied |
| Benchmark check | Evaluation's fingerprint set, run on each part | The batch corpus and rehearsal stores | Not run by decision |

On sample v0, the exact and near methods removed [number: waiting for TSAI] documents.
The MinHash version gave the same remove list as the exact version.
The sharded job gave the same drop list as the single-machine job on the full sample.
These are tests of the methods on a sample. They are not results on the corpus.
The sizes of a sharded run at full corpus scale are estimates and not measurements at scale.

The executed manifests and the finish receipt show which stages ran.
They also show that no signature file and no drop list exist. They are [text: waiting for TSAI].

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
