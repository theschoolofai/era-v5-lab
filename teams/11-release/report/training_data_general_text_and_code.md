# Run report: Training Data: General Text and Code (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** Data A, with Evaluation
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Training Data: General Text and Code

### Source inventory and selection

Data A's source inventory recorded existing packs and additional candidates, with their access terms, stated licences and estimated supply.
A pack is the set of files that Data A takes from one source dataset.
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

As configured, the streamed run applies no deduplication. This section states what the configuration applies, what it leaves out and what follows.

The cleaning step is set to run with MinHash switched off. The decision of 7 Dec 2026 records this ([#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)).
The cleaner writes no MinHash signature files, and the batch overlap job is skipped.
The decision record gives its reasons: it judges the corpus sources clean, and the signatures cost time and memory in the clean stage.
It also names the cost. Without signatures there is no global drop list.
The shard writer reads the cleaned parts directly. There is no remove list, and the loader gets no drop list.
Provenance records overlap, deduplication and apply as `minhash_disabled`, with an empty drop-list hash.

The streamed run also applies no cross-language matching.
TSAI decided on 4 Dec 2026 that the global drop list covers exact and near copies only ([#1415](https://github.com/theschoolofai/era-v5-lab/pull/1415)).
The Hindi and English removal belongs to the November batch corpus, an earlier corpus that the lab built in one batch job in November. It does not apply to the streamed run.

Exact copies, near copies and translations can therefore remain in the corpus.
They can also sit on both sides of the split between training and validation.
A validation document with a copy in training can make the validation loss look better than on unseen text. The size of this effect is unmeasured.
The per-source caps allow a source to be read more than once in training ([#1406](https://github.com/theschoolofai/era-v5-lab/pull/1406)).
Those repeat reads come from the caps. They are not copies that a matching step found.

A related check is also off. The shard stage runs with `--no-f2`, which switches off the benchmark check (F2), under a separate decision of 4 Dec 2026 ([#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392)).
In this mode the shard writer records the benchmark check as `not run by decision` in each part manifest, with an empty fingerprint-set hash.
So this pipeline does not measure benchmark hits. The report marks them as unmeasured, not as zero.
Any check that Evaluation runs on the training data is reported with its own scope [text: waiting for Evaluation].
Survivor loss is a kept copy that the benchmark check later removes.
It does not apply, because the run forms no duplicate groups and writes no benchmark drop report.

Data A's leak check (task B4) compares the train shards with the validation shards.
It looks for the same document, the same token ids and the same normalised text. It does not look for near copies.
On a small test corpus it found no leak, and it found a leak that Data A planted.
Whether B4 ran on the executed shards is [text: waiting for TSAI].

Data A built and tested the following methods. The streamed run applies none of them.
In the table, a lane is a data category, such as web text or code.

| Method | What Data A built | Tested on | Streamed run |
|---|---|---|---|
| Exact copies | A hash of normalised text, compared across packs and splits | An early sample of the packs, called sample v0 | Not applied |
| Near copies | Shingle similarity with rules for prose, code and mathematics | Sample v0 | Not applied |
| MinHash and LSH | Candidate pairs from sketches, decided by the exact rules | Sample v0 | Off by #1582 |
| Global drop list | One drop list from signature files, with no shard rewritten | Parts of sample v0 and a rehearsal store | No signatures, so no list |
| Sharded global job | Near copies within a lane and exact copies across lanes | The full sample and rehearsal stores | Not run |
| Cross-language matching | Sentence encoder candidates, confirmed by sentence alignment | Known translation pairs and the batch corpus | Not applied |
| Benchmark check | A runner for Evaluation's fingerprint check, one part at a time. It reuses an earlier output only when the input, set, code and output hashes match ([#1323](https://github.com/theschoolofai/era-v5-lab/pull/1323)) | The batch corpus and sample parts | Not run by decision |

On sample v0, the exact and near methods removed [number: waiting for TSAI] documents.
On the train parts of an earlier cleaning of sample v0, the MinHash version gave the same remove list as the exact version.
The sharded job gave the same drop list as the single-machine job on the full sample.
These are tests of the methods on a sample. They are not results on the corpus.
The sizes of a sharded run at full corpus scale are estimates and not measurements at scale.

Which stages ran, and whether any signature file or drop list exists, is in the executed manifests and the finish receipt.
They are [text: waiting for TSAI].

### Tokenisation and sharding

[text: waiting for Data A]

### Streaming and committed artefacts

The run reads each source part, writes its shards and uploads them. A queue lists the parts.
For each part, the stages are these: convert the source file, clean it, write and verify the shards, keep a sample, and upload.
The converter writes the part with a claim that records its row count, byte count and hash. The clean stage checks the part against that claim. It cleans every part with the one configuration pinned for the run of record, so the configuration hash is the same for all parts ([#1385](https://github.com/theschoolofai/era-v5-lab/pull/1385)).
Data B's converter for Hugging Face Hub files reads and writes Parquet in batches of rows. In a memory check, its peak did not grow with the file size ([#1490](https://github.com/theschoolofai/era-v5-lab/pull/1490)).
Before this change, reading one large file at once peaked at [number: waiting for TSAI] of memory.
A large file can also be split by row groups into several parts, and each part is named by its range.

The shard stage uses `--no-f2`. Each streamed part gets a block of shard numbers, so parts of one pack never write the same shard id ([#1422](https://github.com/theschoolofai/era-v5-lab/pull/1422)).
The upload comes last. The worker writes the done marker only after every uploaded object reads back with its recorded checksum.

A committed part is what its done marker lists. The marker names each object by key, size and hash, and it records the pins and the counts of the part.
The objects of a part are its shard files, shard manifests, quality reports, shard summary, processing record and part manifest.
A part also includes a dump of each shard. For one part per pack, the kept cleaned part is uploaded too.
A file that no marker lists is not read. The loader and the token ledger take their object keys from the markers, as the [stream guide](https://github.com/theschoolofai/era-v5-lab/blob/main/teams/02-data-b/pipeline/stream_v1.md) describes.
With MinHash off, no signature file is written, so none is committed.

The stream and the checks after it cover the following. Each check is merged and tested.

| Check | Where it runs | What it covers |
|---|---|---|
| Part claim | Clean stage | The converted part matches its recorded rows, bytes and hash |
| Shard verification | Worker, before upload | Shard files, headers, indexes and hashes, and the first and last document of each shard |
| Upload read-back | Worker, after upload | Each uploaded object matches its checksum before the raw files are deleted |
| Pins | Worker and store check | The cleaner, configuration, tokenizer, dictionary and encoder hashes are the approved ones |
| Store check | After the stream | Every queued part is done and uploaded, and nothing extra. Counts balance and file hashes match |
| Sample check | After the stream | The shards of one cleaned part per pack match that part |
| Object storage read-back | After the stream | Every uploaded object and done marker is read back and compared. With MinHash off, it writes nothing to object storage. |
| Finish receipt | After the stream | One record of the steps, with `status` and `completion` |

The finish script runs the store check, the sample check and the read-back in order, and it stops at the first failure.
With MinHash off, it skips the global dedup, the reconcile, the stamp and the stamped check. The receipt records each as skipped, with the reason.
Only a receipt with `status` `complete` and `completion` `s3_verified` counts as a handover to Performance, the team that runs the loader.
The loader runs with no drop-list setting, so it leaves out no document of the committed store.
The full check of every shard against its cleaned part is skipped, by the decision of 7 Dec 2026 ([#1546](https://github.com/theschoolofai/era-v5-lab/pull/1546)).
Each worker already verifies its shards before the upload. The sample check covers one part per pack.

The rehearsals ran on small stores with earlier configurations. The stream rehearsal of 4 Dec 2026 ([#1405](https://github.com/theschoolofai/era-v5-lab/pull/1405)) ran with the earlier cleaner and with MinHash on.
That is a different configuration from the run of record, which has MinHash off ([#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)).
They show that the steps work. They do not show the outcome of the executed run.
The executed queue, the committed manifests, the store-check report, the sample-check result and the finish receipt are [text: waiting for TSAI].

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
