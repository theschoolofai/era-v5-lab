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

The shard writer turns one cleaned part into token shards that the training loader reads.
In the streamed run the benchmark check (F2) does not run, by decision, so the writer reads the cleaner's output.
F2 is the Evaluation team's check that drops a document when it shares a run of words with a benchmark item. The Deduplication part records which duplicate removal the run applies. The writer removes no duplicates.
It reads each part in batches that are bounded by the bytes of text, so the memory it needs stays bounded.
Before it writes, the writer checks the chain from the part back to its raw file. The streaming part describes that chain.

#### Tokenizer settings

The writer takes the vocabulary size, the end-of-document (EOS) id and the tokenizer's sha256 as required arguments.
No tokenizer value is fixed in the code, so a change of tokenizer needs a new run configuration and no code change.
The writer refuses a tokenizer file with a different hash or vocabulary size.
It also refuses a file whose token at the EOS id is not named `<|endoftext|>`.
Only test runs may skip these checks, and their shards carry the dataset version `test`.
The writer has a file mode, which takes one tokenizer file. Tests and the pipeline's batch job use it.
It also has a dictionary mode, which the streamed shard stage is configured to use. There the ids come from the dictionary and its encoder program, and the writer appends the EOS id.
The writer then decodes each document with a pinned byte table and checks that the text comes back. The encoder runs its own round-trip check as well.
The Tokenizer section describes the tokenizer and the dictionary.
The values used for the main run are **[text: waiting for TSAI]**.
The dictionary, encoder and byte-table hashes of the executed run are **[text: waiting for TSAI]**.

#### Encoding and document boundaries

Each document ends with one EOS id. The writer adds no beginning-of-document token and no language tag.
The normaliser is part of the tokenizer files, so the writer applies none of its own.
The writer never splits a document across shards. It does not pack documents into fixed-length samples either.
The sequence length is a training setting, so the same shards serve any length. The index file marks where each document starts, for document masking.
Each shard holds one pack and one split, so the loader can set mixture weights by choosing shards.

#### Token storage and indexing

Each shard has these files:

| File | Content |
|---|---|
| `.bin` | A fixed-size header, then the token ids as unsigned 32-bit integers, read by the Performance team's loader |
| `.idx.npy` | The start offset of each document, then the total token count |
| `.docs.parquet` | One row per document: id, source part and row, token count, character count and byte counts. It holds no text |
| `.dump.md` | A readable summary of the shard: file hashes, header, counts and the documents left out. It holds no text |
| `.json` | The manifest: hashes, counts, pack, language, script, domain, capability lane, licence, tokenizer hash and writer commit |
| `.quality_report.json` | Counts and document ids left out, and the upstream drops. It holds no text |

The header holds the sha256 of the tokenizer, or of the dictionary in dictionary mode, so a shard shows which one made it.
The writer puts the hash into unused header slots after the Performance team's own shard function has written the header.
The header version does not change, because the Performance team's loader reads only the first slots and the size.
Every part record in the run summary also holds the hash. In dictionary mode the manifest records the dictionary and encoder hashes as well.
The manifest also records the hash of the raw input part and the hash of the cleaning record. That record names the cleaner's sha256.
The manifest never changes after the writer writes it.
The metadata keeps the byte length of the cleaned text before normalisation. The Evaluation team uses it as the bits-per-byte denominator.
The writer fills a shard up to a token budget of **[number: waiting for TSAI]**. It then opens the next shard with the document that did not fit.
Shard ids run on across the parts of a pack. The writer writes each manifest last, so a stopped run restarts from the parts that finished.

#### Documents the writer leaves out

The writer leaves out a document for one of these reasons. It counts each one and lists the document ids in the quality report.
A part with no document to write gets no shard, so there is no empty shard.

| Reason | Meaning |
|---|---|
| Key | A credential pattern matches. This backstop covers keys only. The cleaner owns the policy on other personal data |
| Empty | The text encodes to no tokens |
| Special | A special id appears inside the text, for example from a literal special-token string |
| Round trip | Decoding the ids does not give the normalised text |
| Oversize | The document alone exceeds the shard token budget, or its text exceeds a byte limit that bounds encoder memory |
| Not in slice | A held-out document outside the validation slice. This applies only when a run sets a slice fraction below one |

On the executed run, the count of documents left out, by reason, is **[number: waiting for TSAI]**.

#### Shard-level validation

The writer, the verifier and two further checks each validate the shards.

The writer checks each shard after it writes it. It reopens the `.bin` with the loader's reader and checks the sizes against the manifest.
It checks that the index agrees with the manifest and that the header holds the tokenizer hash.
It also checks that every id is below the vocabulary size. The only special id in a shard is the EOS at the end of each document.

Data A's verifier checks the shards again from the files on disk, not from the run summary alone.
It recomputes the file hashes and checks the index, the metadata and the pack fields against the pack table.
It names a header hash that differs from the manifest's, and a non-zero slot after the hash.
It also names a part record whose hash differs from its shards' hash.

In the streamed run, each worker verifies its shards before it uploads them. It also re-encodes the first and last document of each shard.
The full comparison of every shard with its cleaned part is skipped. It runs on one part per pack, the first part by id.

Data A also built two further checks. The reconcile step accounts for every document of the final data as written or left out. The streamed run with MinHash off skips it.
The leak check reads only the shards and fails if a validation document also appears in a train shard. Whether it ran on the executed shards is **[text: waiting for TSAI]**.
The leak check does not replace the benchmark contamination checks, which the contamination section describes.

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
| Tokenisation and sharding | Data A | [Shard format](../../01-data-a/shards/shard_format_v1.md), [shard writer](../../01-data-a/shards/shard_writer.py), [shard verifier](../../01-data-a/shards/verify_shards.py) and [leak check design](../../01-data-a/shards/leak_check_design.md) | Data A: pending |
| Contamination checks | Data A, Evaluation | [Streamed data card](../../01-data-a/data_card_v1.md) and [held-out leakage design](../../01-data-a/shards/leak_check_design.md) | Data A and Evaluation: pending |

- [ ] Team leads reviewed the draft text.
- [ ] Release checked the text and evidence.
- [ ] TSAI approved the text and any reported numbers.
