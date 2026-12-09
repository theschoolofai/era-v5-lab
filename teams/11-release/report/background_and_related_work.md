# Run report: Background and Related Work (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** Release, with Data A, Tokenizer, KE2, Architecture and Post-training
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Background and Related Work

The ERA V5 lab of The School of AI (TSAI) builds on published work and on the lab before it. This section names that
work and describes each method in general terms. It keeps a clear line between what others published and what this
lab adds. It does not describe the design of the model. TSAI publishes the design with the release.

### The previous lab

The ERA V4 lab of TSAI trained a model and published its run report at https://lightninglm.theschoolofai.in/. This
report follows the shape of that report. [text: Release writes what the V5 lab keeps from the V4 lab, and what it does
differently, after TSAI approves the comparison]

### Training data

#### Source preparation and onboarding

Data A catalogued candidate sources with their access terms, stated licences and estimated supply.
For selected candidates, Data A mapped source fields and tested conversion on bounded samples.
The trials used [Apache Parquet](https://parquet.apache.org/docs/file-format/) for converted parts.

#### Cleaning and normalisation

[text: waiting for Data A]

#### Exact and near-duplicate detection

Training text can hold the same document more than once. A page can be copied to several sites, or a source can be released in several versions.
This part describes the methods that Data A built and tested to find such copies.
Training Data records which of them the streamed run applies.

Data A implemented exact matching on hashed, normalised text.
Documents are exact copies when a standard cryptographic hash of their normalised text is equal.
The normalisation removes control characters and folds case, [Unicode compatibility forms](https://www.unicode.org/reports/tr15/) and white space.
It is used for matching only, and the stored text does not change.

For near copies, Data A compared the sets of overlapping word windows, called shingles, of the documents in a pair.
The Jaccard similarity of a pair is the number of shingles in both documents, divided by the number of shingles in either.
Broder defined the resemblance of a pair of documents in this way, and introduced the MinHash sketch that estimates it.
Data A set a threshold for each family of documents: prose, code and mathematics.
Code is compared on lexer tokens. Mathematics must also match its numbers. A pair that mixes families must pass the rules of both.
Prose below a minimum length is matched exactly only.

Comparing every pair of documents exactly does not scale to the full corpus. TSAI ruled on 23 Nov 2026 that it is not to be run at that scale. Data A therefore also implemented MinHash sketches and locality-sensitive hashing (LSH).
LSH splits each sketch into bands. A pair becomes a candidate when any band of their sketches is equal.
See [On the Resemblance and Containment of Documents](https://www.cs.princeton.edu/courses/archive/spring13/cos598C/broder97resemblance.pdf), [Approximate Nearest Neighbor: Towards Removing the Curse of Dimensionality](https://dspace.mit.edu/entities/publication/5351a372-aa4f-46f1-946a-7eb422f243cf) and [Mining of Massive Datasets](http://www.mmds.org/).
MinHash and LSH only choose candidates. The exact Jaccard similarity and the rules above decide every pair.
On a cleaned sample, the first band setting found every qualifying pair that the exact method found. The count of pairs is [number: waiting for TSAI].
A later setting that cut the number of candidates missed a qualifying pair, and the document of that pair was still removed through its cluster. The drop list was the same.

Qualifying pairs are joined into clusters, and a priority list picks the survivor of each cluster.
The list prefers a held-out copy first.
Then it prefers a copy in a pack, the set of files from one source dataset, with a usable licence.
After that it prefers a copy with a source address and the longer copy.
The pack order breaks any tie that remains.
Data A's code never rewrites the data. It writes a remove list and a log, so each removal can be reversed.

Data A later moved the sketches into the cleaning pass. Each part writes its signature files, and one global job reads only those files and writes one drop list.
No shard is rewritten. The shard step or the loader leaves out the listed documents.
A sharded version of the global job splits the work by signature bucket and by lane, a data category such as web text or code.
So no step holds the whole corpus in memory. The sharded job removes near copies within each lane and exact copies across all lanes. In the form built, its jobs run on one machine.
Data A tested these jobs on parts of a sample, on the full sample and on small rehearsal stores.
The sizes for a full first run are estimates and not measurements at scale.

Other published pipelines also remove repeated text across documents.
CCNet hashes each normalised paragraph. It drops the paragraphs that the shards it compares against already hold ([CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data](https://arxiv.org/abs/1911.00359), Deduplication section).
The third Llama generation removes lines that repeat more often than a set limit within large buckets of documents.
It also applies global MinHash to remove near-duplicate documents ([the Llama technical report, The Herd of Models](https://arxiv.org/abs/2407.21783), Web Data Curation section).
Data A's global job works at the level of whole documents.

A translation shares no hash and almost no word windows with its source, so these methods cannot find it.
Data A built a separate cross-language method. It finds candidates with the multilingual sentence encoder [LaBSE](https://arxiv.org/abs/2007.01852) and confirms a pair by aligning sentences.
Data A checked the encoder on known translation pairs before it used the method.
The November batch corpus is an earlier corpus that the lab built in one batch job in November.
There, removal was switched on for the Hindi and English pair only, where a train document translates a held-out one.
Other language pairs were reported, not removed.

#### Tokenisation and shard writing

Data A stores the training text as token ids in binary shards. Published projects use similar layouts.
This part describes them and says where the lab's shard format differs.

The Tokenizer part of this section covers the tokenizer methods. The shard writer takes the ids from the tokenizer or, in dictionary mode, from the dictionary encoder.

Open projects store token ids in flat binary files with an index of the sequences.
The [indexed dataset of Megatron-LM](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/datasets/indexed_dataset.py) keeps a data file and an index file.
That index holds the number of tokens per sequence, the byte offsets of the sequences and the document boundaries.
The lab's shards use the same general plan: a flat file of ids and a separate index of document starts.
The index uses the [NumPy `.npy` format](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html).
The lab keeps one metadata row per document in an [Apache Parquet](https://parquet.apache.org/docs/file-format/) file. These rows hold ids and counts and no text.

Training can join documents into fixed-length sequences in more than one way.
[Ding and others (2024)](https://arxiv.org/abs/2404.10830) study the truncation that this joining causes and propose best-fit packing.
[Zhao and others (2024)](https://arxiv.org/abs/2402.13991) study causal masking across joined documents and propose intra-document masking.
The shard writer chooses neither method. It keeps whole documents and their boundaries, so the loader can apply either one.
The method of the main run is **[text: waiting for TSAI]**.

The lab's shards also carry records that let a reader check how they were made.
Each shard header holds the hash of the tokenizer or dictionary that made its ids. Each shard has a manifest with file hashes.
The manifest also holds the hash of the raw input part and of the cleaning record, which names the cleaner.
The writer lists the id of every document it leaves out. A verifier checks the shards against these records.
Training Data describes these checks.

#### Streaming, provenance and verification

The pipeline that Data A and Data B built processes the training data as a stream of parts. Each worker keeps on its local disk only the part it processes and the next part.
A part is one source file, or a range of row groups of a large [Apache Parquet](https://parquet.apache.org/docs/file-format/) file.
A queue lists the parts. A worker downloads a part, converts it, cleans it, writes its shards and uploads the result to object storage.
Then the worker deletes its local copy. Data B built the stream orchestrator. Data A built the per-part cleaning and shard stages and the checks that follow the stream.

The orchestrator records the state of each part.
A worker claims a part with a claim that expires, and renews the claim while it works.
A part is finished only when its done marker exists, and the worker writes the marker last, after the upload is read back.
A part without a marker starts again from its download, and an interrupted download resumes with an HTTP range request.
For a finished part, a worker deletes the raw files only after each uploaded object, read back from the store, matches its recorded checksum.

A store guard keeps data from reaching the wrong place.
Each queue line carries a worker class, and the store path must match that class.
The stages file lists the output names that may be uploaded. A part fails if it has any other file, or a file with the same hash as a raw download.

Provenance means that every output can be traced to its input.
For each part, Data A's shard stage writes a part manifest. It holds the hash of the raw part and the hashes of the cleaner and its configuration.
It also holds the rows in and out, the drops by rule and the hashes of the tokenizer files. These hashes are the part's pins.
The done marker repeats the pins and the counts, and it holds a fingerprint of the part, the stage commands and the code that ran.
A run refuses a part whose manifest names a pin other than the approved one.
Every streamed part is cleaned with the configuration pinned for the run of record, so each part manifest holds the same configuration hash.
The manifest also records each stage that did not run. A benchmark check that was not run is recorded as `not run by decision`.
A completed part is published under a key that names its attempt, and the marker is created only if none exists.
So a worker that lost its claim cannot change a completed part. The loader reads only the objects that the marker lists.

After the stream, Data A's checks cover the store as a whole.
A store check reads the queue and the done markers. It confirms that every queued part is done and uploaded, and that nothing extra is uploaded.
It confirms that the pins are the approved ones and that row and token counts balance.
It also confirms that every uploaded file has its recorded hash.
A read-back from object storage compares the hash of every uploaded object and of each done marker.
One cleaned part per pack is kept, and its shards are checked again against it.
One script runs these steps in order and stops at the first failure. It writes one receipt.
The receipt records `s3_verified` only when the read-back passed on object storage. Only that state counts as a handover.

These checks show that what was uploaded matches what each stage recorded. They do not show that the text is right or that the sources are the intended ones.
Data A tested them on small rehearsal stores, and the object-storage read-back against a local stand-in for object storage.
The stream rehearsal used a different configuration from the run of record. Training Data states which of them ran on the executed run.

The public data sources and their licences are in Training Data and in Licence and Attribution.

### Tokenizer

The Tokenizer team froze the tokenizer p1536 for training. [text: Tokenizer writes this. The published tokenizer
methods that the frozen tokenizer builds on, in general terms, with the papers they come from]

### The model

[text: waiting for TSAI. Architecture and KE2 write this part after TSAI publishes the model design, because the
related work points to the design]

### Post-training

The Post-training team's code covers supervised fine-tuning (SFT), reinforcement learning (RL) and Deletion Tuning.
Others published each of these methods before this lab began.

Supervised fine-tuning adapts a base language model to follow instructions and structured chat formats by training on prompt and response examples.
Published instruction-tuning work established this stage as the standard bridge from pre-training to assistant behaviour: [FLAN](https://arxiv.org/abs/2109.01652) and [InstructGPT](https://arxiv.org/abs/2203.02155).
In this lab, SFT also tests forgetting on held-out pre-training slices alongside chat turn closure.

Reinforcement learning with verifiable rewards (RLVR) updates a model using automated checks, such as unit tests for code or exact graders for maths.
Group-relative policy optimisation scores multiple completions per prompt without a separate critic network.
The lab's loop implements [GRPO](https://arxiv.org/abs/2402.03300), [Dr. GRPO](https://arxiv.org/abs/2503.20783), [RLOO](https://arxiv.org/abs/2402.14740) and [GSPO](https://arxiv.org/abs/2507.18071).
Each method normalises rewards across completions from the same prompt and updates the policy toward higher-scoring responses.
Published RL reports also study stability controls, such as keeping routing parameters fixed or replaying rollout paths during policy updates.

Deletion Tuning ([The Surprising Effectiveness of Deleting Weights in LLM Post-Training](https://arxiv.org/abs/2611.10866)) adapts a pretrained model by learning binary weight masks over linear layers.
During training, continuous gate logits modulate weights smoothly, and at evaluation time the hard mask bakes directly into standard linear layers.
This lab ports the official code repository ([agentic-learning-ai-lab/deleting-weights](https://github.com/agentic-learning-ai-lab/deleting-weights), pinned commit `94f0340e`) alongside full-parameter fine-tuning so both methods can be compared directly.

### Position of this work

[text: Release writes this last, after each team's part is in and TSAI publishes the model design. It says what is
prior work and what is new to this lab]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Each owner team writes its part in place of its `[text: ...]` line, or sends the text to Release.
2. Release edits each part for style only, and sends the edit back to the writer.
3. The lead of each owner team gives an OK on its part in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Opening and the previous lab | Release | `report/report_outline.md` (the V4 run report as the model for the shape) | Release: yes |
| Training data | Data A | [Source inventory](../../01-data-a/supply/README.md), [onboarding](../../01-data-a/onboarding/README.md) and [deduplication design](../../01-data-a/dedup/dedup_design_v1.md) | Data A: no |
| Tokenisation and shard writing | Data A | [Shard format](../../01-data-a/shards/shard_format_v1.md), [shard writer](../../01-data-a/shards/shard_writer.py), and the published sources linked in the text | Data A: no |
| Tokenizer | Tokenizer | `report/report_outline.md` (claim table: the frozen tokenizer p1536, approved at Gate 3) | Tokenizer: no |
| The model | Architecture, KE2 | Waits until TSAI publishes the model design ([TSAI review on #1023](https://github.com/theschoolofai/era-v5-lab/pull/1023#pullrequestreview-6103258935)) | Architecture: yes (placeholder only); KE2: no |
| Post-training | Post-training | `teams/10-post-training/README.md`, `teams/10-post-training/rl-loop/README.md`, `teams/10-post-training/dt/README.md` | Post-training: no |
| Position of this work | Release | Written last | Release: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
