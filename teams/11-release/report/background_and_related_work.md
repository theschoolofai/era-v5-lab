# Run report: Background and Related Work (first draft)

**Date:** 7 Dec 2026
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

Data A implemented exact matching on hashed, normalised text.
It also implemented MinHash sketches for document similarity and locality-sensitive hashing (LSH) to find candidate pairs.
See [On the Resemblance and Containment of Documents](https://www.cs.princeton.edu/courses/archive/spring13/cos598C/broder97resemblance.pdf) and [Approximate Nearest Neighbors](https://dspace.mit.edu/entities/publication/5351a372-aa4f-46f1-946a-7eb422f243cf).
Training Data records which stages the streamed run used.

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

[text: waiting for Data A]

The public data sources and their licences are in Training Data and in Licence and Attribution.

### Tokenizer

The Tokenizer team froze the tokenizer p1536 for training. [text: Tokenizer writes this. The published tokenizer
methods that the frozen tokenizer builds on, in general terms, with the papers they come from]

### The model

[text: waiting for TSAI. Architecture and KE2 write this part after TSAI publishes the model design, because the
related work points to the design]

### Post-training

The Post-training team's code covers supervised fine-tuning (SFT), reinforcement learning (RL) and Deletion Tuning.
Others published each of these methods. [text: Post-training writes this. Each method in general terms, with the
paper it comes from]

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
6. TSAI approves this pull request before the G11 lead merges it.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Opening and the previous lab | Release | `report/report_outline.md` (the V4 run report as the model for the shape) | Release: yes |
| Training data | Data A | [Source inventory](../../01-data-a/supply/README.md), [onboarding](../../01-data-a/onboarding/README.md) and [deduplication design](../../01-data-a/dedup/dedup_design_v1.md) | Data A: no |
| Tokenisation and shard writing | Data A | [Shard format](../../01-data-a/shards/shard_format_v1.md), [shard writer](../../01-data-a/shards/shard_writer.py), and the published sources linked in the text | Data A: no |
| Tokenizer | Tokenizer | `report/report_outline.md` (claim table: the frozen tokenizer p1536, approved at Gate 3) | Tokenizer: no |
| The model | Architecture, KE2 | Waits until TSAI publishes the model design ([TSAI review on #1023](https://github.com/theschoolofai/era-v5-lab/pull/1023#pullrequestreview-6103258935)) | Architecture: yes (placeholder only); KE2: no |
| Post-training | Post-training | `release/public_repo/PLAN.md` (what the Post-training folder holds) | Post-training: no |
| Position of this work | Release | Written last | Release: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
