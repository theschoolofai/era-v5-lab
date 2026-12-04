# R2 scale plan: signature files, the global job at about 1,200 parts, and how it shards

TSAI's review of #1298: "post a scale plan: signature file size per part, global LSH memory and time at about 1,200 parts,
and how the job shards if it does not fit one worker." Measured numbers are from this follow-up's evidence
(`jobs/logs/2026-12-04-r2-followup/`), today's path (`README_minhash_overlap.md`) and the full-sample figures reported in
the #1298 review; projections are labelled as such, and give ranges where one sample cannot pin a cost.

## 1. Signature file size per part (measured)

| Data | Documents | Cleaned Parquet | Signature files | Per document | Ratio |
|---|---:|---:|---:|---:|---:|
| en-fineweb-edu + math-finemath, both splits (`fwfm_signature_size.txt`) | 100,940 | 207.7 MB | 729.9 MB | 7.2 KB | 3.5x |
| All 38 packs of sample v0 (as reported in the #1298 review) | 1,432,487 | 1.8 GB | 7.8 GB | 5.4 KB | 4.3x |

Most of it is the word 5-gram hashes (8 bytes per word of cleaned text), kept so the global job never reads text; the
signatures themselves are 1 KB per document (128 x uint64). Prose-heavy packs sit at the top of the range, code and short
documents lower. **Per part: 5.4 to 7.2 KB x documents per part.**

| Documents per part | Per part | 1,200 parts |
|---:|---:|---:|
| 16.9k (sample v0 mean, held-out parts included) | 91 to 122 MB | 110 to 146 GB |
| 30k (sample v0 train parts) | 162 to 216 MB | 194 to 259 GB |
| 50k | 270 to 360 MB | 324 to 432 GB |
| 100k | 540 to 720 MB | 648 to 864 GB |

## 2. The global job at about 1,200 parts (projected from measured costs)

Measured (one process, 2-vCPU container):

| Run | Documents | Candidates (word + code, 32x4) | Peak memory | Time |
|---|---:|---:|---:|---:|
| R2, en-fineweb-edu + math-finemath | 100,940 | 2,915 | 410 to 592 MB (runs differ) | 17.9 s cold (16.8 s reading 729.9 MB: about 43 MB/s); 1.6 to 2.1 s with the files in the page cache |
| R2, 5-pack subset | 213,398 | 453,384 + 7,465 | 1,062 MB | 9.6 s |
| Today's path, all 38 packs (`README_minhash_overlap.md`) | 1,432,487 | 646,651 + 27,352 | 2.0 GB main + 1.5 GB worker | |
| R2 at 21x6, en-fineweb-edu + math-finemath | 100,940 | 309 (9.4x fewer, same 11 drops) | 477 MB | 1.6 s (page cache) |

What the projection uses:
- **Memory per document: 1.5 to 5 KB.** The small R2 runs give 4 to 6 KB including the interpreter's fixed cost; today's
  path on 1.43 M documents gives about 1.4 KB in its main process. The R2 job has not yet been measured at 1.43 M, so the
  range stays wide (next step below).
- **Memory per candidate: about 1 KB** (subset: +435 MB in the verify stage for 460,849 candidates).
- **Candidates per document: 0.47 to 2.2** at 32x4 (all 38 packs: 0.47; the code-heavy subset: 2.2). Candidates follow
  how many near copies the data holds, not the square of the documents: 6.7x the documents (subset to sample) gave 1.4x
  the candidates. 21x6 divides them by about 9 (one measurement), at a recall of 0.998 at Jaccard 0.80 (32x4: 1.0).
- **Compute: about 19 us per document** (load, H1, LSH, dedup) **and 12 us per candidate** (exact Jaccard and rules),
  both from the R2 subset run, with its files in the page cache.
- **Reading: 43 MB/s**, the cold run above. The job reads every byte of the signature files once (each file's sha256 is
  checked against its `.json`), so the read time is the signature size over the disk's rate.

| Documents per part | Documents (1,200 parts) | Bands | Candidates | Peak memory | Compute, one process | Reading the signature files at 43 MB/s |
|---:|---:|---|---:|---:|---:|---:|
| 16.9k | 20 M | 32x4 | 9 to 44 M | 40 to 145 GB | 0.15 to 0.25 h | 0.7 to 0.95 h (110 to 146 GB) |
| | | **21x6** | 1 to 5 M | **31 to 106 GB** | 0.1 h | |
| 30k | 36 M | 32x4 | 17 to 78 M | 71 to 258 GB | 0.25 to 0.45 h | 1.25 to 1.7 h (194 to 259 GB) |
| | | 21x6 | 2 to 8 M | 56 to 188 GB | 0.2 h | |
| 50k | 60 M | 32x4 | 28 to 130 M | 118 to 430 GB | 0.4 to 0.75 h | 2.1 to 2.8 h (324 to 432 GB) |
| | | 21x6 | 3 to 14 M | 93 to 314 GB | 0.35 h | |
| 100k | 120 M | 32x4 | 56 to 260 M | 236 to 860 GB | 0.8 to 1.5 h | 4.2 to 5.6 h (648 to 864 GB) |
| | | 21x6 | 6 to 28 M | 186 to 627 GB | 0.7 h | |

So **memory is the hard limit, and reading the signature files takes longer than the compute.** At the cold rate
measured here (43 MB/s, one process on this container's disk) one pass over the files takes about 1 h at 20 M documents
and up to 5.6 h at 120 M; a faster disk, or the sharded stages reading parts in parallel, divides that. On a 64 GiB worker with 21x6 the one-process job fits **about 13 M documents at
5 KB each, or up to about 44 M at 1.5 KB each**; 1,200 sample-sized parts (20 M) are inside that range, not safely below
it. Until the per-document cost is measured at scale, the plan is: one worker up to about 10 M documents, the sharded job
(section 3) beyond. The first step is to run R2's global job on the full sample's signature files (1.43 M documents, 7.8
GB), which pins the per-document memory and tells whether 20 M needs sharding at all.

The signing cost is inside the cleaning pass: about 1.5 ms per prose document and up to about 16 ms per code document
(Pygments) per core, divided over the clean workers. Reading and signing one 53.6k-document part peaks at 518 MB (272 MB
without signing; 1,135 MB before this follow-up spooled the hashes to disk), at about 13% more signing CPU
(`clean_pass_memory.txt`).

These are estimates from one sample: a corpus with more near copies (DCLM, Nemotron-CC) has more candidates per document,
and large buckets of common boilerplate are capped by `max_bucket` (star edges). The largest single pack (en-dclm, about
3.1 B documents) is far past any one-worker size.

## 3. How the job shards when it does not fit one worker

Every stage reads the same per-part signature files and writes the same drop list; each stage processes one bucket or one
group of pairs at a time, so memory is set by the bucket size, not the corpus. Stage 5's jobs are set by the candidate
pairs (millions), not by the 720k possible part pairs at 1,200 parts. P (the number of buckets) is chosen from the
measured sizes so each bucket fits the worker's budget (for example 4 GB).

| Stage | Reads | Does | Holds in memory |
|---|---|---|---|
| 1. Signatures | the cleaned part, in the clean pass | as now (this PR) | one document |
| 2. H1 | each part's `sha` | writes (sha, part, row) to P files by sha prefix; sorts each file; groups, star edges, one representative per group | one bucket |
| 3. LSH | each part's `.sig.npy`, band by band | writes (band key, part, row) to P files by key hash; sorts each; same-key runs give candidate pairs (star edges past `max_bucket`), written to Q files by hash(a, b) | one bucket |
| 4. Pair dedup | the Q pair files | sort-unique each file; expand H1 representatives | one file |
| 5. Verify and rules | pairs sorted by (part a, part b), cut into jobs of about equal pair counts | maps the `.wsh.npy` and `.code.npy` of the parts a job's pairs touch: exact Jaccard, number digests, code tokens, v1's rules | the mapped parts' hash files (memory-mapped, read as needed) |
| 6. Clusters and drop list | qualifying pairs | compact ids for documents in pairs only; union-find; dedup.py's rules 0 to 4; `drop_list.csv` | documents in pairs |

**Stage 6's memory.** Rule 1 (licence) drops whole packs' train documents, so it is written part by part without
holding anything. The clusters hold only documents in qualifying pairs (at most twice the pairs): measured, qualifying
pairs are 0.01% of the documents on en-fineweb-edu + math-finemath (11 for 100,940) and 1.1% on the code-heavy subset
(2,378 for 213,398). At 120 M documents that is up to about 1.3 M pairs, so at most 2.6 M documents in pairs; with dedup.py's rules in Python at
about 1 KB each, about 2.6 GB. A corpus with far more near copies is handled by splitting stage 6 by connected component:
union-find on compact integer arrays (about 50 bytes per document in a pair, 0.6 GB for 12 M), then the survivor rules
per component as independent jobs, since rules 0 to 4 decide within one cluster.

**Temporary disk.** Per stage, at N documents (the signature files themselves, 5.4 to 7.2 KB per document, are inputs and
are not counted):

| Stage | Written | Bytes | At 20 M docs | At 120 M docs |
|---|---|---|---:|---:|
| 2. H1 | (sha, part, row) per document | 40 B per document | 0.8 GB | 4.8 GB |
| 3. LSH, one band at a time | (band key, part, row) per document for that band; deleted once its pairs are out | 16 B per document | 0.3 GB | 1.9 GB |
| 3. LSH, all bands at once (not planned) | the same for every band | 16 B x bands per document (21x6: 336 B) | 6.7 GB | 40 GB |
| 3 to 4. Candidate pairs | (part, row) x 2 per pair, before and after dedup | 16 B per pair; **estimate**: 0.05 to 2.9 pairs per document at 32x4, taken from the two small runs (4,796 band pairs for 100,940 documents; 621,194 for 213,398), about 6.7x fewer at 21x6 (one run); not measured at scale | up to 0.9 GB | up to 5.6 GB |
| 5. Qualifying pairs | pair, rule, similarity | about 40 B per pair | small | about 0.05 GB |

Run band by band, the job needs **under 10 GB of scratch disk at 120 M documents**, next to the signature files (650 to
860 GB at that size). Each sort is per bucket, so it needs about twice one bucket in memory or scratch, set by P.

Pair ids become (part, row), 16 bytes, so nothing overflows (#1143 review point 1). Each stage is a list of independent
jobs (one per bucket or part pair), resumable per job like the clean job, so it runs on one machine one bucket at a time or
spread over many. Proof of equivalence: on the sample and on corpus-v1, the sharded job's drop list must be byte-identical
to the one-worker job's.

The scope decision cuts the size of each job before any of this: within-pack or per-language dedup (as FineWeb-2) runs one
job per group, and every group but English is far below one worker's limit. That decision is TSAI's (asked in G1, 3 Dec).

## What exists now and what comes next

| Piece | State |
|---|---|
| Per-part signature files in the clean pass; one-worker global job; byte-identical to today's path | merged (#1298) |
| Review fixes: number digests for every document, cleaned-manifest check (complete run, each part once), re-sign changed parts, kept_split, spooled hashes (cleaned up on every failure and on resume), rows_per_band (21x6 on 128-hash files), checked re-read inputs, versions, re-read counts | this PR |
| R2's global job on the full sample's signature files (1.43 M documents): per-document memory at scale, and 21x6 against 32x4 there (the same drop list, or which documents differ: 21x6's recall check) | next, before sizing the first run or adopting 21x6 |
| Sharded global job (stages 2 to 6 above) | next step (R2b), once the scope and the first run's size are known |
