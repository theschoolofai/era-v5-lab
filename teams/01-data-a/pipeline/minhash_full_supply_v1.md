# MinHash overlap at full supply: experiments for the design (D2, proposal)

D2 asks what to do when MinHash overlap does not fit. `passes_design_v1.md` section 4 answers it for corpus-v1 (worker
count against the 64 GiB envelope). This file measures what changes at full supply, about 5–8 billion documents. It
tests the three ways proposed in G1 to split the work:
1. split the LSH buckets by band-key range;
2. deduplicate within packs or languages first;
3. write band keys to disk and group them there.

**It changes no pipeline code.** `minhash_overlap.py` runs as it is on main. The scripts in `dedup/scale/` only measure
it. The design at the end is a proposal for Team 1 and TSAI.

## Inputs and method

- **Data:** cleaned tokenizer sample v0 (86 parts, 1,410,230 documents, cleaner `6a57276c`), and nested subsets of 1/8
  and 1/2 (the first rows of every part; `dedup/scale/make_subsets.py`). corpus-v1's figures come from the files TSAI
  returned (`passes_design_v1.md` section 6). Full-supply figures come from #959's `dataset_list.csv` at `fd2ce863`.
- **Code:** `minhash_overlap.py` at main `e5f2997b`, config as for corpus-v1 (128 hashes, 32 bands of 4,
  `max_bucket` 2000), 8 workers (`dedup/scale/e0_f*.json`).
- **Memory, two measures:**
  - **RSS** counts clean file-backed pages, such as signature or code-token files read through memory maps.
  - **Owned memory** leaves those pages out. `dedup/scale/footprint.py` reads it as the physical footprint on macOS
    (`proc_pid_rusage`), which is what these runs used, and as `RssAnon` on Linux (`/proc/<pid>/status`). A test
    checks the difference: reading a memory-mapped file raises RSS but not owned memory.
- **Hardware:** a MacBook Air (10 cores, 16 GiB), CPU only.

## Results

### E0: owned memory grows a little faster than documents; candidate pairs grow with the square

| Documents | Owned peak | RSS peak | Candidate pairs (32×4) | Pairs ≥0.80 | Wall time |
|---:|---:|---:|---:|---:|---:|
| 176,323 | 238 MiB | 380 MiB | 12,385 | 31 | 136 s |
| 705,139 | 679 MiB | 796 MiB | 160,989 | 534 | 459 s |
| 1,410,230 | 1,358 MiB | 1,354 MiB | 654,851 | 2,267 | 1,060 s |
| corpus-v1, 4,102,241 | not measured | 11,519 MiB | 6,168,339 | 270,222 | 5,640 s (16 workers) |

- **Owned memory** above the process's level after signing is about 0.7–0.95 KB per document, rising with size.
- **Pairs ≥0.80** is each run's `pairs_at_or_above` (verified word pairs).
- **Signing took 95% of the time.** It runs in the workers, which peaked at 0.23–0.58 GiB each.
- **Candidate pairs go up about 4× each time the documents double:** 1/2 → all is 4.07×. corpus-v1 is 2.9× the
  documents of the full sample and has 9.4× its pairs.
- **The rules stage is not reproduced.** corpus-v1's main process rose 6.7 GiB in it, which follows its 242K code
  candidate pairs (28K here). Whether that rise is owned memory or file pages is not measured at that scale.
- **Files:** `jobs/logs/2026-12-01-minhash-full-supply/e0_f*/`, and `e0_first_runs/` for the 1/8 and 1/2 signing
  times. Those first runs used an earlier sampler that recorded nothing.

### E5: band shape against candidate pairs and recall (same signatures, first bands × rows of the 128 hashes)

| Shape | Candidates at 176K / 705K / 1.41M | Found at ≥0.80 (each size) | ≥0.85 | ≥0.90 |
|---|---|---|---|---|
| 32×4 (main) | 12,385 / 160,989 / 654,851 | 100% / 100% / 100% | 100% | 100% |
| 25×5 | 1,675 / 24,315 / 99,397 | 100% / 100% / 100% | 100% | 100% |
| **21×6** | 720 / 10,422 / **42,459** | **100% / 100% / 100%** | 100% | 100% |
| 16×8 | 196 / 2,418 / 9,918 | 100% / 98.9% / 98.7% | 100% | 100% |
| 8×16 | 20 / 401 / 1,668 | 61% / 67% / 65% | 82% | 93% |

- **Recall is measured against the pairs 32×4 verified,** not against an exact all-pairs check. Exact copies are left
  out and both documents must be H1 representatives, as LSH sees them. At the full sample that is 2,247 pairs at ≥0.80.
- **Every shape still grows with the square of the documents.** In the 1/2 sample 95.5% of 32×4's candidates score
  below 0.50.
- **Files:** `e5_f*.json`.

### E1 and E3: options 1 and 3 on the full sample (1,410,151 eligible documents, 32×4)

| Method | Time | Candidate pairs | Disk | Owned memory above start | Memory bound |
|---|---:|---|---:|---:|---|
| `band_pairs` (main) | 15.2 s | 654,851 | | 121.2 MiB | about 64 B × eligible, per band |
| key ranges, K = 4 / 16 | 19.1 s / 49.5 s | identical to main | | 17.6 / 45.4 MiB | 16 B × eligible / K |
| spill to disk, P = 4 / 16 | 25.1 s / 26.7 s | identical to main | 722 MB | 55.0 / 42.5 MiB | 16 B × eligible / P |

- **The measured memory is noise at this size.** The whole stage is tens of MiB, and an earlier run of the same
  `band_pairs` measured +26.5 MiB. The bound is what grows. The 1/8 subset gives the same picture, with candidates
  identical in every case (`e1e3_f0.125/`).
- **At about 5–8B documents:** main's per-band arrays are about 0.3–0.5 TB. Spill with P = 64 bounds each file at about
  1.3–2 GB, with about 2.6–4 TB written over the 32 bands. Spill reads the signatures once per band; key ranges read
  them K times.
- **Files:** `e1e3_f1/`, `e1e3_f0.125/`.

### E2: option 2

- **Recall (E2a, corpus-v1's `overlap_matrix_counts.csv`):** of 1,323 documents with a cross-pack match, a split by pack
  would miss 1,323, and by language with cadj on its own 772. **By language with cadj joined to code it misses 2** (one
  pair, math-megamath and cadj-commits). Three groups (code+cadj, English, Indic) also miss 2. File: `e2a_recall.json`.
- **Group shares (E2c):** English (real, math, science) is **95.4%** of the counted documents in #959's dataset list,
  and English real alone is **89.0%**. The real shares are higher, since the Nemotron-CC v1 rows have no document
  estimate. So a language split leaves almost every document in one group. File: `e2c_shares.json`.

### E4: the document table

The table costs 429.6 B per document on the 1/2 subset. About 374 B of that is Python objects: the `doc_id`, `pack`,
`split` and `part` strings, the `ids` list and the `code_pos` dict. Integer-coded columns would cost about 60–80 B, which
is still about 0.3–0.6 TB at full supply. File: `e4_table_f0.5.json`.

## Projection to full supply (order of magnitude)

**Assumptions:** about 5.2B documents (#959's counted rows) to about 8B (tokens / 900). corpus-v1 is treated as a random
sample, so pairs scale as 1/s² ≈ 1.6M–3.8M.

| Measure | corpus-v1 | Full supply | As 8-byte keys |
|---|---:|---:|---:|
| Candidate pairs, 32×4 | 6.17M | about 1–2 × 10^13 | 80–190 TB |
| Candidate pairs, 21×6 | | about 0.6–1.5 × 10^12 | 5–12 TB |
| Candidate pairs, 16×8 | | about 1.5–3.5 × 10^11 | 1.2–2.8 TB |
| Pairs ≥0.80 | 270,222 | up to about 10^12 | |

- **The pairs line likely overstates.** Most of corpus-v1's pairs at that level are inside cadj-commits (272,714 in
  `overlap_by_pack.csv`, which also counts exact copies), and cadj-commits is 0.2% of the supply's tokens.
- **English is the better guide.** en-fineweb-edu has 221 pairs at ≥0.80 among 288K documents, which gives about
  6 × 10^10 pairs if English real behaves the same.
- **Datasets corpus-v1 lacks** (DCLM, Nemotron-CC) may overlap each other more than this.

## Proposal for the design (not implemented)

1. **Band shape 21×6, or 25×5.** Both found every pair at ≥0.80 here, with 15× (6.6×) fewer candidates than 32×4. This
   needs a check on corpus-v1's signatures first.
2. **Keep groups, not every pair.** Each bucket becomes connected components, or star edges to its first member, as
   `band_pairs` already does above `max_bucket`. Edges then stay at most one per document per band.
3. **Spill bucket keys to disk by key range (option 3),** or split them by key range (option 1). Both give exactly
   main's candidates. Spill reads the signatures once per band.
4. **A compact, integer-coded document table,** streamed or split across machines.
5. **Option 2 only for the small groups** (code with cadj, Indic). It does not help English.

## Not done

- Owned memory by stage, and whether corpus-v1's rules-stage rise is owned. That needs a Linux run
  (`RssAnon`/`RssFile`) or a stage-aligned sampler.
- Band shapes on corpus-v1's own signatures (4.1M documents).
- Recall against exact all-pairs Jaccard (the reference here is 32×4's verified pairs).
- The memory figures on Linux. [`dedup/scale/README_linux.md`](../dedup/scale/README_linux.md) gives the rerun of E0
  and E1/E3 on this input. The rules-stage question needs corpus-v1's 242K code candidates (this input has 28K), so it
  needs a run on corpus-v1's cleaned documents.

## Reproduce

From the repository root, with the cleaned sample under `out/data/f1`:

```
python3 -I teams/01-data-a/dedup/scale/make_subsets.py out/data/f1 out/data 0.125 0.5
python3 -I teams/01-data-a/dedup/scale/run_e0.py . teams/01-data-a/dedup/scale/e0_f1.json <log dir>
python3 -I teams/01-data-a/dedup/scale/e1_e3_bands.py . teams/01-data-a/dedup/scale/e0_f1.json main <out json>
python3 -I teams/01-data-a/dedup/scale/e1_e3_bands.py . teams/01-data-a/dedup/scale/e0_f1.json spill 16 <out json>
python3 -I teams/01-data-a/dedup/scale/e5_lsh_shape.py . teams/01-data-a/dedup/scale/e0_f1.json <out json>
python3 -I teams/01-data-a/dedup/scale/e2a_recall.py <corpus-v1 returned files> <out json>
python3 -I teams/01-data-a/dedup/scale/e2c_shares.py <#959 dataset_list.csv> <corpus-v1 returned files> <out json>
python3 -I teams/01-data-a/dedup/scale/e4_table.py . teams/01-data-a/dedup/scale/e0_f0.5.json <out json>
python3 -B -m pytest teams/01-data-a/dedup/tests/test_scale_experiments.py -q
```

`<out json>` goes in a folder outside the repository: E1/E3 mode `main` saves its candidate pairs next to it, as
`e1_main.keys.npy`. On Linux, follow [`dedup/scale/README_linux.md`](../dedup/scale/README_linux.md).
