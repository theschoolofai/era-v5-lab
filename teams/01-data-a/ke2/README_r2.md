# KE2 request R2: held-out text per lane (English, code-adjacent, math, science)

**Size first:** English is 13.79 MB, within KE2's 5-20 MB per lane; **code-adjacent (4.21 MB), math (2.03 MB) and
science (0.84 MB) are under the 5 MB floor. Counting only the packs staged for the main run, English is 3.44 MB, so
all four lanes are under it** (see Limits). Sample v0 holds one held-out part per pack; corpus-v1's held-out split is
the top-up.

Requested by Team 4 (KE2) for Lab 5 design task 00 (spelling, new words, rare words): R2, "held-out text not in any
training shard (validation shards are fine), 5-20 MB per lane, `docs.parquet` with the verified language label", run
through the F2 check, with the licence column kept. This is Team 1's text lanes; code is R3 (`README_r3.md`), and the
Indic lanes are Team 2's (#923).

```
python -I teams/01-data-a/ke2/heldout_text.py --packs <folder with the raw sample-v0 packs> --out out/ke2_r2
```

Needs pyarrow, regex and the cleaner's pins (`tree-sitter==0.26.0`, `tree-sitter-language-pack==1.22.1`, `ftfy==6.3.1`,
as in `jobs/2026-11-19-first-training/requirements_pipeline.txt`). About 19 s on one core (Mac). `--packs` is the
course download (`<pack>/Part_N/`, `<pack>/Heldout/`) or a folder with `train/<pack>/` and `heldout/<pack>/`.

## What it gives

The held-out part of each of Team 1's ten text packs in sample v0 (the part the manifest lists for the held-out split,
checked by sha256 and row count). Each doc goes through these steps, with `heldout_code.py`'s helpers unchanged:

1. **Exact and near copies of train are left out.** Exact: a doc whose text equals a doc in the same pack's train
   parts (none were). Near: a doc that TSAI's dedup run on sample v0 puts in one group with a train doc (26 were),
   from `jobs/results/2026-11-14-dedup/dedup_groups.csv` (overlap #469, dedup #547; rules in
   `dedup/overlap_rules.py`): H1, equal after normalisation (1 of the 26, a one-word doc in en-nemotroncc), or H2,
   word 5-gram Jaccard computed exactly for every pair, at least 0.80 for the prose packs here (`en-*`, `sci-*`,
   `cadj-*`, with 50 words or more; the H2 matches here score 0.80 to 0.94) and at least 0.90 for math packs with the same
   numbers. R3 also leaves out near copies, with its own MinHash run on its three packs (none found).
2. **The pipeline's pinned cleaner** (`pipeline/clean.json`: `spec_v1_1/clean.py`, sha256 `b9e78f73…`, from #948,
   adopted for corpus-v1 in #973), unchanged.
3. **F2** (`spec_v1/run_f2.py`, G9's fingerprint set v2 `2826a3b8…`): G9's decontam check and canary strings.

| Lane | Pack | Held-out docs | In train | Near copy of train | Cleaner dropped | Cleaner fixed | F2 dropped | Docs | Text (UTF-8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| english | `en-dclm` | 608 | 0 | 1 | 17 | 73 | 0 | 590 | 3.21 MB |
| english | `en-fineweb-edu` | 732 | 0 | 0 | 6 | 11 | 0 | 726 | 3.44 MB |
| english | `en-nemotroncc` | 954 | 0 | 1 | 39 | 146 | 1 | 913 | 3.83 MB |
| english | `en-nemotroncc-synth` | 1,975 | 0 | 0 | 5 | 66 | 1 | 1,969 | 3.30 MB |
| code-adjacent | `cadj-commits` | 826 | 0 | 19 | 0 | 60 | 0 | 807 | 1.51 MB |
| code-adjacent | `cadj-notebooks` | 169 | 0 | 0 | 0 | 0 | 1 | 168 | 1.37 MB |
| code-adjacent | `cadj-stackexchange` | 409 | 0 | 4 | 0 | 0 | 1 | 404 | 1.34 MB |
| math | `math-finemath` | 312 | 0 | 1 | 32 | 84 | 0 | 279 | 1.23 MB |
| math | `math-megamath` | 169 | 0 | 0 | 17 | 20 | 1 | 151 | 0.81 MB |
| science | `sci-finepdfs` | 63 | 0 | 0 | 3 | 11 | 0 | 60 | 0.84 MB |
| **total** | | 6,217 | 0 | 26 | 119 | 471 | 5 | 6,067 | 20.88 MB |

One file per lane:

| File | Docs | Text (UTF-8) | `lang_label` | sha256 |
|---|---:|---:|---|---|
| `english/docs.parquet` | 4,198 | 13.79 MB | en 4,198 | `934e9cdb…` |
| `code-adjacent/docs.parquet` | 1,379 | 4.21 MB | code 975, en 404 | `be2cf58e…` |
| `math/docs.parquet` | 430 | 2.03 MB | en 430 | `3ebc5478…` |
| `science/docs.parquet` | 60 | 0.84 MB | en 60 | `dce65a71…` |

F2's 5 drops, one doc each: G5's held-out C4 item `c4-val-000026` (en-nemotroncc), MILU test items 18206
(en-nemotroncc-synth) and 7542 (math-megamath), an HLE test item (cadj-notebooks) and a SWE-bench Pro test item
(cadj-stackexchange). `results/r2/r2_summary.json` keeps their doc_ids and item ids (`item_ids`:
`benchmark:split:id`) only; the fingerprint set holds ids and hashes, so no benchmark text is committed. The 26 near
copies are listed there too (`near_train_docs`: doc_id, dedup group, train copies).

**v3 check (supplementary, 1 Dec).** F2 is pinned to v2. Team 9's set v3 (#909, merged at `b9419514`, set
`db85c9a0…`, 35 benchmarks: v2's 20 plus MATH, MMLU-Pro and 13 others) was run on the four released files (the
release tar, sha256 `550435c3…`, and each `docs.parquet` match the hashes above):

| Lane | Docs | v2 flagged | v3 flagged |
|---|---:|---:|---:|
| english | 4,198 | 0 | 0 |
| code-adjacent | 1,379 | 0 | 0 |
| math | 430 | 0 | **4** |
| science | 60 | 0 | 0 |

The 4 are math docs that share runs with MATH test items, which v2 does not fingerprint:

| doc_id | Pack | v3 items |
|---|---|---|
| `725e7e35774f7d2c` | `math-finemath` | `math:test:4256` |
| `ac9274f296892c69` | `math-finemath` | `math:test:3211` |
| `b625848c5d3498d8` | `math-finemath` | `math:test:829` |
| `f170dccc77af0948` | `math-megamath` | `math:test:2677`, `math:test:3443`, `math:test:3507` |

**Leave these 4 out** (filter on `doc_id`): the math lane goes from 430 to 426 docs, or from 151 to 150 with the
staged packs only. The released files are unchanged. Evidence, with ids and counts only, one file per lane:
`results/r2/v3/<lane>_v3_check.json`, written by `post_training/tools/v3_check.py` on main (merged set pinned since #1204):

```
M=b9419514d9dbf093cdd324cffa753ba97b99c652   # #909's merge commit
git archive $M teams/09-evaluation | tar -x -C <export>
python -s teams/01-data-a/post_training/tools/v3_check.py <export> $M <release>/ke2_r2/<lane>/docs.parquet teams/01-data-a/ke2/results/r2/v3/<lane>_v3_check.json
```

A check after the run (`heldout_checks.py`): no output doc's text or doc_id is in any train part of any of the 38
packs (1,430,307 docs), and no output doc is in a dedup group with a train doc.

```
python -I teams/01-data-a/ke2/heldout_checks.py --packs <raw sample-v0 packs> --docs out/ke2_r2 --out out/ke2_r2_checks
```

Columns: `doc_id, text, url, lang, lang_label, lane, pack_id, source, license, license_source`, sorted by pack_id, then
doc_id, zstd. `lang` is the pack's language from `approved_inputs.json`; `lang_label` is the label the pack itself
carries. Two runs gave byte-identical files.

## Limits

- **Size:** as in the first line. Sample v0 holds one held-out part per pack, and train parts are not held-out.
- **The language label is not a verified one.** It is the label the pack gives every doc (`code` for commits and
  notebooks, which is not a language; `en` for the rest), so `lang` and `lang_label` are equal in every row. No
  language-ID model was run here.
- **Four of the ten packs are not in the production selection** TSAI confirmed on 24 Nov
  (`jobs/2026-11-19-first-training/staged_packs_33.json`): `en-dclm`, `en-nemotroncc`, `en-nemotroncc-synth` and
  `math-finemath`. Their held-out text is not training text of the main run. Keeping only the staged packs (filter on
  `pack_id`) leaves english 726 docs (3.44 MB, `en-fineweb-edu`) and math 151 docs (0.81 MB, `math-megamath`);
  code-adjacent and science are all staged.
- **Source:** sample v0 (raw packs, cleaned here), not corpus-v1's shards. "Not in training" is checked against
  sample v0's train parts only; corpus-v1's train shards do not exist yet. TSAI's dedup run read the sample on the
  earlier #244 cleaning; doc_ids are the packs' own, so its groups carry over.
- **Corpus-v1 top-up needs a small change:** the script reads the sample-v0 manifest and stops if a pack has more than
  one held-out part, so a corpus-v1 run needs its manifest and a loop over parts.
- **`url` is empty for all 1,379 code-adjacent docs** (it is empty in the raw packs too). `cadj-commits` and
  `cadj-stackexchange` ask for attribution; `source`, `license` and `license_source` are in every row.
- **Licence:** the pack-level licence and its source from `approved_inputs.json`, in every row.

## Files

- In the repository: `ke2/heldout_text.py`, `ke2/heldout_checks.py`, `ke2/pack_r2_release.py`, the tests,
  `ke2/results/r2/r2_summary.json` and `heldout_checks.json` (no document text), the two run logs, and the v3 check
  per lane in `ke2/results/r2/v3/` (ids and counts only).
- Not committed (document text): the four `docs.parquet` in `out/ke2_r2/` (8.5 MB on disk), shared as
  `ke2_r2_heldout_text.tar`.
- **Download:** https://github.com/sourav-dhar/era-v5-lab/releases/tag/ke2-r2-v0 (`ke2_r2_heldout_text.tar`,
  8,581,120 bytes, sha256 `550435c33f9f312f449f160ed4e35eab58336b470f16caeab4eaaa5063329bc3`, packed by
  `pack_r2_release.py`, which gives the same bytes on every run; it holds the four
  `docs.parquet`, `r2_summary.json` and `heldout_checks.json`, and `SHA256SUMS` on the page lists each file). Each
  `docs.parquet`'s sha256 is also in `results/r2/r2_summary.json` (`lanes`). A release on a personal fork is temporary
  hosting (TSAI on #947): the asset stays until TSAI confirms its copy in the lab store.
