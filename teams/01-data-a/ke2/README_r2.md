# KE2 request R2: held-out text per lane (English, code-adjacent, math, science)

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
checked by sha256 and row count). Each doc goes through the same three steps as R3, with `heldout_code.py`'s helpers
unchanged:

1. **Exact match with train:** a doc whose text equals a doc in the same pack's train parts is left out (none were).
   A wider check after the run (`heldout_checks.py`, below): no output doc's text or doc_id is in any train part of
   any of the 38 packs (1,430,307 docs).
2. **The pipeline's pinned cleaner** (`pipeline/clean.json`: `spec_v1_1/clean.py`, sha256 `d275556e…`), unchanged.
3. **F2** (`spec_v1/run_f2.py`, G9's fingerprint set v2 `2826a3b8…`): G9's decontam check and canary strings.

| Lane | Pack | Held-out docs | In train | Cleaner dropped | Cleaner fixed | F2 dropped | Docs | Text (UTF-8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| english | `en-dclm` | 608 | 0 | 17 | 73 | 0 | 591 | 3.21 MB |
| english | `en-fineweb-edu` | 732 | 0 | 6 | 11 | 0 | 726 | 3.44 MB |
| english | `en-nemotroncc` | 954 | 0 | 39 | 146 | 1 | 914 | 3.83 MB |
| english | `en-nemotroncc-synth` | 1,975 | 0 | 5 | 66 | 1 | 1,969 | 3.30 MB |
| code-adjacent | `cadj-commits` | 826 | 0 | 0 | 61 | 0 | 826 | 1.55 MB |
| code-adjacent | `cadj-notebooks` | 169 | 0 | 0 | 0 | 1 | 168 | 1.37 MB |
| code-adjacent | `cadj-stackexchange` | 409 | 0 | 0 | 0 | 1 | 408 | 1.37 MB |
| math | `math-finemath` | 312 | 0 | 32 | 89 | 0 | 280 | 1.23 MB |
| math | `math-megamath` | 169 | 0 | 17 | 22 | 1 | 151 | 0.81 MB |
| science | `sci-finepdfs` | 63 | 0 | 3 | 11 | 0 | 60 | 0.84 MB |
| **total** | | 6,217 | 0 | 119 | 479 | 5 | 6,093 | 20.96 MB |

One file per lane:

| File | Docs | Text (UTF-8) | `lang_label` | sha256 |
|---|---:|---:|---|---|
| `english/docs.parquet` | 4,200 | 13.79 MB | en 4,200 | `76a2d802…` |
| `code-adjacent/docs.parquet` | 1,402 | 4.29 MB | code 994, en 408 | `357b51c8…` |
| `math/docs.parquet` | 431 | 2.04 MB | en 431 | `c6fc1b67…` |
| `science/docs.parquet` | 60 | 0.84 MB | en 60 | `dce65a71…` |

F2's 5 drops, one doc each: G5's held-out C4 item `c4-val-000026` (en-nemotroncc), MILU test items 18206
(en-nemotroncc-synth) and 7542 (math-megamath), an HLE test item (cadj-notebooks) and a SWE-bench Pro test item
(cadj-stackexchange). Their doc_ids and item ids are in `results/r2/r2_summary.json`. F2's `items` are item ids
(`benchmark:split:id`): the fingerprint set holds ids and hashes only, so no benchmark text is committed.

Columns: `doc_id, text, url, lang, lang_label, lane, pack_id, source, license, license_source`, sorted by pack_id, then
doc_id, zstd. `lang` is the pack's language from `approved_inputs.json`; `lang_label` is the label the pack itself
carries. Four runs (the last after the code changes in review) gave byte-identical files.

## Limits

- **Size: English 13.79 MB is in the 5-20 MB range; code-adjacent (4.29 MB), math (2.04 MB) and science (0.84 MB) are
  under 5 MB.** Sample v0 holds one held-out part per pack, and train parts are not held-out. Corpus-v1's held-out
  split, when it lands, is the top-up.
- **The language label is not a verified one.** It is the label the pack gives every doc (`code` for commits and
  notebooks, which is not a language; `en` for the rest), so `lang` and `lang_label` are equal in every row. No
  language-ID model was run here.
- **Four of the ten packs are not in the production selection** TSAI confirmed on 24 Nov
  (`jobs/2026-11-19-first-training/staged_packs_33.json`): `en-dclm`, `en-nemotroncc`, `en-nemotroncc-synth` and
  `math-finemath`. Their held-out text is not training text of the main run. Keeping only the staged packs (filter on
  `pack_id`) leaves english 726 docs (3.44 MB, `en-fineweb-edu`) and math 151 docs (0.81 MB, `math-megamath`);
  code-adjacent and science are all staged.
- **Source:** sample v0 (raw packs, cleaned here), not corpus-v1's shards. "Not in training" is checked against
  sample v0's train parts only; corpus-v1's train shards do not exist yet.
- **Corpus-v1 top-up needs a small change:** the script reads the sample-v0 manifest and stops if a pack has more than
  one held-out part, so a corpus-v1 run needs its manifest and a loop over parts.
- **Cleaner pin:** `d275556e…` is the pin on main. The single cleaner fix in review (#948, new pin `b9e78f73…`) changes
  some math docs (DA-B4-001), so R2 should be rebuilt after it merges (one command, about 19 s).
- **`url` is empty for all 1,402 code-adjacent docs** (it is empty in the raw packs too). `cadj-commits` and
  `cadj-stackexchange` ask for attribution; `source`, `license` and `license_source` are in every row.
- **Licence:** the pack-level licence and its source from `approved_inputs.json`, in every row.
- **Near copies of train docs: 26 docs, all with their train copies on dedup's remove list.** TSAI's 15 Nov dedup run
  on sample v0 (overlap #469: MinHash word Jaccard 0.80 or more; dedup #547) groups 26 of these docs with 29 train docs
  of the same pack: cadj-commits 19, cadj-stackexchange 4, and one each in en-dclm, en-nemotroncc and math-finemath.
  Dedup's rule 0 removes all 29 train copies and keeps the held-out docs, so in deduplicated training text they have
  no near copy. KE2 can drop the 26 (doc_ids in `results/r2/heldout_checks.json`) if it measures against sample v0's
  train text before dedup. None of R3's code docs is in such a group.

```
python -I teams/01-data-a/ke2/heldout_checks.py --packs <raw sample-v0 packs> --docs out/ke2_r2 --out out/ke2_r2_checks
```

## Files

- In the repository: `ke2/heldout_text.py`, `ke2/heldout_checks.py`, their tests, `ke2/results/r2/r2_summary.json`
  and `heldout_checks.json` (no document text), and the two run logs.
- Not committed (document text): the four `docs.parquet` in `out/ke2_r2/` (8.6 MB on disk), shared as
  `ke2_r2_heldout_text.tar`.
- **Link:** <to be added, with R1's and R3's>
