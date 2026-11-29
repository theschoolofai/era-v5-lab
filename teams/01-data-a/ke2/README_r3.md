# KE2 request R3: held-out code with identifiers (Python, JS/TS, C++)

**Size first: about 3.3–3.6 MB per language (10.16 MB for all three), short of the 10–20 MB per language asked.**
Sample v0 holds one held-out part per pack, and train parts are not held-out; corpus-v1's held-out split is the top-up
(the same commands rerun on it). No held-out doc is an exact or near copy of a train doc.

Requested by Team 4 (KE2) for Lab 5 design task 00 (spelling, new words, rare words): R3, "code with identifiers
(Python, JS/TS, C++; names like x_velocity), held-out, 10-20 MB per language", run through the F2 check, with the licence
column kept.

```
python -I teams/01-data-a/dedup/minhash_overlap.py --config teams/01-data-a/ke2/r3_near_dup.json
python -I teams/01-data-a/ke2/heldout_code.py --packs <folder with the raw sample-v0 packs> --out out/ke2_r3 \
    --near-dups out/ke2_r3_nd/overlap
```

The first command needs the 9 raw parts (3 held-out, 6 train) laid out under `out/ke2_r3_nd/inputs/<split>/<pack>/`
as the config says; `heldout_code.py` refuses an overlap run that did not read every one of them (by sha256). Needs
pyarrow, regex, the cleaner's pins (`tree-sitter==0.26.0`, `tree-sitter-language-pack==1.22.1`, `ftfy==6.3.1`, as in
`jobs/2026-11-19-first-training/requirements_pipeline.txt`) and the overlap's (`dedup/requirements_overlap.txt`).
The overlap took 36 min on 4 workers (Windows; signatures are 99% of it); `heldout_code.py` about 30 s on two cores.
On Windows (a virtual environment), run them as `python`; elsewhere `python3` also works.

## What it gives

The held-out part of each of `code-python`, `code-js-ts` and `code-cpp` in sample v0 (the part the manifest lists for
the held-out split, checked by sha256 and row count). Each doc goes through, in order:

1. **Exact and near copies of train:** a doc whose text equals a doc in the same pack's train parts is left out, and so
   is a doc in a qualifying pair with any train doc in `dedup/minhash_overlap.py`'s run (`r3_near_dup.json`: the
   production settings, 128 hashes in 32 bands of 4, seed 20261122, and dedup's rules: code token Jaccard ≥ 0.85 with
   both ≥ 20 nonblank lines). **None were.** The run read all 254,991 docs of the three packs (252,426 train, 2,565
   held-out); its 23 qualifying pairs are all train × train, and the highest Jaccard it verified between a held-out
   and a train doc is 0.66. Its summary, matches and counts are in `results/r3/near_dup/`, and `r3_summary.json`
   records the summary's sha256 (`e8c0a7ba…`).
2. **The pipeline's pinned cleaner** (`pipeline/clean.json`: `spec_v1_1/clean.py`, sha256 `b9e78f73…`, the corpus-v1
   pin of #973; the first run used the earlier pin `d275556e…` and gave byte-identical files), unchanged, so
   the text looks like training text (for example StarCoder's `<reponame>`/`<filename>`/`<gh_stars>` lines are removed).
3. **F2** (`spec_v1/run_f2.py`, G9's fingerprint set v2 `2826a3b8…`): G9's decontam check and canary strings. There is no
   separate decontam or canary run; F2 is that check.

| File | Held-out docs | In or near train | Cleaner dropped | Cleaner fixed | F2 dropped | Docs | Text (UTF-8) | sha256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `code__python/docs.parquet` | 718 | 0 | 17 | 413 | 1 | 700 | 3.28 MB | `6fe42e91…` |
| `code__js-ts/docs.parquet` | 1,234 | 0 | 89 | 638 | 3 | 1,142 | 3.25 MB | `b33ca970…` |
| `code__cpp/docs.parquet` | 613 | 0 | 6 | 430 | 1 | 606 | 3.63 MB | `f327453d…` |
| **total** | 2,565 | 0 | 112 | 1,481 | 5 | 2,448 | 10.16 MB | |

F2's 5 drops are SWE-bench Live test items (3 docs) and two of G5's held-out JS items. `r3_summary.json` keeps their
doc_ids and the matched item ids only (`item_ids`, G9's references such as `swe_bench_live:test:<id>`): the fingerprint
set holds item references and hashes (`fingerprints/v2/MANIFEST.json`: `<item_ref>\t<hash> …`; `fpset.py` reports
`self.refs[idx]`), so no benchmark text is committed. Compound identifiers (an inner `_` as in `x_velocity`, or a lower-to-upper step as in `xVelocity`):
17,765 distinct in Python, 16,634 in JS/TS, 24,242 in C++.

Columns: `doc_id, text, url, lang, lane, pack_id, source, license, license_source`, sorted by doc_id, zstd. `url` is
StarCoder's repo/path of the file, the attribution its licence asks for. Two runs give byte-identical files.

## Limits

- **Size:** see the first lines.
- **Source:** sample v0 (raw packs, cleaned here), not corpus-v1's shards.
- **Licence:** the pack-level licence of `approved_inputs.json` ("per-file permissive Stack licences; attribution
  required"). The packs carry no per-file licence; `url` names each file's repository for that.
- **Near copies** are found down to dedup's thresholds; a doc that shares less (Jaccard below 0.85 for code) with a
  train doc is kept. The highest such pair here is 0.66. The check is within these three packs' train parts.

## Files

- In the repository: `ke2/heldout_code.py`, `ke2/r3_near_dup.json`, `ke2/tests/test_heldout_code.py`,
  `ke2/results/r3/r3_summary.json` (no document text), `ke2/results/r3/run.log` and `ke2/results/r3/near_dup/`
  (the overlap run's summary, matches and counts; no document text).
- Not committed (document text): the three `docs.parquet` in `out/ke2_r3/`, shared as `ke2_r3_heldout_code.tar`.
- **Link:** https://github.com/kunal2016/era-v5-lab/releases/download/ke2-r3-v0/ke2_r3_heldout_code.tar (a release
  asset of the team fork, temporary until TSAI mirrors it to the lab store; 2,908,160 bytes). The release also has
  `SHA256SUMS` (each `docs.parquet`, `r3_summary.json` and the tar; `sha256sum -c SHA256SUMS`).
- **Archive sha256:** `28e9be208a2f0e5e327acfbe9a6f9322cb0cf9056a6e871748dbbccb5cbf3400`. Each `docs.parquet`'s
  sha256 is also in `results/r3/r3_summary.json`.
