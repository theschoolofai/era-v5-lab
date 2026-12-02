# KE2 data request (R2): held-out Indic text from Data B

Held-out text for KE2's R2, 5 to 20 MB per lane, one `docs.parquet` per language with a language label.

## Source

- FineWeb-2 **test** split (`HuggingFaceFW/fineweb-2`, `data/<config>/test/`). FineWeb-2 keeps test and train apart, so none of these documents were counted in `word_cost_v1.md` or `ke2_words_v1.csv` (both counted the train split only).
- Our training shards: the `ind-*-fw2` packs name FineWeb-2 as their source (`teams/01-data-a/jobs/2026-11-19-first-training/approved_inputs.json`), but the repo does not record which FineWeb-2 split they were drawn from. The lab treats the FineWeb-2 test split as held out: Team 5's `heldout_v1` takes its Indic slices from it, and TSAI ruled it "permanent and kept out of training" (`teams/05-architecture/heldout_v1/README.md`), with G9's fingerprints v2 protecting it. So these documents are held out from the training shards as far as the repo records, and F2 below removes any that match Team 5's held-out set or a benchmark.
- Label: FineWeb-2's own language label (GlotLID) plus `language_score`. It is not checked by readers, so it is not a "verified" label in the task-0 sense. Lane: `fw2-public`.
- Licence: ODC-By 1.0 (FineWeb-2). Not the Data B shards.

## F2 (benchmark overlap)

`ke2_heldout.py --f2 <repo>` runs G9's check unchanged (`teams/09-evaluation/decontam/decontam_check.py`, full fingerprint set v2, set_sha256 `2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a`, the set `f2_rule.py` pins) on each language and drops every flagged document. Run on 29 Nov 2026 against `main` at `d3fb672b`:

| lang | docs read | flagged | by benchmark | docs kept |
|---|---|---|---|---|
| hi | 1,511 | 39 | heldout_g5_v1 38, in22_gen 1 | 1,472 |
| mr | 1,390 | 43 | heldout_g5_v1 42, milu 1 | 1,347 |
| bn | 1,593 | 27 | heldout_g5_v1 27 | 1,566 |
| ta | 1,095 | 39 | heldout_g5_v1 39 | 1,056 |
| sa | 233 | 0 | none | 233 |

Most hits are `heldout_g5_v1`: Team 5's held-out set is drawn from the same FineWeb-2 test split, so documents shared with it are dropped and KE2's text stays apart from the lab's held-out set. One mr document hit two `milu` items. Flagged ids and items are in `ke2_heldout/<lang>/f2_flagged.jsonl` (ids only, no text).

## Files

The parquet files are not in the repo (binary). One command rebuilds them (Colab CPU, 106 s with F2):

```
pip install -q pyarrow huggingface_hub
git clone --depth 1 https://github.com/theschoolofai/era-v5-lab lab
python ke2_heldout.py --mb 10 --out ke2_heldout --f2 lab
```

Output `ke2_heldout/<lang>/docs.parquet`, columns `id, text, lang, fw2_config, language_score`, and `ke2_heldout/summary.json`. Our run (29 Nov 2026), after F2:

| lang | docs | text MB | file MB | min language_score | sha256 (pyarrow default writer) |
|---|---|---|---|---|---|
| hi | 1,472 | 9.75 | 3.75 | 0.694 | `849b6e9fa90b54cfba866318db99207aa4b12739690bdc2dfc3055a4cb73bf5e` |
| mr | 1,347 | 9.72 | 3.72 | 0.917 | `1a0fec4f7d0696583e1b7604c1b3c3e17cbafc8f4710283c086410a4030d52cb` |
| bn | 1,566 | 9.75 | 3.72 | 0.896 | `37b80f012e7d6fd64b85fbb8a79992d2a6aab935894b0fb54ae420b8f47591ee` |
| ta | 1,056 | 9.74 | 3.45 | 1.000 | `dfa403c4155d4a380be6348a91ea989b4a7ddb4b559033f8314a3d283c329cff` |
| sa | 233 | 6.66 | 2.42 | 0.808 | `07286a92ff577a569f2b7dff0bf3e9aec27d55bc69581eebd5cf3c36f14ea2ce` |

Sanskrit's whole FineWeb-2 test split is 6.66 MB, so `sa` is under 10 MB. The document list is fixed (files in name order, first documents up to 10 MB, then F2); the sha256 can differ with another pyarrow version even when the documents are the same.

## Not covered

R4 (names) and R6 (misspellings) are being done per language by readers in G2.
