# D5 evidence: quality scores, bottom tier and weight files (30 Nov – 1 Dec 2026)

Evidence for `quality/d5_quality_v1.md`. No text and no per-document scores are committed: the score files
(633,582 rows, 10.2 MB zipped) stay out of Git. The two weight files are in `weights/` (doc_id and weight only).

| File | What it is |
|---|---|
| `quality_summary.json` | `score_quality.py`'s summary of the Kaggle run: per pack the classifier, its resolved commit, max_length, documents, int_score histogram, score quantiles, shares at ≥ 2 and ≥ 3, input parts with sha256, seconds; device (cuda, float16) and versions (Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, pyarrow 23.0.1) |
| `score_run.log` | the scorer's own log (one line per pack) |
| `kaggle_notebook.log` | Kaggle's log of the committed notebook version (2× T4, 6,875.7 s, successful); the Kaggle username in input paths is replaced by `<user>` |
| `weights/d5_drop_b20.csv`, `weights/d5_down_b20_w050.csv` | the two arms' weight files, as D6's trainer reads them (sha256 below) |
| `proxy_runs/analysis_summary.csv` | D6's `analyze.py` on the six D5 runs and B0's three: per slice, lane and pack the mean bits per byte, the delta vs B0 with its 95% interval, the seed ranges and the decision-rule flags (numbers only) |
| `tiers_summary.json` | `quality_tiers.py`'s summary: inputs with sha256, settings (share 0.20, down-weight 0.5), per pack the tier's documents, tokens, score cut and tokens by int_score, and both weight files' sha256 and rows |

## Run 1: scores (Kaggle, 30 Nov)

`quality/d5_score_kaggle.ipynb`, committed and run unattended; the input was a private Kaggle dataset with the repository
files the scorer needs and the 18 sample-v0 train parts of the 11 packs. The run's classifier table is
`table_sha256` `336ea96a…` in `quality_summary.json`; after review, the six Stack-Edu entries' licence field was corrected
from apache-2.0 to "not stated on the model card", the only change, so the table in Git hashes differently. The notebook in Git is the version that ran
(the `mkdir -p out` before the scoring command was added in Kaggle's editor before the run). 633,582 documents, every
pack's count equal to its parts' rows; no doc_id twice within a pack.

## Run 2: tiers and weight files (1 Dec)

```bash
python -I teams/01-data-a/quality/quality_tiers.py --scores out/d5_scores/scores \
    --train-ids d6_train_doc_ids.parquet --out out/d5_tiers
```

| Input or output | sha256 |
|---|---|
| `d6_train_doc_ids.parquet` (D6's train documents: 1,012,619 rows, 33 packs, 887,558,196 tokens) | `327f733b21fc84bfc7c5027dc5f12ff5848a65094203a82fe0cc82395ac454b9` |
| `d5_drop_b20.csv` (114,217 rows, weight 0) | `e92365b142d1b4dc2e464baceaa44cefca1c47f5f418eaf402fb3ba25839bebb` |
| `d5_down_b20_w050.csv` (114,217 rows, weight 0.5) | `9b84a558231152a8f84ece0851ed02220ec64826c0eeaafa412f45f02b94df28` |

Run twice, on two Linux machines (Python 3.13 and 3.10): both files byte-identical. Every train document of the
11 packs has a score (610,829 of 610,829). Both files load with the trainer's own `load_doc_weights` (D6's
`mix/proxy/mixture.py`): 114,217 rows, all weight 0 or all 0.5, 0 doc_ids outside D6's train shards. The files are
in `weights/` and on the release `d5-weights-v1` of the owner's fork; a download from the release was checked against
these sha256 values.

## Tests

- `quality/tests/test_score_quality.py`: the scorer, with a stub model (no download).
- `quality/tests/test_quality_tiers.py`: 10 tests on made-up scores: the tier is the lowest scores up to the share of
  tokens and ends on the document that reaches it, scored documents outside the train shards are left out, ties by
  doc_id, the files are reproducible, a train document without a score stops the run, a score row from another pack
  stops it, and the settings must be between 0 and 1.

## Run 3: proxy runs (D6's trainer, 1 Dec)

Six runs: drop and down-weight × seeds 1234, 1235 and 1236, on D6's shards with D6's trainer at #1046 `5746c990` (Modal H100,
6,103 steps each), compared with D6's B0 runs of the same seeds. Each run manifest names its weight file with the sha256 above,
0 unmatched doc_ids, and no lane repeating a document. The run files and per-document scores are `d5_runs_v2.tar.gz` on D6's
`d6-v1` release, sha256 `6245aae03d9df01a5a15eaee8730e3536b94b111431efc49c01e209e66b096ae`; its `analysis_summary.csv` is
copied in `proxy_runs/`. The 5-lane objective in the report's section 6 was recomputed from that table and matches.
