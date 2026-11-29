# D2 and B3: the 1% sample run (baseline and hash-only)

The whole pipeline twice on the same 1% slice of tokenizer sample v0:
- **baseline:** corpus-v1's stages with the MinHash overlap;
- **hash-only (B3):** the clean job writes `text_hash`, and the overlap stage is `dedup/hash_overlap.py`, which finds exact
  copies from that column without reading text.

Both runs are without H3: it needs the LaBSE model, and B3 does not change it.

## Commands (from the repository root)

```bash
python3 -I teams/01-data-a/pipeline/local_trial/slice_sample.py --manifest teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json --sample <the 86 raw parts> --out inputs/sample_1pct
RAYON_NUM_THREADS=1 python3 -I teams/01-data-a/pipeline/run_pipeline.py --config teams/01-data-a/jobs/2026-11-28-d2-b3-sample-1pct/run_baseline.json
RAYON_NUM_THREADS=1 python3 -I teams/01-data-a/pipeline/run_pipeline.py --config teams/01-data-a/jobs/2026-11-28-d2-b3-sample-1pct/run_hash.json
python3 -I teams/01-data-a/shards/provenance.py --input out/pipeline/d2-1pct-hash/final/train/code-go/part-00000.parquet --manifest out/pipeline/d2-1pct-hash/pipeline_manifest.json
python3 -I teams/01-data-a/shards/verify_shards.py --out out/pipeline/d2-1pct-hash/shards --manifest out/pipeline/d2-1pct-hash/pipeline_manifest.json --tokenizer inputs/sample_1pct/tokenizer.json
```

- `RAYON_NUM_THREADS=1` keeps the tokenizer on one thread, so the shard writer's rate is a per-core rate.
- The tokenizer is not G3's p1536: its sha256 is `01d968a7…`, p1536's is `e6b93a93…`. So the shards are marked `test`
  (`any_tokenizer`), and the rate is this tokenizer's.
- The configs pin the approved cleaner `b9e78f73…` (#948): the baseline through `pipeline/clean.json`, the hash-only
  run through `clean_text_hash.json`.
- Logs, by cleaner:
  - `d275556e…` (28 Nov, the first runs): `jobs/logs/2026-11-28-d2-b3-sample-1pct/`;
  - `b9e78f73…` (29 Nov, the rerun): `jobs/logs/2026-11-29-d2-b3-sample-1pct-b9e78f73/`.

## Input

The slice keeps 1% of the rows of every part, at least one row each, chosen by seed 20261128. That is all 86 parts (48
train, 38 held-out), **14,450 of 1,444,766 rows**, 62.2 MB of text. The slice manifest's sha256 is `0b1a3e43…`.

## Results: cleaner d275556e (28 Nov)

Commit `2d09b023`, cleaner `d275556e…`, the pin before #948. These are the numbers D2 reports
(`pipeline/passes_design_v1.md`). The logs in `jobs/logs/2026-11-28-d2-b3-sample-1pct/` are kept as they were run.
Apple M4, 10 cores, 16 GiB RAM. Python 3.12, PyArrow 23.0.1, NumPy 2.4.3.

| Stage | Baseline: seconds | Hash-only: seconds | Rows (both runs) |
|---|---|---|---|
| clean | 10.1 | 12.0 | 14,450 read, 344 dropped, 14,106 kept |
| overlap | **18.5** (MinHash, 16 workers) | **0.9** (exact hash) | no qualifying pair in either run |
| dedup | 1.0 | 0.9 | 0 removed |
| apply | 0.1 | 0.1 | 14,106 |
| F2 | 35.5 | 34.6 | 14 dropped |
| survivor_loss | 0.3 | 0.3 | 0 groups |
| ledger | 0.9 | 0.9 | 14,450 raw rows accounted for |
| shards | 151.6 | 146.8 | 14,092 final, 48 shards, 11,987,677 tokens |
| reconcile | 0.5 | 0.5 | |
| **total** | **218.5** | **197.0** | |

- **Checks:** 54 of 54 pipeline checks pass in each run. Each manifest records `git_commit 2d09b023`.
- **Same shards:** the 48 shard `.bin` files are byte-identical between the two runs.
- **Overlap peak RSS:**
  - MinHash: 233 MB in its largest worker, 104 MB in the main process;
  - hash-only: 135 MB in one process. It read 14,106 hashes, all distinct.
- **Provenance:** the provenance chain of `train/code-go/part-00000` passes. The run's `cleaning_pipeline.json` records
  `"method": "exact_hash"`, with the key and its `normalize_id`.
- **`verify_shards.py`:** 0 problems.
- **Tokenizing rate, one thread:**
  - 11,987,677 tokens in 148.1 s and 143.6 s of shard-writer time (summed over parts);
  - that is **80,900–83,500 tokens per second per core**;
  - this includes each part's process start-up and Parquet I/O.
- **Logs** are in `jobs/logs/2026-11-28-d2-b3-sample-1pct/`: `slice.txt`, `baseline.txt`, `hash.txt`,
  `provenance_hash.txt` and `verify_shards_hash.txt`.
- **The runs' summary files are not in the repository.** They are about 265 KB, and TSAI's review of #898 asked to keep
  large logs out of the diff. The numbers above come from them. Their sha256, as each run wrote them:

  | File (under `out/pipeline/<run>/`) | baseline (`d2-1pct-baseline`) | hash-only (`d2-1pct-hash`) |
  |---|---|---|
  | `pipeline_manifest.json` | `1df062d0a387957a394488951b0e2e365363bcf9eacbe07bfe85555c8bb6fa21` | `1ae939402cf1e3c7fcfc29ef32db614a6a70789f4a3f76814501862613e3a824` |
  | `overlap/overlap_summary.json` | `d540b5d84d0d8a70743642a95189cb86516298f399209e247e313d3fe34198ce` | `b27bd9308733e42f4498bd90353c3fcf178bf9b194f48d7564311de324401eb1` |
  | `shards/shards_summary.json` | `f857389e3d05d0edf4dfb49824cc090ac1f21445b4f16d8e48df60a8dca4c312` | `c50d0979618dec10594d1c3ad1f58533b708b08ea5772646a836d4f0b7028d97` |
  | `cleaning_pipeline.json` | `181539587b61f38fc31900e470d7c54db7194ee572c997ae96b4e4ce3407cca5` | `79d5f7c084f34f23da49ff9b9196f06dbee96d0f09995c7aca1f938470393ea6` |

  The hash-only `pipeline_manifest.json` sha256 is the `manifest_sha256` that `provenance_hash.txt` records.

## Rerun: cleaner b9e78f73 (29 Nov)

Commit `1932baae` (this branch on main `aaa711b9`, which has #948), cleaner `b9e78f73…`, the configs as committed. The
same machine, slice (manifest `0b1a3e43…`) and commands. Logs: `jobs/logs/2026-11-29-d2-b3-sample-1pct-b9e78f73/`.

| Stage | Baseline: seconds | Hash-only: seconds |
|---|---|---|
| clean | 9.9 | 10.9 |
| overlap | **16.9** (MinHash, 16 workers) | **0.8** (exact hash) |
| dedup | 1.0 | 0.9 |
| apply | 0.1 | 0.1 |
| F2 | 32.6 | 30.5 |
| survivor_loss | 0.4 | 0.3 |
| ledger | 1.0 | 0.8 |
| shards | 144.3 | 150.1 |
| reconcile | 0.5 | 0.5 |
| **total** | **206.7** | **194.9** |

- **Checks:** 54 of 54 pipeline checks pass in each run. Each manifest records `git_commit 1932baae`.
- **Rows:** the same at every stage as the first runs: 14,450 read → 344 dropped by clean → 0 removed by dedup → 14
  dropped by F2 → 14,092 final, in 48 shards.
- **Same shards:** the 48 shard `.bin` files are byte-identical between the baseline and the hash-only run.
- **Against the first runs:** 46 of the 48 `.bin` files are byte-identical. The two that differ are
  `math-finemath-train-000000.bin` and `math-megamath-train-000000.bin`, as expected: #948 changes math documents only.
  11,987,680 tokens, 3 more.
- **Overlap peak RSS:**
  - MinHash: 270 MB in its largest worker, 101 MB in the main process;
  - hash-only: 136 MB in one process. It read 14,106 hashes, all distinct.
- **Provenance:** the chains of `train/code-go/part-00000` and `train/math-megamath/part-00000` pass. Each records
  cleaner `b9e78f73…`, commit `1932baae` and `"method": "exact_hash"`.
- **`verify_shards.py`:** 0 problems.
- **Tokenizing rate, one thread:** 11,987,680 tokens in 141.0 s and 147.4 s of shard-writer time, that is **81,300–85,000
  tokens per second per core**, with each part's process start-up and Parquet I/O.
- **Logs:** `baseline.txt`, `hash.txt`, `provenance_hash.txt`, `provenance_hash_math-megamath.txt` and
  `verify_shards_hash.txt`. The slice is the first runs' (`slice.txt` there).
- **Summary files**, out of the repository as for the first runs. Their sha256:

  | File (under `out/pipeline/<run>/`) | baseline (`d2-1pct-baseline`) | hash-only (`d2-1pct-hash`) |
  |---|---|---|
  | `pipeline_manifest.json` | `96f8d0f5a336006821c6694385e94e3ff5c90caa64825f5c0ea0086158cfc8de` | `bb8b6e92ad3095ebd53642d89f24b05ef22e0200ac4f22e6e97deacebd4a57d2` |
  | `overlap/overlap_summary.json` | `ad610bcb32c622c4709f2d288d3fbd712a4fbf9e648cae89e6d6356ae071c191` | `92ca6ee815cc57a38f72bd257974722203f3c49b3d3d4893ab2ee9ccd9326168` |
  | `shards/shards_summary.json` | `829ac25741af213ec88142e7dc3366c81394bf808a54d5a53270aee8cc468483` | `01f257b5e70f61362f5de77ad71c42b90671d4911743f05bbe42d7f8afc48fee` |
  | `cleaning_pipeline.json` | `cdf399575c5235408fb68cce43483edd2ecfd4755361b730956fa7ef0e360872` | `3e2b30a9c38774ba569b349c441045659803b57fe379faa2a291807f4c775e2b` |

  The hash-only `pipeline_manifest.json` sha256 is the `manifest_sha256` that both provenance logs record.

## Speed rule check (the changed code)

- **No GPU code.** No file imports torch or CUDA, so there is no host-device sync to check.
- **`dedup/hash_overlap.py`:**
  - The checks on each part's columns, the grouping of every hash (Arrow dictionary encoding, then NumPy `bincount`
    and `argsort`), and the docs and matches outputs all run in Arrow or NumPy.
  - Python loops only over parts, config keys and packs.
  - The static grep's `.tolist()` hit, which turned every edge into Python objects to write `overlap_matches.csv`, was
    replaced by one `pyarrow.csv.write_csv` call. The packs now come by `take()` instead of a per-row `to_numpy()`.
- **`pipeline/clean_job.py`:**
  - `text_hash` and `key_words` are computed per document, inside the loop the job already runs over each document
    for `clean.clean()`. That adds no loop and no pass.
  - The H1 key cannot be built in Arrow: it is `normalize.match_key` (Python, and frozen) followed by `casefold`, which
    Arrow's lower-casing does not match. It has to equal the key `minhash_overlap.py` hashes.
- **`shards/provenance.py`:** adds no loop; it reads two JSON summaries.
- **`pipeline/local_trial/slice_sample.py`:** picks rows with NumPy and Arrow `take`. It loops only over the 86 parts.

## What the numbers say, and do not say

- **Run-to-run noise.** Clean, F2 and shards do the same work in both runs, apart from the clean job's hash columns.
  Their differences (+1.9 s, −0.9 s, −4.8 s) are within the noise between runs on this machine. The clean job's added
  cost is not separated from that noise here.
- **Exact copies.** The 1% slice holds none, and neither stage found any. Taking 1% of each part breaks most copy pairs
  apart: the full sample has 148 documents in exact-copy groups. So this run shows that hash-only dedup is a drop-in (same
  checks, same shards, a valid provenance chain) and that it is fast. It does not show how much it removes at corpus
  scale.
- **Shards dominate at this size.** About 3 s per part for 48 parts. How much of that is process start-up and how much
  is tokenizing is not measured here.
