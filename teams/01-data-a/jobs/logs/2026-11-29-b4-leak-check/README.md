# B4: leak check of train shards against validation shards (29 Nov 2026)

Evidence for `shards/leak_check.py` and the pipeline's `stages.leak`: a `split: all` pipeline run of the smoke corpus that
ends with the leak check, and a planted leak that the check must find. IDs, counts and hashes only, never text.

## Input

The `smoke-corpus-v1` run's clean, overlap and dedup outputs (local, not in the repository; sample v0's 38 packs, about
100 docs per part, 6,989 cleaned docs), adopted by a new run, `smoke-corpus-v1-split-all`, which runs apply, F2, survivor
loss, the ledger, the shards with `split: all`, reconcile and the leak check. Tokenizer: G3's frozen p1536, sha256
`e6b93a93a60520d7…`; `dataset_version` `corpus-v1`. A small input for checking the stage, not for rates.

## Commands (from the repository root)

```bash
# out/b4-leak/run_split_all.json
{ "run_id": "smoke-corpus-v1-split-all", "out": "out/pipeline", "intermediates": "keep",
  "stages": { "clean":   { "mode": "adopt", "output": "out/pipeline/smoke-corpus-v1/clean" },
              "overlap": { "mode": "adopt", "output": "out/pipeline/smoke-corpus-v1/overlap" },
              "dedup":   { "mode": "adopt", "output": "out/pipeline/smoke-corpus-v1/dedup" },
              "f2": { "pool": true, "workers": 4 },
              "shards": { "tokenizer": "<p1536>/tokenizer.json", "dataset_version": "corpus-v1",
                          "pack_table": "out/smoke-corpus-v1-inputs/pack_metadata.json", "split": "all", "workers": 4 },
              "reconcile": {}, "leak": { "workers": 4 } } }

RAYON_NUM_THREADS=1 python -I teams/01-data-a/pipeline/run_pipeline.py --config out/b4-leak/run_split_all.json
R=out/pipeline/smoke-corpus-v1-split-all; T=<p1536>/tokenizer.json
# the same check by hand, 1 worker
python -I teams/01-data-a/shards/leak_check.py --train $R/shards --validation $R/shards --tokenizer $T --out <scratch>/cli-w1 --workers 1
# planted leak: <scratch>/planted-train = the run's 38 train shards plus a copy of en-dclm-validation-000000 as
# en-dclm-train-900000 (the same .bin, .idx.npy and docs.parquet; its manifest's shard_id, split and file names changed);
# <scratch>/validation = the run's 38 validation shards
python -I teams/01-data-a/shards/leak_check.py --train <scratch>/planted-train --validation <scratch>/validation --tokenizer $T --out <scratch>/planted --workers 4
# run time on full-size shards: the 17 train shards of a local run of 17 sample-v0 train parts (one per pack, the
# real-shard-check run, dataset_version rehearsal-p1536) against the same 38 validation shards; workers 1, 2, 4, 8 and
# 16 under /usr/bin/time, then 1 and 16 without RAYON_NUM_THREADS
RAYON_NUM_THREADS=1 python -I teams/01-data-a/shards/leak_check.py --train out/pipeline/real-shard-check/shards --validation <scratch>/validation --tokenizer $T --out <scratch>/w16 --workers 16
```

Commit `7d154f5a` (run as `4b5f5455`, the same code before the branch was rebased onto main; `leak_stage_record.json` records that hash); the run-time check at `92493c34`, the same `leak_check.py` (`code_sha256` `d7168d62…` in both summaries). AMD Ryzen 7 6800H (16 threads), Python 3.12.15, PyArrow 26.0.0, NumPy 2.5.2, tokenizers 0.23.3.

## Results

| Check | Result |
|---|---|
| The pipeline run | every stage passed, 55 of 55 checks; 76 shards (38 train, 38 validation), 1 min 29 s in all |
| `leak` stage | **0 leaks** at every level (`doc_id`, `tokens`, `h1`): 38 train shards (3,688 docs, 3,824,661 tokens) against 38 validation shards (3,266 docs, 2,974,658 tokens); it read every shard `shards_summary.json` lists; no empty H1 key, no validation doc shared by two validation shards, no hash collision; 2.8 s with 4 workers |
| `split: all` in one job | the two shard-list hashes (`train` `e38ac6e3d0566f78…`, `validation` `755d252a57e1118a…`) are those of the separate `--split train` and `--split validation` runs of the B4 validation-shard evidence (`2026-11-28-b4-validation-shards/`): the same shards, byte for byte |
| The same check by hand, 1 worker | `leaks.csv` and `leak_summary.json` byte-identical to the stage's (4 workers) |
| Planted leak (one validation shard copied in as a train shard) | **found**: 95 pairs, every one of the copied shard's 95 docs, each at `doc_id+tokens+h1`; exit code 1; `planted/leaks.csv` |
| What dedup did first | rule 0 removed 1 train doc for a held-out copy (`ind-hi-sangraha-s`, train row 82 against held-out row 19, H2, Jaccard 0.91); it is in no shard, and the held-out doc is in its validation shard. The two texts have different H1 keys, so it is a near duplicate: the check's exact levels would not have matched it, which is why near duplicates stay dedup's |
| Run time on full-size shards | 17 train shards (524,050 docs, 361,832,503 tokens; the largest `code-cpp-train-000000`, 66,929,358 tokens) against the 38 validation shards, 0 leaks. Wall time with 1, 2, 4, 8 and 16 workers: **218 s** (0.60 s per million tokens on one core), 121 s, 77 s, 51 s and **49 to 51 s** (two runs), never below the largest shard (about 40 s alone); CPU time with 1, 2, 4 and 16: 218, 232, 269 and 438 s, so at 16 workers (on 8 cores, 16 threads) each token took twice the CPU time; with RAYON_NUM_THREADS unset (as the stage runs) 193 s with 1 worker and 44 s with 16; peak memory 0.63 GB with 1 worker, under 0.5 GB per process with 16; outputs byte-identical for 1 and 16 workers; `full-size/leak_summary.json`. The train shards are of another run and `dataset_version` (`rehearsal-p1536`), so this is also the cross-run case |
| Refusals | a folder of train shards given as `--validation` only is refused (exit code 2) before anything is read: what happened when the planted run was first given the run's own shard folder as `--validation` |

Reconcile on the same run: 6,979 kept docs, 6,954 in shards, 25 left out as `secret`.

## Files

- `leak_summary.json`: the `leak` stage's output (settings, the shard-list hash, docs and tokens of each set, per shard
  its payload sha256, the counts per level)
- `leak_stage_record.json`: the stage's record in the run's `pipeline_manifest.json` (command, counts, checks, digest),
  with the run's git commit and the list of stages run
- `planted/leak_summary.json`, `planted/leaks.csv`: the planted leak (95 rows, IDs only)
- `full-size/leak_summary.json`: the run-time check on full-size shards, 16 workers (0 leaks)

## Not in this run

- A real run: the corpus-v1 job writes `split: all` since #973; adding `"leak": {}` to its pipeline config runs the check.
  Expected run time for corpus-v1: `shards/leak_check_design.md`, "How it runs".
