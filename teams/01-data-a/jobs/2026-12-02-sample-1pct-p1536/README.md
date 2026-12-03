# The 1% slice of tokenizer sample v0 with p1536: train and validation shards, leak checks

D2's 1% slice (`pipeline/local_trial/slice_sample.py`, seed 20261128; `jobs/2026-11-28-d2-b3-sample-1pct/`) through
corpus-v1's stages again, this time with G3's frozen p1536 tokenizer and both splits sharded, then checked for leaks
two ways: Data A's check of the train shards against the validation shards (`stages.leak`), and the held-out guard's
check of the train shards against `heldout_v1.jsonl`. D2 used any tokenizer, so its shards were `test`; these are
`dataset_version` `sample-1pct`.

## Commands (from the repository root)

```bash
python3 -I teams/01-data-a/pipeline/local_trial/slice_sample.py --manifest teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json --sample <the 86 raw parts> --out inputs/sample_1pct
/usr/bin/time -l python3 -I teams/01-data-a/pipeline/run_pipeline.py --config teams/01-data-a/jobs/2026-12-02-sample-1pct-p1536/run.json 2>&1 | tee run.log
python3 -I teams/01-data-a/shards/verify_shards.py --out out/pipeline/sample-1pct-p1536/shards --manifest out/pipeline/sample-1pct-p1536/pipeline_manifest.json --tokenizer teams/03-tokenizer/release/tokenizer.json --vocab-size 131072 --eos-id 130822 --tokenizer-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --special-start 130725
/usr/bin/time -l python3 -I teams/05-architecture/lab5/heldout_guard/heldout_leak_check.py --train out/pipeline/sample-1pct-p1536/shards --heldout teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --tokenizer teams/03-tokenizer/release/tokenizer.json --out out/pipeline/sample-1pct-p1536/heldout_leak
```

- `teams/03-tokenizer/release/tokenizer.json` is the download named in that folder's README, sha256
  `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`. Without `any_tokenizer` the shard writer
  refuses any other file.
- `run.json` differs from D2's `run_baseline.json` only in its comment, `run_id`, `stages.shards` (p1536, `dataset_version`
  `sample-1pct`, `split` `all`, 4 workers) and the added `stages.leak` (4 workers).

## Input

- The slice: manifest sha256 `0b1a3e4305e5eaef10d2254835ad325dd92f5cffdc5d1ba3b26cf06117722bb1`, all 86 parts (48
  train, 38 held-out) of the 38 packs, 14,450 of 1,444,766 rows, 62.2 MB of text.
- Pack table: `shards/pack_table.json`. Five of the 38 packs are not in corpus-v1's staged set
  (`jobs/2026-11-19-first-training/staged_packs_33.json`): `en-dclm`, `en-nemotroncc`, `en-nemotroncc-synth`,
  `ind-hi-hplt` and `math-finemath`.
- Cleaner `b9e78f73…` (`pipeline/clean.json`), MinHash overlap, F2 pool. No H3: it is report-only by default and
  needs the LaBSE model.
- Code: main at `36af1ee6` (the `git_commit` in `pipeline_manifest.json`).

## Results

| Stage | Seconds | Rows |
|---|---:|---|
| clean | 10.6 | 14,450 read, 344 dropped, 14,106 kept |
| overlap (MinHash) | 21.8 | |
| dedup | 1.1 | 0 removed |
| apply | 0.1 | |
| F2 | 32.7 | 14 dropped, 14,092 kept |
| survivor_loss | 0.3 | |
| ledger | 0.9 | |
| shards | 72.9 | 86 shards; 14,057 docs in shards, 35 left out (`secret`) |
| reconcile | 0.5 | |
| leak | 6.7 | 0 leaking pairs |
| **total** | **148.2 wall** | |

| Set | Shards | Docs | Tokens (p1536) | Shard-list sha256 |
|---|---:|---:|---:|---|
| train | 48 | 13,913 | 11,546,617 | `fde63c83706fc88838e71b84f0803e899c51979a62da1f3629f53fe563523343` |
| validation | 38 | 144 | 119,607 | `3d0d9c4ba34281952a435c8ba59ee0634b7ef24127188b764f8f7b96e728a24a` |

- **Checks:** 112 of 112 pipeline checks in `pipeline_manifest.json` pass. `verify_shards.py`: 0 problems.
- **Leaks, train against validation shards** (`stages.leak`, `shards/leak_check.py`): 0 pairs at the `doc_id`,
  `tokens` and `h1` levels. `leak/leak_summary.json`.
- **Leaks, train against heldout_v1** (`heldout_leak_check.py`): passed, 0 pairs. `heldout_v1.jsonl` sha256
  `21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb`, 1,059 documents, 549,042 tokens. 16.4 s wall.
  `heldout_leak/leak_summary.json` is the file `train_week2.py --leak-check` takes with `--mixture-config`.

## Files

In `jobs/logs/2026-12-02-sample-1pct-p1536/`: `run.log` (the pipeline's output and `time -l`), `verify_shards.txt`,
`heldout_leak.txt`, `leak/` and `heldout_leak/` (`leak_summary.json`, `leaks.csv`), and `summaries/`
(`shards_summary.json`, `reconcile_summary.json`). The leak files hold IDs, counts and hashes only, never text; both
`leaks.csv` files have a header and no rows.

Not committed: three run files that record local paths, and the shards themselves (Parquet and binary). Their sha256, as
the run wrote them:

| File | sha256 |
|---|---|
| `pipeline_manifest.json` | `d5811b633dedcbd0d04a9087c38f1b35c08a54c656e55a33de42ea5e35fbb4d0` |
| `ledger/ledger_summary.json` | `9fb9038708c9b9dd06ca1a3dda10e51f3306e8870ec7c0e0c16214f9d114f2ab` |
| `deduped/apply_dedup_summary.json` | `1f4e643699c39b2cff38c0f87c8ca7f1f26c7142605410b777432835d69fec49` |
| `shards/shards_summary.json` (committed copy) | `ec414b2370056ba6841fcb0e25f0f20383e952fa753ca30c216fd65587db0d02` |
| `leak/leak_summary.json` (committed copy) | `7fbaa0be002adc1ef123f61a23aa4d840d6693e89390ffaf17b12aee1acf1a26` |
| `heldout_leak/leak_summary.json` (committed copy) | `f3247b47bcc2e0c6cc6d4a3e92b04c0675f271229fcca1e163aa7075e1c9017b` |
| `run.json` | `ba72fe28a45f2d829173ff5768475b44952fa091ddaf01204cb4bc5879dbf7f1` |

## Speed

- Hardware: one laptop, CPU only.
- 148.2 s wall for the ten stages (499.2 s user, 50.6 s system); maximum resident set size 0.91 GB (`time -l`).
- The shards stage took 72.9 s with 4 workers. D2's 144.3 s was with 1 worker and another tokenizer, so the two are
  not a like-for-like rate.
- No code changed: a run config and evidence only. No GPU code, so there is no sync check.

## Tests

The tests of the code this run used (no code changed):

```
python3 -I -m pytest teams/01-data-a/pipeline/tests teams/01-data-a/shards/tests teams/05-architecture/lab5/heldout_guard -q -p no:cacheprovider
...
986 passed, 4 skipped, 93 warnings in 1111.12s (0:18:31)
```

The 93 warnings are Python's DeprecationWarning about `fork()` in a multi-threaded process (7 from
`pipeline/tests/test_clean_job.py`, 86 from `shards/tests/test_run_shards.py`).

## Not done

- Nothing is published. The slice is cut from TSAI's sample v0, which is not public; the code packs come from
  `bigcode/starcoderdata` (gated, attribution required).
- No JSONL export for `train_week2.py --train-data`. The shards are for `--mixture-config` (Team 6's loader) with
  `--leak-check`; no training run has read them.
- H3 was not run.
- `sample-1pct` is a working `dataset_version`, not a name Data A has given the sample.
