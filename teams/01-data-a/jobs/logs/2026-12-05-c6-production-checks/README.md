# T01 Capstone 6: shard writer and verifier with a top-1M dictionary; part invariants and S3 read-back for the streamed run (5 Dec 2026)

G1's Capstone Lab 6 item for Team 1: confirm that the shard writer and the verifier work with the production top-1M
dictionary and Rust encoder, and that part invariants and S3 read-back are ready, before TSAI starts the data run.

## Results

| Check | Result |
|---|---|
| Shard format at a top-1M dictionary | **Compatible after two fixes in this PR.** Ids are little-endian uint32, so the format holds any id below 2^32. |
| Blocker 1, fixed: G6's `write_shard` | It refuses every id ≥ 131,072 (`Expected nonempty Brahmic token IDs in [0, 131072)`), so no shard could be written with a larger dictionary. `shard_writer.write_payload()` now writes the same bytes, bounded by `--vocab-size`. |
| Blocker 2, fixed: the reserved block | `--special-start` reserved every id from there to the end of the vocabulary. A dictionary that keeps p1536's block (130,725 to 131,071) with ordinary ids above it lost every document as "special". The new optional `--special-end` (TSAI's argument) ends the block. |
| KE2's real dictionary and Rust encoder | **Not tested: not public.** The `ke2/tokenize-stage-top1m` branch is not on the upstream repository, and #1422 says KE2's integration is blocked. The tests use our own dictionary of the same size. |
| Part invariants, streamed run | **Ready (new `part_invariants.py --store`).** The R3 check read a full-chain run (`<run>/clean`, `ledger`, `shards`). The production run is streamed and has no ledger, so this mode reads each part's upload instead. |
| S3 read-back, streamed run | **Ready (new `s3_readback.py --store`).** Each part's `out/<id>/` is read back from the store prefix. Tested against an in-memory S3 stand-in; moto with boto3 is run in the Colab suite. |
| Raw-deletion gate (R3) | **Not needed in the streamed run.** The raw files come from the Hub, and `stream_v1.py` deletes the worker's copy after it reads back the upload. The R3 gate stays for the full-chain path. |
| Real parts, store check | **FAIL on main, PASS with #1422.** Two parts of one pack both write shard `en-fineweb-edu-train-000000`. #1422's shard-number blocks fix it. |

## What changed

| File | Change |
|---|---|
| `shards/verify_shards.py` | `ShardSpec.special_end` and the `--special-end` option (optional, needs `--special-start`, at most the vocabulary size). `special_ids()` reserves `[special_start, special_end)`. `spec_argv()` passes the option on to the writer. |
| `shards/shard_writer.py` | `write_payload()` writes G6's `.bin` layout byte for byte, checked by a test against G6's own `write_shard`, but bounded by `--vocab-size`. It no longer imports `dataio.prepare_fineweb`. The input is already uint32, so there is no int64 copy of a shard as before. |
| `shards/run_shards.py` | Records `special_end` in the settings. A summary written before this has none and is not refused for it. |
| `pipeline/run_pipeline.py` | Passes a stage's `special_end` to `make_spec`. |
| `shards/provenance.py` | The part manifest's `clean.summary` records `rule_drops`, the cleaner's drops by rule, read from the part's cleaning report. Without it a streamed part can only name the drop total. |
| `pipeline/part_invariants.py` | `--store <synced store> --queue <queue.jsonl>` (`check_store`), described below. The shard-stage balance moved into `shard_stage()`, so both modes share it. The full-chain mode is unchanged (its 50 tests pass). |
| `pipeline/s3_readback.py` | `--store --queue --s3 <store prefix>` (`verify_store`): one `verify()` per queued part, against `<s3>/out/<id>`. The receipt's `raw_deletion_allowed` is always false. |
| `shards/tests/test_large_vocab.py` | 16 tests with a 1,131,072-id dictionary (described below). |
| `shards/tests/test_store_invariants.py` | 18 tests for the store mode of both tools (described below). |

## Part invariants for a streamed run (`part_invariants.py --store`)

For every queued part, from what it uploaded (`out/<id>/`, `done/<id>.json`):

- **Rows:** the cleaner's input_rows = output_rows + its drops by rule. Then output_rows = final rows + F2's drops (none in
  no-F2 mode), and final rows = written + left out by reason. So rows in = written + dropped + excluded, with every reason
  named.
- **Tokens:** the per-shard checks of the full-chain mode run on the upload (G6's header check, the index, docs.parquet and
  the manifest).
- **Files:** every file a shard manifest hashes, and every signature file the part manifest names, has that sha256. This
  catches a payload bit flip that the balances cannot see. `--no-hash-files` skips it.
- **Links:**
  - the part manifest's raw sha256 is one of the queue entry's files;
  - the done marker's counts are the upload's;
  - no shard id is in two uploads;
  - each pin in the done markers (tokenizer, processing record, cleaner, config, F2 mode, F2 set) has one value across the
    run, so a run cannot mix modes.
- **Coverage:** every queued part is done and uploaded, and nothing is uploaded that is not queued.
- **Drop list (`--drop-list`):** the R3 second balance, and how many part manifests carry this list's sha256 (stamped by
  reconcile).

## Evidence

Windows laptop, CPU, Python 3.12.7.

**Tests:**
- `test_large_vocab.py`: 16 passed.
- `test_store_invariants.py`: 17 passed, plus 1 skipped here (moto is not installed).
- `test_streaming_provenance.py`, `test_shard_provenance.py` and the store tests together: 111 passed, 1 skipped.
- `pipeline/tests/test_part_invariants.py`: 50 passed after the `shard_stage()` move.
- The full suites run on Colab (Linux); the results are in the PR text.

**What the large-dictionary tests show:**
- every id, from 5 up to 1,131,071 (above 65,535 and above the block), is written and read back exactly;
- the header holds the dictionary's sha256, and `verify_shards.verify()` and its command line find 0 problems;
- without `--special-end`, all 3 documents are left out as special, and the verifier refuses the shards;
- a reserved id inside a document is still left out;
- `write_payload` gives the same bytes as G6's `write_shard` below 131,072;
- `run_shards.py` passes `--special-end` to the writer and records it.

**What the store tests cover:**
- a store in each F2 mode passes;
- these each fail: a mixed store, a part not done, an upload not queued, a payload bit flip, a changed signature file,
  wrong done-marker counts, a wrong raw sha256, rows that do not add up, drops not named by rule, a shard id in two
  uploads, a drop-list copy that is not written;
- S3 read-back fails on a changed object and on a missing part, and passes through boto3 against moto.

**Real parts, end to end** ([`scripts/run_store_check.py`](scripts/run_store_check.py), [`logs/`](logs/)):
- **Inputs:** three raw parts of sample v0, worker class shared.
- **Clean stage:** `clean_job.py --claim`, with the run of record corpus-v1-stream-v13 (cleaner v1.3 `5136c82d…`, config
  `fe9534f1…`).
- **Shards stage:** `run_shards.py --no-f2` with p1536 (`e6b93a93…`), `--special-start 130725` and `--special-end 131072`.
  p1536's block runs to the end of its vocabulary, so these shards are the same as without it.
- **Then:** `part_invariants.py --store`, `s3_readback.py --store --dry-run`, and `verify_shards.py` in strict mode on every
  part.
- **Why `--direct`:** `stream_v1.py` cannot run on Windows, because its local store's claims need `fcntl`. So each part's
  stages run as `stream_v1.py` runs them, and its `done_record()` writes the markers.

| Raw part | sha256 | Rows in | Written docs | Tokens | Dropped (cleaner, by rule) |
|---|---|---:|---:|---:|---|
| `train/en-fineweb-edu/part-00000.parquet` | `5f9f862f…` | 179 | 168 | 183,736 | DA-C3-003 7, DA-C5-002 1, DA-D4-001 3 |
| `train/en-fineweb-edu/part-00001.parquet` | `61072dad…` | 162 | 154 | 138,604 | DA-C3-003 8 |
| `train/ind-hi-fw2/part-00000.parquet` | `42798c01…` | 150 | 145 | 96,308 | DB-C5-016 1, DB-F3-004 2, DB-G3-003 2 |

| Code | Invariants | Read-back plan | Strict verify |
|---|---|---|---|
| this branch on main ([`logs/main/`](logs/main/)) | **FAIL**: `en-fineweb-edu-train-000000` is in two uploads | 21 objects, sound | 0 problems on each of the 3 parts |
| this branch plus #1422 at `e42c6847`, merged locally ([`logs/with-1422/`](logs/with-1422/)) | **PASS**: 3 parts, 491 rows in = 467 written + 24 dropped; shards `000000`, `000064` and `000128` | 21 objects, sound | 0 problems on each of the 3 parts |

`verify_shards.py` passes on each folder alone; only the store check sees the collision. In the with-1422 run, `ind-hi-fw2`
starts at 128, not 0. This is because `stream_v1.py` reads the pack from a `<pack>--<file>` part id, and the rehearsal's ids
are `<split>--<pack>--<file>`, so all three parts count as pack "train". The production queue's ids are pack-first, and
#1434 changed the rehearsal's ids to that form.

**The cost of a 1M dictionary** ([`scripts/measure_dictionary.py`](scripts/measure_dictionary.py),
[`logs/dictionary_windows.json`](logs/dictionary_windows.json)):
- `tokenizer.json` is 27 MB.
- Loading it takes 1.1 to 1.7 s and about 290 MB of resident memory in a new process. `run_shards.py` starts one writer per
  part, so each worker needs about 0.3 GB for it.
- Encoding runs at about 2.7 M tokens/s.
- `write_payload` writes 64 M tokens (one shard) in 1.7 s.
- A dictionary with BPE merges would be larger.

## Reproduce

```
python -m pytest teams/01-data-a/shards/tests/test_large_vocab.py teams/01-data-a/shards/tests/test_store_invariants.py -q
python -I teams/01-data-a/jobs/logs/2026-12-05-c6-production-checks/scripts/run_store_check.py --direct --raw <sample v0 root> \
    --log <log dir> train/en-fineweb-edu/part-00000.parquet train/en-fineweb-edu/part-00001.parquet train/ind-hi-fw2/part-00000.parquet
python -I teams/01-data-a/jobs/logs/2026-12-05-c6-production-checks/scripts/measure_dictionary.py <scratch dir>
```

On Linux, drop `--direct` and `stream_v1.py run` streams the parts. For a production store, sync it down, then:

```
python -I teams/01-data-a/pipeline/part_invariants.py --store <synced store> --queue <store>/queue.jsonl --out <dir> [--drop-list <drop_list.csv>]
python -I teams/01-data-a/pipeline/s3_readback.py --store <synced store> --queue <store>/queue.jsonl --s3 s3://<bucket>/<store prefix> --out <receipt.json>
```

## Dependencies and blockers

1. **#1422 (TSAI, shard-number blocks)** must merge before the data run. Without it, two parts of one pack write the same
   shard ids. This PR and #1422 conflict on one line of `run_shards.py` (`SPEC_SETTINGS` and `OLD_SETTINGS`). The fix is
   to keep both: `OLD_SETTINGS` from #1422, `SPEC_SETTINGS` with `special_end`. Whichever PR merges second takes that.
2. **KE2's top-1M dictionary and Rust encoder** are not public. The checks with the real files need them:
   - the dictionary's `vocab_size`, EOS id and reserved block (`--special-start` and `--special-end`) and its sha256;
   - how the encoder hands ids to the writer. The writer encodes with `tokenizers`; a separate encoder binary needs a writer
     path that reads its ids;
   - `prepare_run.py` pins p1536's values, so the run of record needs the new pins.
3. **G6's training loader** (`dataio/loader.py`, `prepare_fineweb.py`) is tied to the 131,072-id Brahmic tokenizer.
   `open_shard`, which the checks use, reads only the header and size, so it is not affected. Team 6 owns the loader for a
   1M vocabulary.
4. **The S3 read-back against the real bucket** is TSAI's: it needs the bucket's credentials. moto stands in for it here.
