# T01: finish_data_a store check on converted and split parts, before and after #1949 (13 Dec 2026)

`finish_data_a.py` was run on two real streamed stores, first with main `0863fad3` and then with #1949 (`f8910d12`).
On main its first step, `store_check` (`part_invariants.py --store`), fails every part; with #1949 the whole finish
completes. Nothing else changed between the two runs: the same stores, configs and pins.

## Stores

Both were streamed on one worker with main `0863fad3`, the stage file `stages_top1m_v14.json`
(`hub_to_part_v1` part stage, cleaner 1.5, MinHash off, no F2), the indic3 dictionary (`12940dda…`), encoder v2
(`f88045b1…`) and a local store (`"s3": null`).

| Store | Queue | Parts | Rows in | Written | Tokens | Shards |
|---|---|---|---|---|---|---|
| `ind-sa-fw2-whole` | `run_second_pack.sh`, `PACK=ind-sa-fw2`: one Hub file of 88,005,869 bytes | 1 | 21,453 | 20,808 | 35,254,762 | 1 |
| `ind-sa-ind-or-split` | `make-queue --pack ind-sa-fw2 --pack ind-or-fw2 --split-bytes 134217728`, 2 workers: the same file, and 11 sub-parts of a 1,373,319,465-byte file | 12 | 1,319,641 | 1,318,996 | 455,702,308 | 12 |

## Results

| Store | `part_invariants.py` | `store_check` | `raw_link` per part | `verify_shards` | Receipt |
|---|---|---|---|---|---|
| `ind-sa-fw2-whole` | main | **fail**: 1 of 1 part, "the part manifest's raw sha256 is not one of the queue entry's files" | | not reached | `failed` at `store_check` |
| `ind-sa-fw2-whole` | #1949 | **pass** | `converter claim` 1 | pass | `complete`, `local_only` |
| `ind-sa-ind-or-split` | main | **fail**: 12 of 12 parts, the same message | | not reached | `failed` at `store_check` |
| `ind-sa-ind-or-split` | #1949 | **pass** | `converter claim` 12 | pass, 2 sampled parts | `complete`, `local_only` |

Each receipt records the sha256 of every script the finish ran (`scripts_sha256`). Between the main and the #1949
runs only `part_invariants` differs: `27b1437c…` (the file at `0863fad3`) and `ff7804bf…` (the file at `f8910d12`);
`r2b`, `reconcile`, `verify_shards` and `s3_readback` are the same. R2b and the reconcile steps are skipped with MinHash
off, the S3 read-back with `"s3": null`.

Why main fails, for the whole file (`evidence/ind-sa-fw2-whole/`):

| | sha256 |
|---|---|
| `queue.jsonl`: the Hub file as downloaded | `4faaa6415db18902d18a0627d59babb158e13b7b3f2baf00c3497b9dc78cb6c7` |
| `part_manifest.json`: `raw_input`, and `clean.claim` (`converter: hub_to_part_v1`) | `f921444314d0287ba8abd187ec8f8dde4a48ba43a23435220163b6f2f090901a` |

The 11 sub-parts are linked the same way: each claim gives `hub_path`, `revision` and `row_groups`, which #1949 checks
against the queue line's url and `row_groups`, and `source_rows` against its `rows`.

Not covered by these stores: `stream_v1`'s own claim of a sub-part (a stage file with no converter) and a `.txt`
piece. Both are covered by #1949's unit tests only.

## Files

`evidence/<store>/`, counts, ids and sha256 only (no document text):

| File | Shows |
|---|---|
| `main_store_check.log` | main's failure, one line per part |
| `main_finish_receipt.json`, `fix_finish_receipt.json` | the finish's result, each step's status, and `scripts_sha256` |
| `fix_part_invariants.json` | #1949's report: every balance, and `raw_link` per part |
| `queue.jsonl`, `part_manifest.json` (whole-file store only) | the two sha256 values above |

Paths in these copies were changed after the runs: the absolute repository root was cut, so paths read from the
repository root; other home paths start with `~/`; and the run folders are named `rehearsal-e2e1-sa` and
`out/rehearsal/e2e2`. Each receipt's `config_sha256` is the hash of the config as run, so a config rebuilt from the
paths shown here does not match it. Only the locations changed: the stores, pins and results are the ones the runs used.

## Reproduce

From the repository root at the commit under test, with `DICT_DIR`, `ENCODER`, `BYTE_TABLE_DIR`, `BYTE_TABLE_SHA256`,
`DICTIONARY_SHA256`, `SCRIPT_COMMIT` and `PY` set:

```bash
# the whole-file store
RUN_ID=rehearsal-e2e1-sa PACK=ind-sa-fw2 SOURCE_LIST=teams/02-data-b/supply/source_list_v1_files.csv \
  bash teams/02-data-b/pipeline/upload/run_second_pack.sh
# the split store
Q=out/rehearsal/e2e2
$PY -I teams/02-data-b/pipeline/stream_v1.py make-queue --source-list teams/02-data-b/supply/source_list_v1_files.csv \
  --registry teams/02-data-b/registry/source_registry_v1.csv --lanes teams/02-data-b/supply/source_list_v1_caps_1t.csv \
  --pack ind-sa-fw2 --pack ind-or-fw2 --split-bytes 134217728 --pilot-ledger $HOME/v5bench/queue/pilot_ledger.json --out $Q/queue.jsonl
$PY -I teams/01-data-a/pipeline/verify_sample.py plan --queue $Q/queue.jsonl --out $Q/verify_sample.json
QUEUE=$Q/queue.jsonl VERIFY_SAMPLE=$Q/verify_sample.json STORE=$Q/corpus/shared WORK_ROOT=$Q/work \
  STAGES_TEMPLATE=teams/02-data-b/pipeline/stages_top1m_v14.json DATASET_VERSION=corpus-v1 \
  PILOT_LEDGER=$HOME/v5bench/queue/pilot_ledger.json PREFIX=e2e IDLE_SHUTDOWN=60 \
  bash teams/02-data-b/pipeline/start_workers.sh start 2
# each store: the finish config as run is each receipt's "config"; its expect_pins file held cleaner_sha256 and
# tokenizer_sha256 from teams/02-data-b/pipeline/pins_v1.json, and script_commit 0863fad3...; then
$PY -I teams/01-data-a/pipeline/finish_data_a.py --config <store folder>/finish.json
```
