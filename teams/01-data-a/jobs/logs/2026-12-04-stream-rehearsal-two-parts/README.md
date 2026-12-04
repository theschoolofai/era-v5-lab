# Two-part stream rehearsal: global dedup, reconcile, verify_shards (TSAI closure list item 3, 4 Dec 2026)

TSAI's item 3 for 01 Data A: run `global_dedup` and the reconcile on the rehearsal store of two parts and post the log;
run `verify_shards.py` strict on every rehearsal shard. TSAI's answers: the store is ours to make, by streaming two parts
of sample v0 with `stream_v1.py` and Team 1's stages (cleaner v1.3, MinHash on, the p1536 tokenizer); the shards stage
uses the no-F2 mode of #1392, since the production run has no F2 step; "strict" means without `--allow-no-header-sha`.

**Result:** both parts streamed and uploaded; `global_dedup.py` complete with every invariant true; the reconcile `ok` and
both part manifests stamped; `verify_shards.py`: 0 problems in both shard folders. Main `bd7da834`, code and configs
unchanged.

## What was run

`scripts/run_all.sh`, end to end from a cold start, one laptop (CPU, Python 3.12.10, numpy 2.4.3, pyarrow 23.0.1,
tokenizers 0.23.1). Wall time **34 s**.

| Step | What | Result | Wall | Peak RSS |
|---|---|---|---|---|
| 01 | `make_raw.py`: 100 rows a split of each of the 38 approved packs, from the week-1 pack files | 76 raw parts | 1.3 s | 259 MB |
| 02 | `build_inventory.py` | input manifest `7298ba02…`, byte-identical to the committed `inputs/input_manifest.json` | 0.2 s | 57 MB |
| 03 | `prepare_run.py` | refused: the local H3 model is not the LaBSE pin (an H3 check; H3 is not run here) | 0.5 s | 122 MB |
| 04 | the bundle | `pack_metadata.json` from the committed `inputs/` (what `prepare_run.py` wrote for the run of record) | | |
| 05 | `run_pipeline.py --config jobs/2026-12-04-corpus-v1-stream-v13/inputs/run_clean.json` | the run of record: 7,600 rows in, 7,313 out; `cfg/clean.json` `fe9534f1…`, byte-identical to the committed copy; `pipeline_manifest.json` differs from the committed one only in the commit, the Python version, a local path, the pipeline code's sha256 and the clean output's files (841, against 765: one `.url.npy` per part, `part_signature/3` of #1390) | 17.0 s | 451 MB |
| 06 | `scripts/make_queue.py` | 2 parts, each with its `part-claim-v1` file; queue sha256 `f9117b23…` | 0.2 s | 52 MB |
| 07 | `stream_v1.py run`, stages `stages.json` | done 2, failed 0; 17 files a part uploaded and read back | 11.5 s | 392 MB |
| 08 | `global_dedup.py`, the committed `jobs/2026-12-04-corpus-v1-stream-v13-global-dedup/global_dedup.json` | complete: 190 documents in, 0 dropped | 1.0 s | 122 MB |
| 09 | `reconcile_drop_list.py` (check) | `ok`; 2 parts, both "to name" | 0.1 s | 21 MB |
| 10 | `reconcile_drop_list.py --stamp` | `ok`; 2 parts, both "named now" | 0.1 s | 21 MB |
| 11 | `verify_shards.py --final <clean output>`, without `--allow-no-header-sha`, on each shard folder: files, format, header sha256, pack, tokenizer, and each shard's first and last document against the kept clean output | 0 problems, 0 problems | 0.9 s each | 215 MB |

The parts, `stages.json`: clean (`clean_job.py --claim`), shards (`run_shards.py --no-f2` on the clean output), then
`scripts/keep_clean.py`, which passes the shards output on byte for byte (stream_v1.py uploads only the last stage's
output) and keeps the clean output, which `verify_shards.py --final` needs and the stream deletes after the upload.

| Part | Raw sha256 | Docs | Tokens | F2 | Signature files | Drop list |
|---|---|---|---|---|---|---|
| `train/code-go/part-00000` (R7's test part) | `74110f68…` | 90 | 81,638 | not run by decision; `decontam_set_sha256` "" | 8 (`part_signature/3`, with `.url.npy`) | `11360cc5…`, applied, 0 dropped |
| `train/en-fineweb-edu/part-00000` | `a47f663c…` | 100 | 97,524 | not run by decision; `decontam_set_sha256` "" | 8 | `11360cc5…`, applied, 0 dropped |

Global dedup (`logs/global_dedup_summary.json`): 190 in, 0 dropped, 0 qualifying pairs, 0 unresolved text/code pairs;
rule 2 from the signature files' has-url bytes; `same_as_single_machine_path: true`; all six invariants true; the queue's
sha256 and both part manifests checked. The drop list is empty: the two parts hold no exact or near copy. LSH found no
candidate pair (no word or code bucket with 2 or more documents; 79 of the 90 code documents eligible) and there is no H1
group, so `dedup.py`'s rules decided nothing. This run checks the path from the store to the stamped part manifests, not a
dedup decision.

`global_dedup.py` covers H1 (exact copies) and H2 (MinHash near copies, with `dedup.py`'s rules); its stages are `load`,
`h1`, `lsh`, `verify_words`, `rules` and `dedup`. It removes the `h3` setting before it calls `dedup.py`
(`global_dedup.py:512`) and reads no text, so H3 (cross-lingual, LaBSE) is not part of the streamed path. Both parts here
are outside H3's scope (Indic and English prose pairs) in any case.

## Known-duplicate control

The run above drops nothing, so a control checks a real drop. `scripts/run_control.sh` streams the same two raw parts
plus `train/code-go/part-00001.parquet`, a byte copy of `train/code-go/part-00000.parquet` (raw sha256 `74110f68…` both),
into a store of its own, then runs the same steps. `control/global_dedup_control.json` is the committed config with only
`store`, `queue` and `out` changed (`control/logs/c01_config_diff.txt`); `control/stages_control.json` is `stages.json`
with only the kept clean outputs' folder changed. `scripts/check_control.py` checks the expected result
(`control/logs/c08_check_control.log`). Wall time 24 s.

| Step | Expected | Result |
|---|---|---|
| stream, 3 parts | done 3 | done 3, failed 0; 19.1 s |
| `global_dedup.py` | 280 in; the 90 rows of one code-go part dropped, each kept copy the same row and doc_id in the other | **as expected**: 280 in, 90 dropped, all in `part-00001`, each kept copy `part-00000` at the same row and doc_id; reason H1, priority rule 4, within pack; every invariant true |
| reconcile, check and `--stamp` | `ok`; 90 dropped stamped in `part-00001`, 0 in the others | **refused**, nothing stamped: "1 shard_id(s) found more than once across the parts' folders, e.g. ['code-go-train-000000']: each worker numbers its pack's shards from 000000, so the loader would refuse them" |
| `verify_shards.py`, each of the 3 shard folders | 0 problems | 0 problems in each |

The refusal is the gap that `shards/tests/test_streaming_provenance.py::test_two_parts_of_one_pack_from_two_workers`
describes: two parts of one pack reconcile only with unique shard numbers, "not yet given by the stream". `run_shards.py`
takes no first shard number, so each part's shards start at `<pack>-<split>-000000`. The main run above passed because its
two parts are in different packs. A production stream with two or more parts of one pack is refused the same way, all or
nothing, until the stream gives each part its own shard numbers.

## Speed

- Hardware: one laptop, CPU only.
- End to end: 34 s wall from a cold start; per step as above.
- No Python loops in pipeline code: yes. Every stage is main's code, unchanged; the rehearsal's own scripts are
  `make_queue.py` (a loop over the 2 parts) and `keep_clean.py` (two folder copies).
- Sync check: TODO on CUDA (nothing here runs on a GPU).

## Tests

`tests.txt`: `test_global_dedup.py`, `test_streaming_provenance.py`, `test_verify_shards.py` and `test_stream_v1.py` on
main `bd7da834`: 284 passed.

## Files

| File | What |
|---|---|
| `scripts/run_all.sh` | the run, from the repository root: `bash <this folder>/scripts/run_all.sh <week-1 packs dir> <log dir>` |
| `scripts/make_queue.py`, `stages.json`, `scripts/keep_clean.py` | the queue and the per-part stages |
| `scripts/run_control.sh`, `scripts/check_control.py`, `control/` | the known-duplicate control: its config, stages and logs (`control/logs/`), with the same files as `logs/` |
| `logs/00_env.txt` … `logs/12_wall.txt` | each step's output, with `/usr/bin/time -l` |
| `logs/global_dedup_summary.json`, `logs/drop_list.csv`, `logs/reconcile_check.json`, `logs/reconcile.json` | the outputs of steps 08 to 10 |
| `logs/store/<part>/` | each part's shard manifest, `shards_summary.json` and part manifest (after `--stamp`), from the store |
| `logs/queue_repo_relative.jsonl` | the queue with repository-relative urls (the run's own file, with local paths, has sha256 `f9117b23…`) |
| `tests.txt` | the test command and its last lines |

No Parquet, token or signature file is committed.
