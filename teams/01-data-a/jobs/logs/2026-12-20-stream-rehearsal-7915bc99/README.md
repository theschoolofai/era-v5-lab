# T01: stream-piece rehearsal on main `7915bc99` (20 Dec 2026)

**Asked by the instructor, 20 Dec:** run the stream-piece rehearsal again on main `7915bc99` (the merged #2343 and #2353), with one IndicCorp stream pack and the two packs that passed on 19 Dec, rehearsal profile, local stores, and report FINISH_OK or FINISH_FAILED for each pack and the commit.

**Result: all three packs `FINISH_OK` on `7915bc99`.** On 19 Dec, at `9e6c2f54`, the stream pack `ind-brx-indiccorp` failed the finish at Team 1's store check (`0 files queued`). The fix (#2351) is in main with #2343. Here the brx part links as a `stream piece claim`, and the release is complete.

## Setup

| | |
|---|---|
| Machine | one VM: 8 vCPU (x86-64), 16 GB RAM, 70 GB disk, Ubuntu 24.04, Python 3.12 |
| Code | main `7915bc99`, a fresh clone; the node runs from the code archive built from it (no `.git`) |
| Dictionary, encoder, byte table | TSAI's indic3 archive, as on 19 Dec; the node release checks pass (`evidence/01-commit-tests-build.txt`) |
| Packs | `ind-brx-indiccorp` whole (45 MB, one stream piece), `ind-sa-fw2` whole (one Hub file), `math-finemath` with a 3% cap (2 of 64 files, 6 row-group sub-parts); the same caps as 19 Dec |
| Regions | east: `math-finemath`; west: `ind-brx-indiccorp`, `ind-sa-fw2` (`split_control.py`: 79.9% / 20.1%) |
| Workers | 2 per region pack run, 4 encoder threads each (`run_manifest.py workers`), unmanaged, 60 s idle shutdown |
| Stores | local folders; finish with `FINISH_PROFILE=rehearsal NO_S3_READBACK=1` |
| Run of record | the v1.4 one: MinHash off, so the finish's dedup steps (`r2b`, `reconcile_*`, `stamped_check`) are skipped for every pack, as in the real run |

## The three results

| Pack | Workers | Finish | Store-check link |
|---|---|---|---|
| `ind-brx-indiccorp` (IndicCorp stream pack) | 1 of 1 done | **FINISH_OK** | `stream piece claim` |
| `ind-sa-fw2` | 1 of 1 done | **FINISH_OK** | `converter claim` |
| `math-finemath` | 6 of 6 done | **FINISH_OK** | `converter claim` (6 parts) |

Also: `RELEASE_COMPLETE accepted 3 of 3`; every pack's `store_check` and `verify_shards` passed; a second finish into the same folders skips all three packs as already accepted. The brx part manifest's claim carries `piece_sha256` `59e67eff…`, which is the pinned sha256 of `data/bd.txt` in `source_list_v1_files.csv` (one piece covers the whole file).

## Extras on the same commit

Not asked for; run because the real run uses these paths and they had not run end to end.

| Check | Result |
|---|---|
| Tests on the VM | `test_footer_plans_v5.py` 17 passed, five runs in a row; `test_store_invariants.py` 59 passed, 2 skipped |
| The west packs into an S3 store (own bucket, instance role) | both packs done; finish with the S3 read-back: both `FINISH_OK (s3_verified)` in the rehearsal profile, and in the **production** profile (`UNMANAGED_RUN=1`) |
| Managed workers on S3 (fence record as the launcher writes it, `ERA_FENCE_SLOT`, `ERA_ATTEMPT=w1`), production finish with `FLEET_SPEC` | both `FINISH_OK (s3_verified)`, `profile=production`: the real run's finish setup |
| A replacement attempt: `w1` fenced 5 s after its last winner (S3 clock) | the finish refuses the `ind-sa-fw2` winner ("committed at 1797749275 by attempt w1, which was fenced at 1797749280 … nothing was fetched") and accepts brx |
| `requeue` on S3, dry run then `--apply` | only that part; its marker copied to `quarantine/done/` and read back, then `done/` deleted on its ETag |
| Attempt `w2` redoes the part; production finish | done; the new marker names `w2`; both `FINISH_OK (s3_verified)`. `w2` uploaded new objects (prefix `eeaa7cf5d702-002`, `w1`'s was `7b8d983db1d6-001`), so `w1`'s objects stay in the store, unreferenced |
| Dispatch order (`DISPATCH_FILE`, `math-finemath`, 2 workers) | `DISPATCH_OK`; after 60 s the claims are on queue lines 1, 2, 4, 5: worker 1 starts at group 0 and worker 2 at group 3, each with its part and the next one claimed ahead (in queue order it would be lines 1 to 4) |
| A sidecar for another queue | `refused: DISPATCH_FILE … names no part of this queue`, no claim |
| `ind-sa-fw2` run again (the warm-stage run below) | 9 of 10 outputs byte-identical with the first run, shard included; `shards_summary.json` differs (run details) |

## Findings

None blocks the run.

1. **`STAGE_WARM=1` never starts the warm stage server in a worker.** The workers run as `python3 -I teams/02-data-b/pipeline/stream_v1.py run …` (`start_workers.sh`). Under `-I` (Python 3.12: `safe_path`), the script's folder is not on `sys.path`, so `import stage_warm` in `stream_v1._spawn_warm` raises `ModuleNotFoundError`. The error is caught: `_WARM_OFF` is set and every stage runs the normal way, with no log line. On the VM the workers had `STAGE_WARM=1`, no `stage_warm.py serve` process ran, and the run took the same time as without it; the server starts when the folder is on `sys.path`. Reproduced on a laptop by loading `stream_v1` without its folder on the path. The unit tests pass because pytest puts the folder on the path. Outputs are unaffected (the fallback is the normal path), but a launcher that sets `STAGE_WARM=1` gets no speed-up and no message. A fix: `sys.path.insert(0, str(HERE))` before the import, as `dispatch_order` does for `run/`. Evidence: `evidence/08-warm-stage-finding.txt`.
2. **The over-long-row count of the acceptance record is never filled.** `finish_fetch.accept` adds up `oversized_rows` from the `claim.json` objects among a pack's winning objects. The workers do not upload the part stage's `claim.json`, and the cleaner's copy of the claim (`clean_job.claimed`) does not keep `oversized_rows`. In all 12 acceptance records here (7 finish folders, local and S3, rehearsal and production) `claims_read` is 0 and `oversized_rows` is `null`, and no store holds a `claim.json` (`evidence/09-store-layout.txt`). The test passes because it adds `claim.json` objects to the plan. Visibility only: rows above the read limit cannot be seen at acceptance.
3. Note: our fence record had no `generation` field, so the markers' `fence_generation` is `None`; TSAI's launcher writes a generation-0 record. The finish orders winners by the store's clock, not by generation.
4. Note: the refusal in the replacement-attempt check says "committed … after its fence" for a winner committed 5 s *before* the fence. That is the 10 s ambiguity margin working as meant; the message does not say so.

## Not repeated from 19 Dec

The pipeline code (`teams/01-data-a`, `02-data-b`, `04-ke2`) of `7915bc99` differs from 19 Dec's `9e6c2f54` only by the fix (`part_invariants.py` and its tests); #2353 changes three Team 10 files; the lock file is unchanged. So these 19 Dec checks were not run again: the fence with a partial setup and a superseded attempt on a local store, the queue refusals (bad `MATERIALIZE`, killed helper, missing pack), the archive built twice and the locked venv, and the finish refusals.

## Files

| File | What |
|---|---|
| `RUNBOOK.md` | the commands as run, with the expected results (the bucket is a placeholder) |
| `evidence/01-commit-tests-build.txt` | steps 1 to 6: commit, tests, caps, queues, archive, manifest, node release checks |
| `evidence/02-workers.txt` | step 7: workers, one `times` line per part |
| `evidence/03-finish-release.txt` | step 8: **the three results**, store-check links, release, finish steps, finish again |
| `evidence/04-records.json` | the release record, and the brx part's store-check report, finish receipt, acceptance record, part manifest and done marker |
| `evidence/05-s3-production.txt` | step 9: S3 store, finish with the S3 read-back, rehearsal and production |
| `evidence/06-managed-requeue.txt` | step 11A: managed run on S3, production finish with `FLEET_SPEC`, fence moved, requeue, part redone |
| `evidence/07-dispatch.txt` | step 11B: dispatch order, a sidecar for another queue |
| `evidence/08-warm-stage-finding.txt` | step 11C: finding 1 |
| `evidence/09-store-layout.txt` | every store object with its size (local and S3), what is left on the node, finding 2 |

Each evidence file is the VM's step outputs put together, one section per output file, in run order; the bucket name is replaced with `<bucket>` and the VM's host name with `<host>`.
