# read_shards_strict.py fails a shard manifest whose .bin is missing (audit of 17 Dec, R8)

`read_shards_strict.py` found shards only by their `.bin` files. A shard whose `.bin` was lost, with its manifest still in
the folder, was skipped: the folder passed with one shard fewer. It now also finds the shard manifests (JSON objects with a
`payload_sha256`, as `shard_writer.py` writes them) and reports one without its `.bin` as `manifest has no .bin`. The run's
own files (`shards_summary.json`, `cleaning_pipeline.json`, `*.quality_report.json`) are skipped by name and never read.

## Tests

`test_read_shards_strict.py`: 21 passed, and the tests of the reader's two callers, `test_native_canary_v10.py` (32) and
`test_native_route.py` (18), pass (`tests.txt`), one laptop, CPU. Two new tests:
- `test_a_manifest_whose_bin_is_missing_fails`: one good shard and one orphan manifest. Before the fix it passed
  (`"shards": 1`, exit 0); now it fails, with the orphan's line.
- `test_files_that_are_not_shard_manifests_are_not_counted`: the near miss. A good shard with the run's summary, record and
  quality report still passes.

## Real shards (`real_shards.txt`)

| Folder | Before | After |
|---|---|---|
| sample-1pct release, 80 shards | 80 shards | 80 shards, output byte for byte the same |
| local 5-pack batch run, 63 shards (with the summary, record and quality reports) | 63 shards | 63 shards, output byte for byte the same |
| the sample-1pct release with one `.bin` and its index removed | 79 shards: the missing one skipped | 80 shards, `cadj-commits-train-000000.json: manifest has no .bin` |

These are p1536 shards, so every shard fails the dictionary pin on both versions, as in `2026-12-15-strict-reader-doc-count`.

Speed: one more pass over the folder's JSON files. On the 80- and 63-shard folders the reader took 0.36 s and 3.49 s
before and 0.23 s and 1.59 s after; the before runs came first, so the gap is the file cache, not the change. The grep audit has no hits in the added lines (`grep_audit.txt`).
In the run, the finish's `verify_shards.py` already reports a manifest whose payload file is missing; this closes the gap in
the reader's command line. `native_canary.py` and `native_route.py` import the reader but list the `.bin` files themselves
and call `check_shard`, so they do not change (their tests pass: 32 and 18, `tests.txt`) and still do not see an orphan
manifest.
