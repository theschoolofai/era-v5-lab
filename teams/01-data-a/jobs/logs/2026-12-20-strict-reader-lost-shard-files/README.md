# read_shards_strict.py fails a shard whose .bin is gone, whichever of its files is left (review of c0a02563)

At `c0a02563` the reader found a lost shard only by a manifest with a `payload_sha256`. Two cases still let the folder pass:
a manifest with `schema_version: shard-v1` but no `payload_sha256`, and a corrupt manifest with its `.idx.npy` left. Both
are a shard's file left without its `.bin`. `shard_writer.py` writes the `.bin` first, then `.idx.npy`, `.docs.parquet`,
`.quality_report.json` and `.dump.md`, and the manifest `.json` last. So the reader now reports a shard as lost when its
`.bin` is missing and one of these is there:
- any of `.idx.npy`, `.docs.parquet`, `.quality_report.json`, `.dump.md`;
- `<name>.json`, unless it reads as JSON and is not a shard manifest (a manifest has a `payload_sha256` or a `shard-v*`
  `schema_version`). A `.json` that does not parse may be a manifest, so it counts.

`shards_summary.json` and `cleaning_pipeline.json` are skipped by name, as before. The line for a lost shard changes from
`{"shard": "<name>.json", ..., "problems": ["manifest has no .bin"]}` to
`{"shard": "<name>.bin", ..., "problems": ["no .bin; its other files are here: <its files>"]}`. Only a `.json` with no
`.bin` and none of its shard's other files is opened now; before, every `.json` but the run's files and the quality
reports was.

## Tests (`tests.txt`)

`test_read_shards_strict.py`: 30 passed, one laptop, CPU. New:
- `test_a_shard_whose_bin_is_gone_fails_whichever_of_its_files_is_left`, 8 cases: the review's two, a `shard-v0` manifest
  without `payload_sha256`, a corrupt manifest alone, and each of the other four files alone. On the reader at `c0a02563`
  all 8 fail: the folder passes (`"shards": 1`, exit 0).
- `test_a_json_that_reads_and_is_not_a_shard_manifest_is_not_counted`, the near miss: JSON of another schema, an object
  without a schema, and a list, beside a good shard; the folder still passes, on both versions.

`test_a_manifest_whose_bin_is_missing_fails` now expects the new line. The tests of the reader's two callers pass:
`test_native_canary_v10.py` (32) and `test_native_route.py` (18). They call `check_shard`, which does not change. The
PR's test command (the strict reader's tests and every test that reaches `check_shard()`): 132 passed, 1 skipped.

## Real shards (`real_shards.txt`, `scripts/real_shards.sh`)

| Folder | Before (`c0a02563`) | After |
|---|---|---|
| sample-1pct release, 80 shards | 80 | 80, output byte for byte the same |
| local 5-pack batch run, 63 shards (with all of the writer's files) | 63 | 63, output byte for byte the same |
| out folders of two local streamed runs, 2 and 3 parts (with each part's `minhash/` and `parts/` JSON) | 2 and 3 | 2 and 3, output byte for byte the same |
| the sample-1pct release, one shard's `.bin` and `.idx.npy` gone, its manifest kept without `payload_sha256` (review case 1) | 79, the shard skipped | 80, the shard reported with its `.json` |
| the sample-1pct release, one shard's `.bin` gone, its manifest cut in half, its `.idx.npy` kept (review case 2) | 79 | 80, the shard reported with its `.idx.npy` and `.json` |
| the 5-pack run, one shard's `.bin` and manifest gone, its other four files kept | 62 | 63, the shard reported with its four files |

The copies are folders of links to the real files, with the case's files removed or replaced. These are p1536 shards, so
every shard fails the dictionary pin on both versions.

Speed: one listing of the folder, and only a lone `.json` is opened. On the 5-pack run, three rounds of both readers give
3.49, 1.60, 1.39 s before and 1.73, 1.26, 1.43 s after: no change beyond the file cache. The grep audit has no hits in the
added lines (`grep_audit.txt`).

Not changed: a corrupt manifest beside its `.bin` still stops the reader with a traceback (exit 1, so the folder does
not pass), not a problem line.
