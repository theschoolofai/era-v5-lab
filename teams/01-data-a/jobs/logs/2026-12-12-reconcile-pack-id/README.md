# T01: the drop-list reconcile refuses a row of another pack (12 Dec 2026)

`teams/01-data-a/shards/reconcile_drop_list.py` checks a global drop list against the streamed parts before it is named in
their manifests. It keyed each row by split and part and never read the row's `pack_id`. Team 6's loader
(`teams/06-performance/dataio/mixture/droplist.py`) matches a row by `pack_id` first, and counts a row of a pack it does
not hold as `not_in_shards`. So a row whose `pack_id` is not its part's pack dropped nothing, and the reconcile still said
ok.

What changed:
- `reconcile()` refuses a drop-list row whose `pack_id` is not the `part.pack_id` its part manifest records. The problem
  names the part, the number of rows and the pack ids they give. As with the other refusals, nothing is stamped, and the
  part's status in the report is "drop list rows of another pack".
- `drop_rows()` reads `pack_id`, `split` and `part` with pyarrow's CSV reader, a block at a time, and counts each
  (`pack_id`, `split`, `part`) group with `group_by`. The old version looped over every row in Python (`csv.DictReader`).
  Part keys are made as before, with backslashes turned to slashes.
- `teams/01-data-a/shards/tests/test_streaming_provenance.py` has one new test,
  `test_reconcile_refuses_a_drop_list_row_whose_pack_id_is_not_the_pack_of_its_part`. Two streamed parts, of packs `pk-a`
  and `pk-b`, are sharded. One drop-list row gives `pk-b` for part `pk-a/part-00000.parquet`, and the summary names the
  changed drop list, so only the new check can catch it.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1, tokenizers 0.23.1, numpy 2.4.3), on this
branch from main at `3d7c3f8f`.

| Run | Result | Time |
|---|---|---:|
| the new test on main's `reconcile_drop_list.py` ([`before.txt`](before.txt)) | 1 failed: `assert not r["ok"]`, the row was accepted | 2.75 s |
| the reconcile tests of `test_streaming_provenance.py`, with the fix ([`run.txt`](run.txt)) | 10 passed | 3.17 s |
| the five test files that use `reconcile_drop_list.py` ([`tests.txt`](tests.txt)) | 203 passed, 4 skipped, 0 failed | 111.47 s |
| end to end, cold start: `test_finish_data_a.py` ([`e2e_run.log`](e2e_run.log)) | 55 passed, 2 skipped, 0 failed | 98.29 s (real 99.09 s) |

The 4 skipped tests are the S3 store tests, which need `moto`; it is not installed here.

The end-to-end run is Data A's post-stream phase (`finish_data_a.py`) on a made-up streamed store, with every step the
real script: `part_invariants.py`, R2b (`global_dedup_sharded.py`), `reconcile_drop_list.py` (check, then `--stamp`),
`part_invariants.py --stamped` and `verify_shards.py --final`. R2b drops real rows of `pk-a` and `pk-b` there, and the
reconcile passes them with the new check.

## Speed

| Stage (`--durations=0`, [`run.txt`](run.txt)) | Time |
|---|---:|
| setup of each reconcile test: two streamed parts cleaned, sharded and verified | 0.11 s to 0.49 s |
| one `reconcile()` call, `drop_rows()` included | 0.01 s to 0.02 s |

- **No Python loops over rows, documents, tokens or pairs:** yes. `drop_rows()` loops over the groups of a block (one per
  pack, split and part), not over rows.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): no host-device sync calls. The one hit, line 139, is a list over
  the store's folders.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest teams/01-data-a/shards/tests/test_streaming_provenance.py -k pack_id -q --tb=short -p no:cacheprovider

(on main's `reconcile_drop_list.py`: `before.txt`)

    grep -nE '\.item\(\)|\.cpu\(\)|\.tolist\(\)|\.numpy\(\)|nonzero|torch\.unique|masked_select|synchronize|empty_cache|DictReader|for r in|for row in' teams/01-data-a/shards/reconcile_drop_list.py
    python3 -m pytest teams/01-data-a/shards/tests/test_streaming_provenance.py -k reconcile -q --durations=0 -p no:cacheprovider
    python3 -m pytest teams/01-data-a/shards/tests/test_streaming_provenance.py teams/01-data-a/shards/tests/test_shard_blocks.py teams/01-data-a/shards/tests/test_store_attempt_layout.py teams/01-data-a/shards/tests/test_store_invariants.py teams/01-data-a/pipeline/tests/test_finish_data_a.py -q -rs -p no:cacheprovider
    /usr/bin/time -p python3 -m pytest teams/01-data-a/pipeline/tests/test_finish_data_a.py -q -p no:cacheprovider

## Not covered

- No run on a real store or drop list: TSAI's hold of 8 Dec stops shard runs. `drop_rows()` is not timed on a full-size
  drop list.
- The 4 S3 store tests did not run here (no `moto`).
