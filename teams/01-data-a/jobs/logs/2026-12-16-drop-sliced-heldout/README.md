# T01: "intermediates": "drop" keeps a held-out part with documents outside the validation slice (16 Dec 2026)

With `"intermediates": "drop"`, once reconcile has passed, the runner deletes from `deduped/` and `final/` the Parquet of
every part whose kept documents are all `in_shard` or `left_out:<reason>` (`run_pipeline.py`, `droppable_parts`).

With `stages.shards.split: all` and a validation slice (`validation_fraction` below 1), a held-out document outside the
slice is `left_out:not_in_slice`. It is in no shard, it is held-out data that a larger slice takes, and `final/heldout/`
is its only filtered copy (the README's drop table says so of the held-out set). Counted as accounted for, it let a drop
delete that held-out part. The other reasons (`secret`, `empty`, `special`, `roundtrip`, `oversize`) are documents no
shard can take, and still count.

No run on main has been hit: every job config keeps its intermediates, and production uses `validation_fraction: 1.0`.

## What changed

- **`teams/01-data-a/pipeline/run_pipeline.py`:** `droppable_parts` keeps a part with any `left_out:not_in_slice`
  document. The docstrings and the `--plan` line say "left out as unusable".
- **`teams/01-data-a/pipeline/README.md`:** the drop's wording, and a row of the drop table for a held-out part written
  with a validation slice.
- **`teams/01-data-a/shards/tests/test_pipeline_shards.py`:** a new test through the real runner and the real
  `run_shards.py` and `shard_writer.py` (G6's baseline tokenizer, `any_tokenizer`), with `split: all`, then the run resumed
  at reconcile with `"intermediates": "drop"`. With a slice of 0.5, the held-out part stays; with the whole held-out set,
  both parts go.
- **`teams/01-data-a/pipeline/tests/test_run_pipeline.py`:** `left_out:not_in_slice` joins the statuses that keep a part
  in the drop's own status test.

**Commit 2 (review of `e117918a`).** `droppable_parts` names the reasons that may go, not the one that keeps a part: a
`left_out:<reason>` with a reason of `reconcile_shards.REASONS` (`secret`, `empty`, `special`, `roundtrip`, `oversize`),
the list reconcile builds each `left_out:<reason>` from. Any other `left_out` status keeps the part, so a reason the writer
may add for data held back on purpose is kept by default. `test_part_invariants.py`'s test of the writer's list now ties
`reconcile_shards.REASONS` to it too, and the drop's status test adds a made-up `left_out:held_back` (fails on `e117918a`).
Same result today: the writer has no other reason.

## Results

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1), in copies of main at `b4838a31` and of
main with this change (no `.git`).

| Run | main | this branch |
|---|---|---|
| the new and changed tests ([`tests.txt`](tests.txt), sections 1 and 2) | 2 failed, 1 passed: with the slice, `deduped/` and `final/` lose the held-out part | 3 passed |
| `test_pipeline_shards.py` whole (section 3) | 1 failed, 6 passed | 7 passed |
| the suites that load `run_pipeline.py` (section 4) | 1,781 passed, 2 failed (the two above) | 1,783 passed |
| `droppable_parts` on 5,000,000 kept documents, 200 train and 50 sliced held-out parts ([`timing.txt`](timing.txt)) | drops 250 parts, the 50 held-out ones too | drops the 200 train parts, leaves the 50 held-out ones |
| commit 2: the changed tests on `e117918a` and on commit 2 ([`tests.txt`](tests.txt), section 5) | `e117918a`: 1 failed (`left_out:held_back`), 3 passed | 4 passed |
| commit 2: `pipeline/tests`, `test_pipeline_shards.py` (section 6) | | 1052 passed, 9 skipped; 7 passed |

## Speed

`droppable_parts` reads two columns of `reconcile_docs.parquet` a batch at a time and groups them by part and status, as on
main. The change adds one comparison per (part, status) group, not per document.

| Stage | main | this branch |
|---|---:|---:|
| `droppable_parts`, 5,000,000 kept documents, best of 3, two alternating runs | 0.22 s, 0.22 s | 0.22 s, 0.22 s |
| `test_pipeline_shards.py` (7 tests, the new one with both fractions among them), one after the other | 54.47 s | 53.08 s |
| commit 2: `droppable_parts`, the same 5,000,000 documents, `e117918a` and commit 2 alternating, twice | 0.21 s, 0.21 s | 0.21 s, 0.21 s |

- **No Python loops over rows, documents, tokens or pairs:** yes.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): two hits of the loop pattern, the word "for" in docstrings.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest -q -p no:cacheprovider --tb=line teams/01-data-a/shards/tests/test_pipeline_shards.py
    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/pipeline/tests --ignore=teams/01-data-a/pipeline/tests/test_finish_data_a.py -k "not leak"
    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests --ignore=teams/01-data-a/shards/tests/test_leak_check.py -k "not leak"
    python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-drop-sliced-heldout/timing_droppable_parts.py

## Not covered

- **Real data:** TSAI's hold of 8 Dec stops shard runs, and a drop needs shards. The end-to-end check is the new test, on
  synthetic parts through the real runner and shard writer.
- **`test_finish_data_a.py`, `test_leak_check.py` and the leak tests:** left out, as they belong to #1990.
