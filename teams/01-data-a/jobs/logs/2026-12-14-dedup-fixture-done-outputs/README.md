# T01: the dedup tests' streamed-store fixture writes done markers the way stream_v1.py does (14 Dec 2026)

Task 1 of Team 1's list: 14 tests of `teams/01-data-a/dedup/tests/` fail on main.

## What was wrong (checked, not taken from the list)

`stream_store()` in `test_global_dedup.py` wrote each done marker as `{"part": <id>}`. Since #1672 (V3-LD-002) the store
reading in `teams/01-data-a/pipeline/store_layout.py` (`read_marker`, `upload_dir`, `upload_dir_strict`) refuses a marker
without `outputs` and does not fall back to a folder listing. `global_dedup.py` reads each part's folder through
`store_layout.upload_dir`, so every test that builds a streamed store stops at
`<part>: the done marker lists no outputs (missing, empty or not a list)`.

- On `upstream/main` (`83af1b61`): `tests/` of the dedup folder gives 14 failed, 575 passed ([`run.txt`](run.txt)). All 14
  fail with that one text (12 as `global_dedup.Fatal`, 2 as a `pytest.raises(match=...)` that expected another message and
  got this one); 4 are in `test_global_dedup.py` and 10 in `test_global_dedup_sharded.py` (`stream_store` is imported there).
- The cause is the fixture only. The production code is correct: the marker `stream_v1.py` writes is
  `{"part", "outputs", "at", "attempt", "worker", "fingerprint", "identity", pins}` with
  `outputs = [{"key", "bytes", "sha256"}]`, and the reader asks only for `outputs`.
- `test_global_dedup_attempt_layout.py` did not fail: it had its own `list_outputs()` that added `outputs` to each marker,
  a local workaround for the same gap. That helper is removed (the fixture now does it).

## What changed (tests only)

- `test_global_dedup.py`
  - new `write_done_marker(store, pid)`: lists every file under `out/<pid>/` as `{"key", "bytes", "sha256"}` (keys relative to
    the store, in the order `upload_verified` lists them) and writes `{"part", "outputs", "at", "attempt"}`.
  - `stream_store(..., attempt=ATTEMPT)`: files go under `out/<part id>/<attempt>/`, the layout `stream_v1.py` writes since
    #1604 (before, the fixture used the legacy layout that no run produces any more). `attempt=None` still gives the legacy
    layout.
  - `test_one_part_name_in_two_uploads_is_refused`: the copied upload gets its own marker (`write_done_marker`) instead of
    `{}`, so the test reaches the check it was written for ("in two uploads").
- `test_global_dedup_attempt_layout.py`: asks for the legacy layout explicitly (`attempt=None`), the layout its
  `to_attempt_layout()` converts; `list_outputs()` and its `hashlib` import go.
- New `test_global_dedup_fixture_marker.py` (5 tests, 2 s): the fixture's `outputs` equal what Team 2's own
  `stream_v1.upload_verified()` returns for the same files (same keys, bytes, sha256, order); `store_layout`'s strict
  reading accepts every fixture marker and finds every listed object on disk with the listed size and sha256; the legacy
  layout is read as legacy; a marker without `outputs` is still refused (the reader's contract); a streamed run reads the
  committed attempt folder.

No file outside `teams/01-data-a/dedup/tests/` and this folder changes. No pin, no pack table, no production code.

## Results

Machine: a local machine, CPU. Python 3.13.18, pytest 9.1.1.

| Run | Before | After |
|---|---|---|
| `tests/` of the dedup folder ([`run.txt`](run.txt), [`tests.txt`](tests.txt)) | 14 failed, 575 passed, 66.58 s | 594 passed, 70.60 s |
| the 4 files of this change | | 78 passed, 43.88 s |
| the new file on the old fixture ([`run.txt`](run.txt)) | 4 failed, 1 passed (the reader's contract test) | 5 passed |
| `shards/tests/test_shard_blocks.py` (loads `stream_v1.py` the same way) | | 16 passed, 2.96 s |

594 = 575 + 14 + 5 new.

The failing-before test is the new file: run on the old fixture it fails 4 of 5 (no `outputs` in the marker; no
`attempt` argument; the strict reading refuses the store; the run stops at "lists no outputs"). The 14 are the failing set
that now passes.

## The fixed tests still test what they were written for

Each edit was made to the code under test, the 78 tests were run, the edit was reverted ([`mutations.txt`](mutations.txt),
[`mutate.py`](mutate.py)):

| Edit | Tests that fail |
|---|---|
| M1 `global_dedup.py`: do not compare a part's cleaned sha256 with its part manifest | `test_a_part_manifest_must_match_its_signature_files` |
| M2 `global_dedup.py`: allow one part name in two uploads | `test_one_part_name_in_two_uploads_is_refused` |
| M6 `global_dedup_sharded.py`: drop every candidate pair | 4 sharded drop-list tests |
| M7 `global_dedup_sharded.py`: keep math pairs whose number sets differ | the same 4 |
| M8 `global_dedup.py`: pair threshold + 0.3 | 11 (7 in `test_global_dedup.py`, 4 sharded) |
| M5 `store_layout.py`: read `out/<id>/` instead of the marker's folder | 18 (every streamed test, both attempt-layout tests, 2 of the new) |
| M3 `global_dedup_sharded.py`: pair threshold - 0.3 | none |
| M4 `global_dedup_sharded.py`: drop the 50-word floor for prose pairs | none |

M3 and M4 are not caught. The made-up pairs sit far from the sharded verify step's threshold and well over 50 words, so
those two lines are not pinned by these tests. This is not new and not caused by the fixture; it is a gap in the sample
data, left as it is here.

## What this does not prove

- That a real run's done marker is accepted: the fixture is checked against `upload_verified()` and the reader on a local
  folder, not against a store written by a full `stream_v1.py` run or an S3 store.
- The fixture's marker leaves out `worker`, `fingerprint`, `identity` and the pins. The readers here do not read them; a
  reader that did (the identity checks in `stream_v1.py`) is not exercised by this fixture.
- The listed `bytes` and `sha256` of a part manifest are not re-checked after a test edits that manifest
  (`test_a_part_manifest_must_match_its_signature_files`); `global_dedup.py` does not check them either.
- Nothing about dedup results on real data. No pipeline code changed.
- `teams/01-data-a/jobs/logs/2026-12-05-r2b-full-sample/scripts/build_store.py` still writes `{"part": <id>}` markers (a
  record of an earlier run, not a test); it is not touched.
