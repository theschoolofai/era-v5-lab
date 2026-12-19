# T01: read_shards_strict.py refuses a wrong manifest doc_count (15 Dec 2026)

`read_shards_strict.py` compared the manifest's `token_count`, `payload_sha256` and `index_sha256` with the file, but
not its `doc_count`. A shard whose manifest gives the wrong number of documents passed with exit 0. Team 6's loader
refuses that shard at training start: its index must have `doc_count + 1` offsets
(`teams/06-performance/dataio/mixture/shards.py`, lines 217 and 250-251). The native canary's strict readback
(`pipeline/native_canary.py`) checks `doc_count` itself; the stand-alone command and Data B's native route
(`teams/02-data-b/registry/native_route.py`), which call the same `check_shard()`, did not.

What changed:
- `teams/01-data-a/shards/read_shards_strict.py`, `check_shard()`: one more row,
  `manifest doc_count 746 differs from the file's 745 documents (EOS tokens)`. A missing key or a string fails too. The
  docstring names the row, with `token_count`.
- `teams/01-data-a/shards/tests/test_read_shards_strict.py`: `make()` writes `doc_count` (the file's EOS tokens) unless
  a test gives another. 5 new cases fail (1, 3, 0, `"2"` and no key, for 2 documents) and one near miss passes (1 and
  1,000 documents with the right count).

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, numpy 2.4.3), on main at `33f1b039` with the change.

| Run | Result | Time |
|---|---|---:|
| the new tests on main's code ([`tests.txt`](tests.txt)) | 5 failed (main exits 0 on each wrong count), 14 passed | 0.38 s |
| `test_read_shards_strict.py` and the tests of its callers: the native canary (`pipeline/test_native_canary_v9.py`, `_v10.py`), Data B's `registry/tests/test_native_route.py` and `test_preflight_flags_need_role.py`, Team 10's `adapters/tests/test_package_operational_copies.py`, Team 6's `correctness/test_mixture_eos_alone.py` ([`tests.txt`](tests.txt)) | main 115 passed, 1 skipped; fix 121 passed, 1 skipped | 72.75 s; 72.25 s |
| `teams/01-data-a/shards/tests` and `teams/01-data-a/pipeline/tests` ([`tests.txt`](tests.txt)) | 1869 passed, 15 skipped, 0 failed | 1652.06 s |
| end to end: `read_shards_strict.py` on 193 real shards in 4 folders ([`real_shards.txt`](real_shards.txt)) | output byte for byte the same on main's code and with the fix; no `doc_count` problem | see Speed |
| the same on one real shard copied with `doc_count` 746 for its 745 documents ([`real_shards.txt`](real_shards.txt)) | main: no `doc_count` row; fix: names it | |

The 1 skipped in the callers' run is `test_native_canary_v9.py:180`, which reads `/proc` (Linux only). The 15
skipped in Data A's suites: 7 in `test_tokenize_stage.py` (`SUPERTOK_ENC` and `TOP1M_DICT` are not set), 4 S3 tests
(`moto` is not installed), 2 Linux-only tests in `test_run_shards.py`, and 2 tests in `test_run_pipeline.py` that do not
apply on this file system (a read-only file, a backslash in a file name). The canary's tests sit in `pipeline/`, not
`pipeline/tests`, so they ran in the callers' run.

## Speed

| Stage | Time |
|---|---:|
| `read_shards_strict.py` on 63 shards, 249,891,963 tokens, warm, alternating ([`real_shards.txt`](real_shards.txt)) | main 1.40 s; fix 1.39 s and 1.41 s |

CPU time is 0.96 s on both. The first run read the files cold (3.23 s); it is not compared.

- **No Python loops over rows, documents, tokens or pairs:** yes. The new row compares one manifest field with the EOS
  count the reader already takes (one numpy sum per shard).
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): two hits, both on unchanged lines: "nonzero" in the docstring
  ("exits nonzero") and `np.flatnonzero`, numpy on the CPU, not a host-device sync.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests/test_read_shards_strict.py
    python3 -m pytest -q -p no:cacheprovider -rs teams/01-data-a/shards/tests/test_read_shards_strict.py teams/01-data-a/pipeline/test_native_canary_v10.py teams/01-data-a/pipeline/test_native_canary_v9.py teams/02-data-b/registry/tests/test_native_route.py teams/02-data-b/registry/tests/test_preflight_flags_need_role.py teams/10-post-training/adapters/tests/test_package_operational_copies.py teams/06-performance/correctness/test_mixture_eos_alone.py
    /usr/bin/time -p python3 -m pytest -q -p no:cacheprovider -rs teams/01-data-a/shards/tests teams/01-data-a/pipeline/tests
    /usr/bin/time -p python3 -I -B teams/01-data-a/shards/read_shards_strict.py FOLDER --dictionary-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --vocab 131072

## Not covered

- No run on dictionary shards or on the run of record's shards: none is on this laptop, and TSAI's hold of 8 Dec stops
  shard runs. The real shards above are p1536, so every one fails the dictionary pin before and after the change; the
  exit code on a wrong `doc_count` alone is shown by the tests.
- `pipeline/native_canary.py` keeps its own `doc_count` row, so the canary's receipt names a wrong count twice. Not
  changed here.
