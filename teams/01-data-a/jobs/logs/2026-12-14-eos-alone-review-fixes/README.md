# T01: the review comments on #1947 (14 Dec 2026)

#1947 (`2026-12-13-eos-alone-check`) merged before its two review comments were taken in. Neither blocked the merge.
This change takes them in.

What changed:
- `teams/01-data-a/shards/read_shards_strict.py`, `check_shard()`: the problem for a document that is its EOS alone
  now names the first such document, as `verify_shards.py` does: `1 document(s) of one token, the EOS alone (first:
  document 1); the writer leaves an empty document out`. `np.diff(idx) == 1` is worked out once instead of twice. The
  check itself is the same: a shard passes or fails exactly as before.
- `teams/01-data-a/shards/tests/test_read_shards_strict.py`: the expected string changes to match.
- `teams/01-data-a/shards/tests/test_verify_shards.py`: two blank lines between functions, where #1947 left three
  before `shorten()` and one before `test_metadata_with_a_missing_row_is_caught`.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1, tokenizers 0.23.1, numpy 2.4.3), on main
at `b5257b5c` with the change.

| Run | Result | Time |
|---|---|---:|
| the 3 EOS-alone tests ([`run.txt`](run.txt)) | 3 passed | 31.39 s |
| `test_verify_shards.py` and `test_read_shards_strict.py` ([`tests.txt`](tests.txt)) | 58 passed | 471.19 s |
| the other teams' tests that use `read_shards_strict.py`: Data B's `registry/tests/test_native_route.py` and Team 10's `adapters/tests/test_package_operational_copies.py` ([`tests.txt`](tests.txt)) | 45 passed | 17.88 s |
| `teams/01-data-a/shards/tests` and `teams/01-data-a/pipeline/tests` ([`tests.txt`](tests.txt)) | 1831 passed, 15 skipped, 2 xfailed, 0 failed | 1738.33 s |
| end to end, cold start: `test_finish_data_a.py` ([`e2e_run.log`](e2e_run.log)) | 55 passed, 2 skipped, 0 failed | 104.62 s (real 105.32 s) |
| `read_shards_strict.py` on corpus_v1 `en-fineweb-edu-train`, 5 shards ([`strict_corpus_v1.txt`](strict_corpus_v1.txt)) | output byte for byte the same on main's code and with the fix (pre-R5 header and pin), none of one token | see Speed |

The 2 xfailed are the marked tests of `test_pinned_cleaner_go_header_time.py` and `test_pinned_cleaner_no_raise.py`
(#1956); their fix is #1974, not yet merged. The 15 skipped tests: 7 in `test_tokenize_stage.py` (`SUPERTOK_ENC` and
`TOP1M_DICT` are not set), 4 S3 tests (`moto` is not installed), 2 Linux-only tests in `test_run_shards.py`, and 2 tests
in `test_run_pipeline.py` that do not apply on this file system (a read-only file, a backslash in a file name). The 2
skipped in the end-to-end run are its 2 S3 tests.

The end-to-end run is Data A's post-stream phase (`finish_data_a.py`) on a made-up streamed store, with every step the
real script.

## Speed

| Stage | Time |
|---|---:|
| `read_shards_strict.py` on 5 corpus_v1 shards, warm, alternating ([`strict_corpus_v1.txt`](strict_corpus_v1.txt)) | main 1.50 s; fix 1.55 s and 1.55 s |
| setup of each `verify_shards.py` EOS-alone test: a synthetic run cleaned and sharded ([`run.txt`](run.txt)) | 9.74 s and 9.99 s |

CPU time of the strict reader is 1.01 s to 1.07 s on both. Its first run read the files cold (3.51 s); it is not
compared.

- **No Python loops over rows, documents, tokens or pairs:** yes. The check is one `np.diff` over the index, as before.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): one hit, `np.flatnonzero`, numpy on the CPU, not a host-device
  sync.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest -q -p no:cacheprovider --durations=0 teams/01-data-a/shards/tests/test_verify_shards.py teams/01-data-a/shards/tests/test_read_shards_strict.py -k "eos_alone or one_id"
    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests/test_verify_shards.py teams/01-data-a/shards/tests/test_read_shards_strict.py
    python3 -m pytest -q -p no:cacheprovider teams/02-data-b/registry/tests/test_native_route.py teams/10-post-training/adapters/tests/test_package_operational_copies.py
    /usr/bin/time -p python3 -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests teams/01-data-a/pipeline/tests
    python3 -m pytest -q -rs -p no:cacheprovider SKIPPED_TESTS
    /usr/bin/time -p python3 -m pytest -q -p no:cacheprovider teams/01-data-a/pipeline/tests/test_finish_data_a.py
    /usr/bin/time -p python3 -I teams/01-data-a/shards/read_shards_strict.py CORPUS_V1_FOLDER --dictionary-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --vocab 131072

`SKIPPED_TESTS` are the tests that can skip (27 with parameters); `tests.txt` gives the command in full.

## Not covered

- No run on the run of record's shards: TSAI's hold of 8 Dec stops shard runs.
- The 4 S3 tests did not run here (no `moto`).
