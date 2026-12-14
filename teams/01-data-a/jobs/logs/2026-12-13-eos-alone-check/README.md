# T01: the shard checkers refuse a document that is its EOS alone (13 Dec 2026)

`teams/01-data-a/shards/shard_writer.py` leaves an empty document out (`LEFT_OUT` "empty"), so every document it writes
is at least one id and its EOS. `verify_shards.py` and `read_shards_strict.py` only required the index to rise, so a
document of one token, the EOS alone, passed both. `verify_shards.py` checks the content of only the first and the last
document of a shard, so such a document anywhere between them passed every check. Team 6's loader
(`teams/06-performance/dataio/mixture/loader.py`) would train it as BOS then EOS (in a FIM pack: the three markers, then
EOS).

What changed:
- `verify_shards.py`, `check_shard()`: an index step of 1 is a problem that names the number of such documents and the
  first one: `<shard>.idx.npy: 1 of 3 documents are one token, the EOS alone (first: document 1); the writer leaves an
  empty document out`. The module docstring says so.
- `read_shards_strict.py`, `check_shard()`: the same check (`1 document(s) of one token, the EOS alone (the writer leaves
  an empty document out)`), and the same line in its docstring.
- `teams/01-data-a/shards/tests/test_verify_shards.py`: a helper, `shorten()`, cuts a middle document down to its last
  tokens and makes the header count, the index, the metadata's `n_tokens` and the manifest agree, so that only a check of
  each document's length can catch it. Two tests: `test_a_document_of_its_eos_alone_is_caught` (the problem list is
  exactly the new problem) and the near miss `test_a_document_of_one_id_and_its_eos_still_passes`.
- `teams/01-data-a/shards/tests/test_read_shards_strict.py`: one test,
  `test_a_document_of_its_eos_alone_fails_and_one_id_then_eos_passes`.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1, tokenizers 0.23.1, numpy 2.4.3), on main
at `0863fad3` with the change.

| Run | Result | Time |
|---|---|---:|
| the 3 new tests on main's code ([`before.txt`](before.txt)) | 2 failed: both EOS-alone shards were accepted; 1 passed: the near miss | 30.54 s |
| the 3 new tests with the fix ([`run.txt`](run.txt)) | 3 passed | 24.30 s |
| `test_verify_shards.py` and `test_read_shards_strict.py` with the fix ([`tests.txt`](tests.txt)) | 57 passed | 473.73 s |
| `teams/01-data-a/shards/tests` and `teams/01-data-a/pipeline/tests` with the fix ([`tests.txt`](tests.txt)) | 1800 passed, 15 skipped, 0 failed | 1712.21 s |
| end to end, cold start: `test_finish_data_a.py` ([`e2e_run.log`](e2e_run.log)) | 55 passed, 2 skipped, 0 failed | 98.36 s (real 99.08 s) |
| every shard index from earlier runs on disk ([`scan.txt`](scan.txt)) | 864 indexes, 701,556 documents, 0 of one token | |
| `read_shards_strict.py` on corpus_v1 `en-fineweb-edu-train`, 5 shards ([`strict_corpus_v1.txt`](strict_corpus_v1.txt)) | the same problems on main's code and with the fix (pre-R5 header and pin), none of one token | see Speed |

The 15 skipped tests: 7 in `test_tokenize_stage.py` (`SUPERTOK_ENC` and `TOP1M_DICT` are not set), 4 S3 tests (`moto`
is not installed), 2 Linux-only tests in `test_run_shards.py`, and 2 tests in `test_run_pipeline.py` that do not apply on
this file system (a read-only file, a backslash in a file name). The 2 skipped in the end-to-end run are its 2 S3 tests.

The end-to-end run is Data A's post-stream phase (`finish_data_a.py`) on a made-up streamed store, with every step the
real script. Its last step is `verify_shards.py --final`, which runs the new check on every shard.

The scan covers TSAI's corpus_v1 `en-fineweb-edu-train` shards, the `sample-1pct-p1536-v1` release and the earlier 1%
pipeline runs. No shard written so far has a document of one token, so the new check refuses none of them.

## Speed

| Stage | Time |
|---|---:|
| the new check of `verify_shards.py` on the largest index (68,059 documents, a corpus_v1 shard; [`scan.txt`](scan.txt)) | 0.037 ms |
| setup of each new `verify_shards.py` test: a synthetic run cleaned and sharded ([`run.txt`](run.txt)) | 9.23 s to 11.05 s |
| `verify()` on the cut shard ([`run.txt`](run.txt)) | 0.63 s |
| `read_shards_strict.py` on 5 corpus_v1 shards, warm, alternating ([`strict_corpus_v1.txt`](strict_corpus_v1.txt)) | main 1.49 s; fix 1.46 s and 1.54 s |

CPU time of the strict reader is 1.04 s to 1.06 s on both. Its first run each time read the files cold (3.42 s); it is
not compared.

- **No Python loops over rows, documents, tokens or pairs:** yes. Each check is one `np.diff` over the index.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): two hits. `np.flatnonzero` is numpy on the CPU, not a
  host-device sync; the other is the test helper's generator over three file extensions.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests/test_verify_shards.py teams/01-data-a/shards/tests/test_read_shards_strict.py -k "eos_alone or one_id"

(on main's `verify_shards.py` and `read_shards_strict.py`: `before.txt`; with the fix and `--durations=0`: `run.txt`)

    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests/test_verify_shards.py teams/01-data-a/shards/tests/test_read_shards_strict.py
    /usr/bin/time -p python3 -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests teams/01-data-a/pipeline/tests
    python3 -m pytest -q -rs -p no:cacheprovider SKIPPED_TESTS
    /usr/bin/time -p python3 -m pytest -q -p no:cacheprovider teams/01-data-a/pipeline/tests/test_finish_data_a.py
    python3 -I teams/01-data-a/jobs/logs/2026-12-13-eos-alone-check/scan_one_token.py SHARD_FOLDERS
    /usr/bin/time -p python3 -I teams/01-data-a/shards/read_shards_strict.py CORPUS_V1_FOLDER --dictionary-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --vocab 131072

`SKIPPED_TESTS` are the tests that can skip (27 with parameters); `tests.txt` gives the command in full.

## Not covered

- No run on the run of record's shards: TSAI's hold of 8 Dec stops shard runs. The scan covers the shards already
  written.
- Team 6's loader check (`teams/06-performance/dataio/mixture/shards.py:237`) also accepts a document of one token. That
  file is Team 6's and is not changed here.
- The 4 S3 tests did not run here (no `moto`).
