# T01: the audit replay finds the raw part the clean job read, by its sha256 (16 Dec 2026)

`audit/audit_replay.py` runs a clean job's audit samples through the job's cleaner again, for the reading audit. It read
each sampled document's raw part at `<input-root>/<part>` only, and never checked that the file there was the one the
job read. The clean job finds its raw parts in more places (`clean_job.resolve_input`):
- `<input-root>/<split>/<pack>/<file>`, the official layout;
- `<input-root>/<pack>/<split>/<file>`, the organized layout;
- any file name in those two folders, since each part is found by its sha256;
- a streamed part, alone in the folder the stream downloaded it to (`clean_job.py --claim`).

With any of the last three, the replay stopped with a `FileNotFoundError` traceback. With another file at
`<input-root>/<part>` (a raw part downloaded again, edited, or from another sample), it replayed that file:
- with the same doc_ids and other text, a document came out `replay_ok=False`, which reads as a cleaner fault;
- with other doc_ids, it stopped on the first missing one, after it had written the packs before it.

What changed:
- `audit/audit_replay.py`: before it writes anything, the replay finds the raw file of every sampled part where the
  clean job looks. The file must have the `input_sha256` of the part's report (`reports/<part>.json`). Only files with
  the report's row count (Parquet footer) are hashed, in threads. If no file matches, the replay stops, and the error
  names the part, the sha256 and row count, and the file it found where the part should be. A part whose report is
  missing or cannot be read is refused.
- `tests/audit/test_audit_replay.py`: 8 new tests (6 functions, one of them with 3 cases); on main all 8 fail
  ([`new_tests_on_main.txt`](new_tests_on_main.txt)).
  One test changes: `test_a_sampled_document_missing_from_the_raw_part_is_named` deleted a row of the raw part. That
  part is now refused for its sha256 before the replay starts, which a new test covers. The test now makes
  `rule_examples.csv` name a document the part does not hold, so the same check is still tested, with the same message.
- `pipeline/README.md`: one sentence in the replay paragraph.

The clean job is not changed. With the raw parts in the official layout, the replay writes the same files, byte for
byte.

## Timed run, main and this branch

The job is a clean job on 8 parts of tokenizer sample v0 (TSAI's pinned manifest), already on disk. It covers every
part of code-python, math-finemath and ind-bn-fw2, plus the heldout part of en-dclm: 117,020 documents. It uses the run
of record's `cfg/clean.json` (cleaner v1.5, 4 workers, 5 audit samples, MinHash off) with this input set. Its
`rule_examples.csv` samples 264 documents.

`make_run.py` also makes four more raw folders from the same files:
- `organized/`: the organized layout;
- `alone/`: the en-dclm part alone, under another name;
- `swapped/`: the heldout math-finemath part is a link to the train part;
- `edited/`: the heldout math-finemath part holds the same 312 rows with the text upper-cased.

From the repository root (`DIR` is any folder that holds the sample's parts, `OUT` any folder outside the repository):

```bash
python3 -I teams/01-data-a/jobs/logs/2026-12-16-audit-replay-raw-parts/make_run.py --parts DIR
python3 teams/01-data-a/pipeline/clean_job.py --config out/audit-replay/clean.json
python3 -I teams/01-data-a/audit/audit_replay.py --job out/audit-replay/clean --input-root out/audit-replay/input --out OUT/input
```

Every command ran under `/usr/bin/time -p`. The clean job ([`run_job.log`](run_job.log)) took 104.2 s, with exit 0:
117,020 rows in, 111,566 out. The replay ran in a copy of main and in one of this branch, on the same job folder, from
each raw folder
([`run_main.log`](run_main.log), [`run_branch.log`](run_branch.log); the last three with `--input-root` changed, and
`--pack en-dclm` for `alone`):

| Raw folder | main | this branch |
|---|---|---|
| `input` (official layout) | exit 0, 264 of 264 `replay_ok`; 2.49 s, then 2.16 s | exit 0, the same 20 files byte for byte; 2.12 s, then 2.00 s |
| `organized` | `FileNotFoundError`, exit 1 | exit 0, the same files as from `input` |
| `alone`, `--pack en-dclm` | `FileNotFoundError`, exit 1 | exit 0, the same en-dclm files as from `input` |
| `swapped` | writes 3 packs, then stops: `f19aa41d88f03e94 is not in the raw part` | stops before it writes anything, naming the part (0.41 s) |
| `edited` | exit 1, and `math-finemath f19aa41d88f03e94` did not replay as the job cleaned it | stops before it writes anything, naming the part (0.40 s) |

The comparisons are in [`compare.txt`](compare.txt). On its own, finding and hashing the 8 raw parts (168.8 MiB) takes
0.06 s, the file cache warm ([`time_raw_parts.log`](time_raw_parts.log), `time_raw_parts.py`). The rest of the replay is
unchanged.

## Tests

```bash
python3 -m pytest -q -p no:cacheprovider --tb=line teams/01-data-a/tests/audit/test_audit_replay.py
```

On this branch: 21 passed in 5.38 s ([`tests.txt`](tests.txt)). With main's `audit_replay.py`, the 8 new tests fail
([`new_tests_on_main.txt`](new_tests_on_main.txt)):
- the organized layout, the renamed part and the part alone each raise `FileNotFoundError`;
- the edited raw part is replayed, not refused;
- the missing raw part raises `FileNotFoundError`, not a message that names the part;
- a part whose report is missing, is not JSON or has no `input_sha256` is replayed, not refused.

`tests/audit`, the folder of this test file: 295 passed and 2 failed on this branch
([`tests_audit.txt`](tests_audit.txt)). With main's `audit_replay.py` and this branch's tests: 287 passed and 10 failed,
the 8 new tests and the same 2 ([`tests_audit_main.txt`](tests_audit_main.txt)). The 2 fail on main too:
`test_check_shard.py::test_a_real_rollover_run_passes` and
`test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet`. Only the test file and this folder's
`time_raw_parts.py` load `audit_replay.py`.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1), in copies of main `33f1b039` without
`.git`, one of them with this change. Main has moved to `8efea321` since then; the 2 commits after `33f1b039` change
only Team 2 and Team 10 files. In the logs, paths are shown relative to the copy's root, and the pytest temporary folder
and Python's site-packages folder as `<pytest tmp>` and `<site-packages>`.

## Files

- [`make_run.py`](make_run.py): sets up the job's inputs and config and the four extra raw folders ([`make_run.log`](make_run.log)).
- [`run_job.log`](run_job.log): the clean job.
- [`run_main.log`](run_main.log), [`run_branch.log`](run_branch.log): the replays from the five raw folders.
- [`compare.txt`](compare.txt): the replay outputs compared, and what each run wrote.
- [`time_raw_parts.py`](time_raw_parts.py), [`time_raw_parts.log`](time_raw_parts.log): the new lookup, timed on its own.
- [`tests.txt`](tests.txt), [`new_tests_on_main.txt`](new_tests_on_main.txt), [`tests_audit.txt`](tests_audit.txt),
  [`tests_audit_main.txt`](tests_audit_main.txt).
- [`grep_audit.txt`](grep_audit.txt): the static audit, with no hits. The loop the change adds runs over the few
  candidate files of each part, not over documents.
