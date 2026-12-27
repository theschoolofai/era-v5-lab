# T01: the clean job leaves cleaner v1.5's switched-off rules out of its rule counts (16 Dec 2026)

Cleaner v1.5 (`spec_v1_5/clean.py`, the file `pipeline/clean.json` pins) switches six rules off: its `DISABLED_RULES`
(#1590, #1652), which `clean._run` skips.

| Rule | Packs in its scope |
|---|---|
| DA-A4-002, DA-A6-001 | the 6 `code-*` packs |
| DA-B4-001, DA-D3-005 | math-finemath, math-megamath |
| DA-D6-001 | math-finemath |
| DB-C5-007 | ind-bn-fw2 |

`pipeline/clean_job.py`'s `applicable_rules()` ignored the set. For the packs in their scope:
- each part's report counted the six as live rules that every document passed without reaching
  (`eligible_by_pack` = `not_reached`, everything else 0);
- `rule_counts.csv` had a row of that kind for each;
- `rule_examples.csv` had a "never fired" row (no document) for each, which a reader cannot tell from a live rule that
  found nothing.

What changed:
- `pipeline/clean_job.py`: `applicable_rules()` leaves out the rules in the cleaner's `DISABLED_RULES` (none in v1.4
  and earlier). A part's report names those of its pack under `disabled_rules`; `job_summary.json` names all of them;
  `rule_counts.csv` and `rule_examples.csv` have no row for them. A cleaner without the set gives the same files as
  before. Nothing changes in the cleaned parts or the audit files.
- `pipeline/tests/test_clean_job_disabled_rules.py`: 6 tests on the pinned v1.5 cleaner, with made-up documents. On
  main, 4 fail ([`new_tests_on_main.txt`](new_tests_on_main.txt)).
- `pipeline/README.md`: one sentence in the clean job's audit paragraph.

The readers of these files are unaffected. `shards/provenance.py` and `pipeline/part_invariants.py` read only drop and
error counts, which are 0 for these rules. `audit/audit_replay.py` skips `rule_examples.csv` rows with no document.
`onboarding/production_dispatch_bundle.py` pins the v1.1 cleaner, which has no `DISABLED_RULES`. `rule_scope` in
`job_summary.json` stays the cleaner's `SCOPE`, so it still lists the six. No code outside Team 1 reads these counts.

Within one clean job the two forms never mix: a resume across a change of `clean_job.py` is refused (`runner_sha256` is
in the job's fingerprint). The streamed run cleans each claimed part as its own job (`clean_job.py --claim`), so if this
lands during a run, the parts cleaned before it keep the six rows and the parts cleaned after it have none.

## Timed run, main and this branch

The input is 8 parts of tokenizer sample v0 (TSAI's pinned manifest), already on disk: every part of the three packs
with switched-off rules (code-python, math-finemath, ind-bn-fw2) and, as a control with none, the heldout part of
en-dclm. 117,020 documents. The settings are the run of record's `cfg/clean.json` (cleaner v1.5, pin `9d9e5b2e…`,
4 workers, batch 128, 5 audit samples, MinHash off), with this input set. From the repository root, in a checkout of
main `33f1b039` and in one of this branch:

```bash
python3 -I teams/01-data-a/jobs/logs/2026-12-16-clean-job-disabled-rules/make_run.py --parts DIR
python3 teams/01-data-a/pipeline/clean_job.py --config out/gap4-timing/clean.json
```

`DIR` is any folder that holds the sample's parts. Then, in the branch's checkout, with `MAIN` the main checkout:

```bash
python3 -I teams/01-data-a/jobs/logs/2026-12-16-clean-job-disabled-rules/compare_runs.py MAIN/out/gap4-timing/clean out/gap4-timing/clean
```

Both runs end with exit 0: 117,020 rows in, 111,566 out, 5,454 dropped and 52,807 fixed. The time is that of the
slowest part (each part is one worker); the change adds no work per document.

| Part | Rows | main | this branch |
|---|---:|---:|---:|
| `train/math-finemath/part-00000.parquet` | 29,122 | 113.8 s | 109.7 s |
| `train/code-python/part-00000.parquet` | 55,143 | 57.6 s | 54.3 s |
| `train/code-python/part-00001.parquet` | 19,800 | 22.1 s | 25.6 s |
| `train/ind-bn-fw2/part-00000.parquet` | 11,205 | 16.6 s | 20.4 s |
| the 4 heldout parts | 1,750 | 0.6 to 1.5 s | 0.2 to 1.9 s |
| **job, wall** | 117,020 | **115.0 s** (peak 192 MiB) | **111.4 s** (peak 199 MiB) |

An earlier pair of runs of the same input, with the config written by hand, took 106.5 s on main and 104.5 s on this
branch. [`compare.txt`](compare.txt) (all 10 checks PASS):
- every cleaned part has the same sha256, and every audit file is the same, byte for byte;
- each part report is the same once main's entries for the switched-off rules are set aside. In main's, every row of
  the part is `not_reached` by each of them, with 0 invocations;
- `rule_counts.csv`: main has 253 rows and this branch 247; the 6 more are the switched-off rules (code-python 75,661
  eligible = not_reached, math-finemath 29,434, ind-bn-fw2 11,317), and every other row is the same;
- `rule_examples.csv`: main has 287 rows and this branch 281; the 6 more are one row with no document per switched-off
  rule;
- `job_summary.json` has the same totals and names the six under `disabled_rules`.

## Tests

```bash
python3 -m pytest -q -p no:cacheprovider --tb=line teams/01-data-a/pipeline/tests/test_clean_job_disabled_rules.py
```

On main, 4 of the 6 fail ([`new_tests_on_main.txt`](new_tests_on_main.txt)): the code-python, math-finemath and
ind-bn-fw2 reports count their switched-off rules as live, and `rule_counts.csv` has a `not_reached` row for each of the
six. The en-dclm report and the check of the cleaner's set pass there. On this branch: 6 passed in 1.09 s, and
`test_clean_job.py` 140 passed.

Every Team 1 test folder, one pytest call each ([`tests.txt`](tests.txt), [`tests_main.txt`](tests_main.txt)): the same
results on main and this branch but for the 4 new tests. The only other failures and errors are on main too:
- `tests/audit`: `test_check_shard.py::test_a_real_rollover_run_passes` and
  `test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet` fail;
- `mix`: 7 errors in `test_first_1t_supply_gap.py`, which needs an offline B2 coverage copy (`--b2-coverage`).

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, pyarrow 23.0.1), in copies of main `33f1b039` without
`.git`, one of them with this change.

## Files

- [`make_run.py`](make_run.py): sets up the timed run (inputs, config).
- [`compare_runs.py`](compare_runs.py): the checks of [`compare.txt`](compare.txt).
- [`run_main.log`](run_main.log), [`run_branch.log`](run_branch.log): the two timed runs.
- [`tests.txt`](tests.txt), [`tests_main.txt`](tests_main.txt), [`new_tests_on_main.txt`](new_tests_on_main.txt).
- [`grep_audit.txt`](grep_audit.txt): the static audit. No hits. The three loops the change adds run over the cleaner's
  253 rule ids, once per part or once per job, not over documents.
