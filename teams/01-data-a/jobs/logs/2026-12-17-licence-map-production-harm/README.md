# T01: the run stops on a pack left out of dedup's licence map, and a production run on a harm check that did not run (17 Dec 2026)

The Data A lead's follow-up on this PR: stop the run when a pack is missing from dedup's licence map; a production batch
run rejects a missing or `not_run` harm check, and records a `not_testable` one explicitly.

`dedup/dedup.py` gives a pack that `licence_usable` leaves out `default_licence_usable`. `dedup/dedup.json` sets it to
false, so rule 1 removes the pack's whole train split. dedup.py prints `licence map not filled for N packs; default
used`, lists the packs in `licence_default_used_for` and exits 0. `run_pipeline.py` read neither, so such a run
finished green.

## What changed, on this PR (`a12f1712`)

- `teams/01-data-a/pipeline/run_pipeline.py`:
  - `licence_failure(summary)`: a non-empty `licence_default_used_for`, or none in the summary (dedup.py has written
    it since 10 Nov), stops the run;
  - `production_harm_failure(summary)`: in a run with `inventory`, a harm check that is `not_run` or missing stops it;
  - `counts_dedup`: the check "dedup: every pack of the run is in the licence map"; with `inventory`, "dedup: the harm
    check ran (a production run)", and a `not_testable` adds the check "dedup: harm check not_testable (no gold ID in
    this input, so it tested nothing)". The stage counts add `harm_check_gold_ids_in_input` and
    `licence_default_used_for`;
  - a resume after dedup applies both to the recorded `dedup_summary.json`, after this PR's harm `fail` check;
  - the docstring's CHECKS section.
- `teams/01-data-a/pipeline/tests/test_run_pipeline.py`: 7 new tests (9 cases). The fixture's dedup summary now has a
  harm check that ran (`pass`) and both packs in the licence map, as a production run needs.
- `teams/01-data-a/pipeline/README.md`: the dedup rows of the checks table and the check list, the manifest example,
  two troubleshooting rows, the `test_run_pipeline.py` row, and the test counts (1142 and 314).

| `dedup_summary.json` says | A run without `inventory` | A production run (with `inventory`) |
|---|---|---|
| `licence_default_used_for` names a pack, or is missing | stops at dedup | stops at dedup |
| `harm_check.status` `fail` | stops at dedup | stops at dedup |
| `harm_check.status` `not_run`, or no `harm_check` | goes on, recorded | stops at dedup |
| `harm_check.status` `not_testable` | goes on, recorded | goes on, with a check of its own and 0 gold IDs recorded |
| `harm_check.status` `pass` | goes on | goes on |

The real configuration passes: `dedup/dedup.json` lists all 38 packs in `licence_usable` and gives both teams' gold
folders in `gold_dirs`. The 1% sample run (`sample-1pct-p1536`) has `licence_default_used_for: []` and a
`not_testable` harm check (0 gold IDs in the input), so as a production run it goes on, with the `not_testable` check.

## Speed

- Hardware: one laptop, CPU.
- The checks read fields of `dedup_summary.json`, which `counts_dedup` already loads. No Python loops over rows,
  documents, tokens or pairs: yes (`grep_audit.txt`).
- CUDA sync check: not applicable (no GPU code).
- Up to dedup on the 1% sample run, from a cold start (`e2e_run.log`):

| Run | clean | overlap | dedup | wall time | exit |
|---|---|---|---|---|---|
| this PR, as run | 0.2 s | 0.1 s | 0.0 s | 0.52 s | 0 |
| this PR with this commit, as run | 0.2 s | 0.1 s | 0.0 s | 0.47 s | 0 |
| this PR, en-dclm left out of the map | 0.2 s | 0.1 s | 0.0 s | 0.47 s | 0 |
| this PR with this commit, en-dclm left out of the map | 0.2 s | 0.1 s | stopped | 0.42 s | 1 |

## Tests (`tests.txt`, `new_tests_on_pr.txt`)

```text
python3 -m pytest -q -p no:cacheprovider teams/01-data-a/pipeline/tests teams/01-data-a/dedup/tests --ignore=teams/01-data-a/pipeline/tests/test_finish_data_a.py -k "not leak"
```

- With this commit: 1661 passed, 9 skipped, 9 deselected (536 s). `test_run_pipeline.py` alone: 312 passed, 2 skipped.
- On `a12f1712` with this commit's test file: the 9 new cases fail, 6 because the run does not stop (`DID NOT RAISE`)
  and 3 because the counts lack the new keys (`KeyError`).
- With #2143 and #2168 merged, each with its 17 Dec commit (they merge without a conflict): `test_run_pipeline.py`
  316 passed, 2 skipped.
- `test_finish_data_a.py` and the leak tests are left out while #1990 is on hold.

## End-to-end (`e2e_run.log`, `scripts/`)

```text
zsh teams/01-data-a/jobs/logs/2026-12-17-licence-map-production-harm/scripts/e2e.sh <this PR's tree> <this PR with the commit> <1% sample run folder> <scratch folder> en-dclm
```

1. dedup.py, unchanged, on the 1% sample run with `en-dclm` taken out of `licence_usable` (the rest of the config as
   the run had it): `licence map not filled for 1 packs; default used`, exit 0, 601 of en-dclm's 607 documents
   removed under rule 1 (the 6 held-out copies stay).
2. Each runner up to dedup, adopting the run's clean and overlap folders and its own dedup folder (as run) or step
   1's (left out).
3. As run, both go on; with this commit the counts also record `licence_default_used_for: []` and
   `harm_check_gold_ids_in_input: 0`. Left out, the runner without this commit goes on, its manifest recording 601
   removed; with it, the run stops at dedup:

```text
run_pipeline: check failed: dedup: every pack of the run is in the licence map: the licence map leaves out 1 pack(s) of the run, en-dclm: each took default_licence_usable (false); list every pack in licence_usable
```

## Not done

- The production harm rule is not run end to end: a production run goes on to write shards, which wait on TSAI's
  hold. The unit tests cover it with the production-run fixtures.
