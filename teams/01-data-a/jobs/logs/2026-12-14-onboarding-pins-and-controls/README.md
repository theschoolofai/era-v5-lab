# T01: the onboarding tests read their control count and cleaner pin from the files (14 Dec 2026)

On `upstream/main` (`83af1b61`) the onboarding folder had 5 failing tests and 4 errors ([`before.txt`](before.txt)): 5 failed,
712 passed, 4 errors. They fail on three hand-written copies, not on a code defect.

| What | Where it was written by hand | What the value is | Where the true value comes from today |
|---|---|---|---|
| `38` existing-pack controls | `synthetic_handoff.py` (2 places) and 5 tests | one control part per pack of `shards/pack_table.json`; the dispatch bundle runs every pack of that table | `len(shards/pack_table.json["packs"])`, 83 today |
| `64` and `205` parts checked | `test_integration_proposal.py`, `test_privacy_experiments.py` | candidates + controls: 26 + 38, and 167 + 38 | 26 + 83 = 109 and 167 + 83 = 250 |
| `{'cleaned': 32, 'unsupported_passthrough': 6}` | `test_synthetic_handoff.py`, `test_integration_proposal.py`, `test_privacy_experiments.py` | how the pinned v1.2 cleaner (`spec_v1_1/clean.py`) treats the controls: 32 of its own table, the rest pass through | 32 + 51 (83 packs; the cleaner is frozen, so 32 stays and the rest grows with the table) |
| the R6 base pin `5136c82d` equals `pipeline/clean.json` | `test_b2_job_handoff.py` (the code constant is in `integration_proposal.py`) | the frozen cleaner v1.3, `spec_v1_3/clean.py`; `--r6` builds on it on purpose | the bytes of `spec_v1_3/clean.py`, which are unchanged. `pipeline/clean.json` has pinned v1.5 (`caabce25`) since the v1.4 and v1.5 moves, so the test's "R6 base is production" was no longer true |

What the description of the task got right and what it did not:
- Right: the 5 failures and 4 errors, the old control count (38, now 83), and the test files.
- Not right: the pin `5136c82d` is not stale. It is the sha256 of `spec_v1_3/clean.py` today, and `load_cleaner` checks it on
  every use. What went stale is the test's belief that the R6 base is what production pins. So `integration_proposal.py:22-24`
  does not change; of the two code files named, only `synthetic_handoff.py` (lines 108 and 209) does.
- The 4 errors are not an environment problem when `jsonschema` (in `onboarding/requirements.txt`) is installed: they are
  `dispatch/control checks failed` from the `38` in `synthetic_handoff.py:108`, in the module fixture of `test_synthetic_handoff.py`.
  Without `jsonschema` four test files fail to import, which looks like errors too.

What changed (all in `teams/01-data-a/onboarding/`):
- `synthetic_handoff.py`: the control count is `len(shards/pack_table.json["packs"])`, read when the handoff runs, in the check and in the summary.
- `tests/conftest.py` (new): two session fixtures, `pack_controls` (the same read of the table) and `control_statuses` (cleaned versus
  passthrough, taken from the frozen cleaner's own pack table).
- Five tests use them (`test_synthetic_handoff.py`, `test_cleaning_decisions.py`, `test_integration_proposal.py`,
  `test_privacy_experiments.py`, `test_production_conversion.py`); `test_b2_job_handoff.py` checks the R6 base against the bytes of `spec_v1_3/clean.py`.
- `tests/test_pins_and_controls_follow_sources.py` (new, 2 tests): the frozen pins (`PIN`, `R6_PIN`) equal the sha256 of
  `spec_v1_1/clean.py` and `spec_v1_3/clean.py`; the bundle's control count equals the packs of the table and its control parts are exactly those packs.
- `README.md`: "38 existing controls" now says one control per pack of `shards/pack_table.json`.

No file of another team changes. The cleaner pin is moving again (#1849, #1974, #1878 each change `pipeline/clean.json` and
`spec_v1_5/clean.py`). Onboarding does not read `pipeline/clean.json` any more, so none of those needs an edit here: with
`clean_sha256` changed in `pipeline/clean.json` the whole folder passes the same ([`mutations.txt`](mutations.txt), M4).

## Runs

A local machine, CPU, Python 3.13.18, pytest 9.1.1, `jsonschema` 4.26.0.

| Run | Result | Time |
|---|---|---:|
| `onboarding/tests` on `upstream/main` ([`before.txt`](before.txt)) | 5 failed, 712 passed, 4 errors | 77.6 s |
| the 7 files that failed, were edited or are new ([`run.txt`](run.txt)) | 78 passed | 26.2 s |
| `onboarding/tests` with the change ([`tests.txt`](tests.txt)) | 723 passed, 43 subtests passed | 82.0 s |

723 = 712 + 5 + 4 + the 2 new tests. No other Team 1 test folder imports the onboarding code (checked with a search of
`teams/`; `mix/first_1t_supply_gap.py` only names a CSV under `onboarding/results/`), so none was run.

## The folder's own requirements file (added after review)

`onboarding/requirements.txt` listed `pyarrow`, `huggingface_hub` and `jsonschema`, but not what the frozen cleaners and the
synthetic handoff import. In a clean environment built from that file plus `pytest` (a fresh venv, a local machine, Python 3.13.18,
pytest 9.2.0, `jsonschema` 4.26.0) the change itself fails too, for missing modules only ([`tests.txt`](tests.txt), second part):

| Environment | Result | Missing module |
|---|---|---|
| `requirements.txt` as it was, plus `pytest` | 40 failed, 665 passed, 18 errors | `ftfy` (`spec_v1_1/clean.py:1963`), then `tree_sitter_language_pack` (`:13449`) |
| the same plus `ftfy==6.3.1` | 24 failed, 695 passed, 4 errors | `tree_sitter_language_pack`; the 4 errors: `tokenizers` |
| `requirements.txt` with the four pins below, plus `pytest` | 723 passed, 43 subtests passed | none |

The four lines added to `onboarding/requirements.txt`, with the pin each already has elsewhere in the repo:

| Package | Pin | Same pin in | Imported by |
|---|---|---|---|
| `ftfy` | `==6.3.1` | `spec_v1/requirements.txt`, `jobs/2026-11-19-first-training/requirements_pipeline.txt`, `pipeline/requirements_worker_top1m.txt` | every `spec_v1*/clean.py` (the mojibake rule) |
| `tree-sitter` | `==0.26.0` | the same three files | what `tree-sitter-language-pack` runs on |
| `tree-sitter-language-pack` | `==1.22.1` | the same three files | every `spec_v1*/clean.py` (`get_parser`, code comments and strings) |
| `tokenizers` | `==0.23.3` | `requirements_pipeline.txt`, `pipeline/requirements_worker_top1m.txt` | `jobs/logs/2026-12-05-special-tags-reasoning-packs/sample_special.py`, reached by `synthetic_handoff.py` (4 errors) |

All four install from wheels on Python 3.13. No test is skipped for a missing module: the only skips in the folder are
`pytest.importorskip("pyarrow")` in `test_onboarding.py` (installed) and a packaging-checkout skip in `test_cleaning_trial.py`; the run shows no skipped test.
Only the requirements file changes; no code and no test.

## Failing first, and made stale on purpose ([`mutations.txt`](mutations.txt))

| Edit | Result |
|---|---|
| M1 `R6_PIN` changed by one hex digit | the new pin test and the R6 test fail |
| M2 the bundle reports one control too few | the new control-count test fails |
| M3 `synthetic_handoff.py` hard-codes 38 again | the 4 errors come back |
| M4 `pipeline/clean.json` pin moved | 723 passed, no edit needed |
| M5 `shards/pack_table.json` grows to 84 packs | 74 passed in the six affected files: counts follow the table |

## Speed

No pipeline code changes and no loops over rows, documents, tokens or pairs: `synthetic_handoff.py` gains one `len()` of a
dict read once per run. The folder's wall time (82.0 s with the change, 77.6 s before, where 9 tests stopped early) is not a speed
claim. No GPU code, so no sync check: not applicable.

## What this does not prove

- That 83 controls are the right set. The change reads the table; it does not check the table (the pack-table tests under
  `shards/tests` do).
- That the R6 candidate (built on v1.3) is the right base to review. `--r6` still builds on the frozen v1.3 and
  its output key is still named `production_base_sha256`, now misleading; renaming it changes a committed results file.
- That anything about the cleaner's output on real documents changed or stayed the same: no cleaner file is touched and
  no real data was read.
- That the onboarding decisions (made on v1.2) hold for v1.5. They are tied to the frozen v1.2, as before.
- The test run is on one machine, one Python; the 4 files that import `jsonschema` need it installed, as the
  folder's `requirements.txt` says.
