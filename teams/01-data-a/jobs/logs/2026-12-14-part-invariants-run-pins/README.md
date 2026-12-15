# T01: the store check refuses a run that mixes dictionaries or encoders (14 Dec 2026)

Team 1 tasks 5 and 6 of 14 Dec. `part_invariants.py --store` checks that every pin of the done markers has one value
over the whole run, but only for the six pins in `PINS`. In dictionary mode `stream_v1.done_record()` also writes
`dictionary_sha256` and `encoder_sha256` into each done marker. The store check did not read them at all. So a store
passed when its parts were made with two dictionaries or two encoders. A p1536 part beside dictionary parts passed too. `stream_v1.py` refuses such a part only when `pins_v1.json` names the value, and only on the worker that made it.

What changed in `teams/01-data-a/pipeline/part_invariants.py`:
- `DICTIONARY_PINS` (`dictionary_sha256`, `encoder_sha256`) and `RUN_PINS` (`PINS` and those two).
- `check_store()`: every pin in `RUN_PINS` has one value over the run's done markers. A p1536 run carries neither
  dictionary pin, and its report does not list them.
- `pin_problems()`: a dictionary pin in a done marker must be 64 lowercase hex. It must also be what the part's
  manifests record, as for the other pins: the part manifest names both, a shard manifest the dictionary.
- `expected_pins()`: `--expect-pins` may name `dictionary_sha256` and `encoder_sha256`.

`teams/01-data-a/shards/tests/test_store_invariants.py` gets 9 tests. A helper, `dictionary_part()`, makes one part
of the test store a dictionary-mode part, as `run_shards.py --dictionary` records it.

The runs were on one Windows laptop, CPU, Python 3.12.7, on main `83af1b61` with the change.

| Run | Result | Time |
|---|---|---:|
| the 9 new tests on main's code | 7 failed: the check passed every mixed store (two dictionaries, two encoders, p1536 beside dictionary); 2 passed | 41.74 s (whole file) |
| `test_store_invariants.py`, `test_store_attempt_layout.py`, `test_part_invariants.py`, `test_finish_data_a.py` with the fix | 104 passed, 59 skipped, 1 failed (the `torch` test below) | 54.80 s |
| `check_store` on a 24-part store, before and after ([`bench.log`](bench.log), [`bench_check_store.py`](bench_check_store.py)) | best 1.51 s and 1.81 s on main, 1.58 s and 1.54 s with the change: no measurable cost | 54.90 s |

`test_part_invariants.py::test_cli_writes_outputs_and_exits_1_on_failure` fails on this laptop on unchanged main and
with the change: its subprocess cannot import `torch`.

## `script_commit` (review on #2006)

Task 6 also named `script_commit`. Each worker stamps its own git HEAD (`stream_v1.script_commit_of()`), so a worker
restarted after a pull gives a second commit. A one-commit rule would stop the finish only after days of streaming.
So it keeps main's behaviour: `run.pins` lists every commit, and a part fails only when `--expect-pins` names another
one. The 9th test (`test_parts_from_two_code_commits_are_listed_and_fail_only_against_the_approved_commit`) pins this
down, and it passes on main too. `RUNBOOK_streamed_run.md` now says how to require one commit: name it in `$PINS` and
start every worker with `--script-commit`.
