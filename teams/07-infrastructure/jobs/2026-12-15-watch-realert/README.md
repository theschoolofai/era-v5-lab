# The live watcher before and after #2014 (15 Dec 2026)

Run evidence for #2014, merged as `90377f45`. With #2014:
- `metrics/watch.py` alerts a second hold or a second NaN trip;
- a restarted watcher sends no past alarm;
- `slurm/v5-watch.service` passes `--interval-s 600`.

#2014 merged before its rebased runs were posted, so this folder records them, run again on main after the merge.

| Tree | Commit | What it is |
|---|---|---|
| before | main `67fc56b4` | the base #2014 was rebased on, with #2014's `support/tests/test_watch_realert.py` copied in, so the new tests fail first |
| after | main `47b0d28a` | contains #2014's head `68f0c510`; `watch.py`, `v5-watch.service` and `test_watch_realert.py` are unchanged since |

The runs used one laptop (CPU), Python 3.12.10, pytest 9.1.1 and torch 2.13.0. Only `test_joint_claim_checkpointer.py` uses torch; the watcher uses none.

## Tests ([tests.txt](tests.txt))

```
cd teams/07-infrastructure/support/tests
python3 -m pytest -q --tb=no -p no:warnings -p no:cacheprovider test_watch_realert.py test_joint_claim_checkpointer.py test_commit_age.py test_monitoring.py test_open_save_alert.py test_sysmon.py
```

These files are every test in `support/tests` that reads `metrics/` or starts the watcher. `test_joint_claim_checkpointer.py` is included because Team 7's lead ran it alongside the watcher tests in the #2014 review. The skip is the live ClickHouse variant of `test_sysmon.py`.

| Tree | Result |
|---|---|
| before | 8 failed, 48 passed, 1 skipped (the 8 are `test_watch_realert.py`) |
| after | 56 passed, 1 skipped |

## Timed run ([run.log](run.log))

`time_watch.py` writes 142,565 events: 90 days of the main run's step events at one a minute, a commit every 600 s, two holds and two NaN trips. It then runs `watch.py --once` three times, each in a new process, so rounds 2 and 3 are restarts. Both trees ran one after the other, on the same events.

| Round | before | after | Alerts before | Alerts after |
|---|---:|---:|---|---|
| 1 | 1.23 s | 1.36 s | CK-07, Q-02, Q-04 | CK-07, Q-02, Q-04 |
| 2 | 1.24 s | 1.42 s | CK-07, Q-02, Q-04 (again) | none |
| 3 | 1.20 s | 1.23 s | CK-07, Q-02, Q-04 (again) | none |

`time_startup.py` times the parts of a round on the tree after #2014. It reads the same events plus the 3 `alert.fired` events written above, and reports the median and fastest of 7 runs:

| Part | When | Median | Fastest |
|---|---|---:|---:|
| `read_all` (unchanged by #2014) | each round | 371.6 ms | 347.3 ms |
| `compute` (unchanged by #2014) | each round | 833.9 ms | 733.6 ms |
| `raised_before` (added by #2014) | once, at start | 21.9 ms | 20.0 ms |

`restart_without_run_id.py` runs two rounds with `RUN_ID` unset. The watcher must find its own alerts by the `--run` name:

| Round | before | after |
|---|---|---|
| 1 | CK-07, Q-02, Q-04 | CK-07, Q-02, Q-04 |
| 2 (restart) | CK-07, Q-02, Q-04 (again) | none |

## Speed

- #2014 adds no loop over events to a round. The one pass at start, `raised_before`, takes 21.9 ms, under 2% of one round.
- No torch, no GPU: the sync check does not apply.
- The scripts here loop to write the test events and to repeat rounds. They are measurement tools, not part of the watcher.

## Files

| File | What it does |
|---|---|
| `time_watch.py` | writes the events (if the folder is new) and times three `--once` rounds |
| `time_startup.py` | times `read_all`, `compute` and `raised_before` on their own |
| `restart_without_run_id.py` | two rounds with `RUN_ID` unset |
| `tests.txt` | the test command and its output on both trees |
| `run.log` | the output of the three scripts on both trees |

Each script takes `<teams/07-infrastructure> <events folder> <alerts folder>` and runs from the repository root.

## Not covered

- No real cluster, Slurm or pager. The Docker simulation (`support/simulation/run_sim.py`) was not run.
- `metrics/evaluate.py` still defaults to `--interval-s 1800`, as #2014 noted. That default is Team 7's to change.
