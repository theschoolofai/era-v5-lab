# T01 for T08: the public page's "Paused" notice reads the trainer's step events, so a live run loaded from Team 05's own metrics.jsonl is not shown as paused (15 Dec 2026)

The public page shows "Paused: no new training step since HH:MM IST" when the run's newest training step is more than
600 s old. It took that time from `max(time)` of the run's `loss_ntp` rows (`public-page/queries.py`,
`LAST_STEP_TIME`).

Team 05's own `metrics.jsonl` has no `time` field. When its rows are loaded, `clickhouse/load_jsonl.py` stamps them
28 Oct 2026 plus the line number (`clickhouse/README.md`). So a run loaded from that file read "Paused" while it was
training. The page reads that file's names elsewhere too: `TILE_BPB` reads `val/bpb`.

Team 08's own `g8/metrics.jsonl` has real times. Whether the main run writes it (`--logger-factory
g5_adapter:make_writer`) is item D6 of `teams/07-infrastructure/docs/mainrun_command_checklist.md`, which is still
open. The trainer also refuses that flag on rollback runs.

What changed:
- `public-page/queries.py`: `LAST_STEP_TIME` is the later of two times:
  - the newest `loss_ntp` row's time;
  - the newest `train.step` event's time in `run_events` (source `v5-event`).

  The trainer writes `train.step` at the first step 60 s or more after the last one, with the real time. The query reads
  only `metrics_raw` and `run_events`, two of the three tables the page's ClickHouse user may read
  (`public-page/README.md`). With no events loaded, it gives what it gave before.
- `public-page/README.md`: one paragraph on where the "Paused" time comes from, next to the note on loading event files
  while the run goes.
- `public-page/test_paused_and_spikes.py`: two tests.
  - The query reads the step events.
  - On ClickHouse, through the exporter's `read_query`: a run loaded from Team 05's own file with two `train.step`
    events reads the newest event's time; a run whose rows have a time and that has no events reads its newest row; a
    run whose newest row is later than its newest event reads the row.

The loader, its 28 Oct stamp, the page and the grants are unchanged.

The runs were on one laptop, CPU, Python 3.12.10, pytest 9.1.1, ClickHouse 26.12.1 on 127.0.0.1:8123, node v22.22.1, on
main at `33f1b039` with this change.

| Run | Result | Time |
|---|---|---:|
| the new tests on main's query ([`tests.txt`](tests.txt), section 1) | 2 fail; the live one reads 28 Oct 2026 00:00:20 UTC, the loader's stamp, for a run whose newest step event is 15 Dec 16:01 UTC | 3.19 s |
| Team 08's suite with ClickHouse, dry run 2 loaded, as in #2016 (section 2) | main 958 passed; this branch 960 passed | 64.50 s; 58.77 s |
| the public page's tests with no server (section 3) | main 40 passed, 10 skipped; this branch 41 passed, 11 skipped | 0.80 s; 1.05 s |
| end to end, three runs each ([`e2e_main.log`](e2e_main.log), [`e2e_fix.log`](e2e_fix.log)) | below; the same in all three | main 0.91 to 0.96 s; this branch 0.86 to 1.07 s |

## End to end

[`e2e_paused_page.py`](e2e_paused_page.py) runs the whole chain:
- a 300-step run written like Team 05's own `metrics.jsonl`, with no `time`;
- its `train.step` events, written with Team 07's `common/events.py` `emit`, as the trainer writes them;
- `load_jsonl.py` and `load_run_events.py`, through their command lines;
- the exporter's `build_data`, as a read-only user with only the README's three grants;
- the page's own `pauseText()` from `site/index.html`, run with node.

| | page `last_step_time` | notice now | notice 11 min later, no new step |
|---|---|---|---|
| main | 2026-10-28T00:05:00Z | Paused: no new training step since 05:35 IST | Paused: no new training step since 05:35 IST |
| this branch | 2026-12-15T17:26:22Z (the newest event) | none: the run reads as live | Paused: no new training step since 22:56 IST |

## Speed

| Stage | Time |
|---|---:|
| `last_step_time` on one run of 200,000 steps (1,000,000 `metrics_raw` rows, 3,333 events), median of 20, alternating ([`timing.txt`](timing.txt)) | main 3.8 ms; this branch 4.9 ms; both return the same time |
| exporter `build_data`, all page queries, in the three end-to-end runs | main 0.20 to 0.25 s; this branch 0.18 to 0.26 s |

- **No Python loops over rows, documents, tokens or pairs:** yes. The change is one SQL string, which ClickHouse runs as
  one query.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): no hits.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root, with a ClickHouse server on 127.0.0.1:8123 and dry run 2 loaded for the full suite:

    python3 -I teams/08-monitoring/clickhouse/load_jsonl.py teams/05-architecture/results/dryrun2-1234/metrics.jsonl --run-id dryrun2-1234
    cd teams/08-monitoring && CLICKHOUSE_URL=http://127.0.0.1:8123 python3 -m pytest -q -p no:cacheprovider -rsfE alarms cost data_run grafana metrics metrics_logger public-page clickhouse/tests
    CLICKHOUSE_URL=http://127.0.0.1:8123 python3 teams/08-monitoring/jobs/2026-12-15-paused-step-events/e2e_paused_page.py --work WORK
    CLICKHOUSE_URL=http://127.0.0.1:8123 python3 teams/08-monitoring/jobs/2026-12-15-paused-step-events/timing_last_step_time.py --steps 200000

## Not covered

- A run loaded from Team 05's own file reads as live only while its event files are loaded during the run. The page's
  README already asks for a periodic event load; without one, the notice behaves as before.
- Not run on a real run's files: only on the synthetic run above and the unit fixtures.
