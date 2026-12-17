# T01 for T08: indic_share counts the translated sangraha-s packs, as the 8% does (15 Dec 2026)

TSAI ruled on 28 Nov that the four translated `ind-<lang>-sangraha-s` packs count inside the 8% Indic share of every
batch (`teams/02-data-b/mix/indic_share_v2.md`). Team 06's production weights hold all Indic packs at 8%, sangraha-s
included (`configs/mixture/weights_equal.yaml`, split `indic_share_v2.csv`). `metrics_logger/composition.py` counted
native Indic only, and the `indic_share` alarm (rule 8) compares that against 8% ± 1 point. So a batch that follows the
mix reads 8% minus the sangraha-s part:

| Supply | sangraha-s part of the 8% | `indic_share` on main |
|---|---:|---:|
| corpus-v1 shards (Team 02's `indic_share_v2.csv`, packs weighted by their tokens inside a language) | 0.84 points | 7.16%, 0.16 points inside the band |
| Team 02's caps files (`source_list_v1_caps_1t.csv` and `_10t.csv`, `unique_tokens_to_shard_b`) | 1.19 points | 6.81%: the alarm pages after 50 batches |

What changed:
- `metrics_logger/composition.py`: `indic_share` is the `indic` plus `indic_translated` lanes' tokens over the batch's
  tokens (`INDIC_SHARE_LANES`). Romanised documents still do not count. The native-only share stays in
  `lane_share_tokens` (`indic`).
- The alarm's logic is unchanged. Its message, the `--indic-target` help, the alarm table in `alarms/README.md`,
  `docs/composition_w5.md` and the title of private panel 35 say "native plus translated".
- Team 05 writes the key through Team 08's `batch_composition` (`harness/week2/mixture_source.py`). Its tests pinned the
  native-only value: `tests/test_composition_keys.py` now expects native plus translated (0.10 for its 8% + 2% fixture,
  and the loader's Indic tokens in the real-loader test). Two docstrings in `mixture_source.py` say the same.
- New tests:
  - `metrics_logger/test_composition.py`: a batch built from Team 02's real split reads 8%, its native part about 7.16%.
  - `alarms/tests/test_indic_share.py`: 100 healthy batches with 1.2 translated points never page.
  - The translated-and-romanised test now expects the translated pack in the share.

The runs were on one laptop, CPU, Python 3.12.10, pytest 9.1.1, torch 2.13.0, on main at `33f1b039` with this change.

| Run | Result | Time |
|---|---|---:|
| the new and changed tests on main's code ([`tests.txt`](tests.txt), section 1) | 5 fail: the 3 Team 08 tests (7.16% and 6.8% read, a page at step 50) and the 2 Team 05 assertions (0.08, not 0.10) | 3.85 s |
| Team 08's suite, as in #2016 (section 2; no ClickHouse server, 28 tests skip) | main 930 passed; this branch 932 passed | 24.28 s; 24.09 s |
| Team 05's tests that load `mixture_source.py` (section 3) | 58 passed, 2 skipped on both (the 2 need `G6_MIXTURE_CONFIG`) | 42.54 s; 45.62 s |
| Team 05's real-loader tests on Team 06's loader, with the end-to-end corpus (section 4) | 23 passed on main and on this branch; the changed test fails on main's code (0.066, not 0.080) | 4.72 s |
| end to end, loader to alarm ([`e2e_main.log`](e2e_main.log), [`e2e_fix.log`](e2e_fix.log)) | below | 5.47 s; 5.06 s |

## End to end

[`e2e_loader_to_alarm.py`](e2e_loader_to_alarm.py) runs the real chain on synthetic shard-v1 files:
- Team 06's `MixtureLoader`, with the production weights and the production split;
- Team 05's `MixtureStream.composition_row()`;
- Team 08's `batch_composition`, then `AlarmMonitor`.

The shards are Team 06's test corpus (`correctness/test_mixture_loader.py`). The Indic packs get documents in proportion
to their tokens in Team 02's caps file, so the loader puts the sangraha-s packs at 1.278 points of its 8%. 200 batches of
16 x 1,024 positions:

| | `indic_share` mean (min, max) | native part | `indic_share` pages |
|---|---|---:|---:|
| main | 6.598% (5.786%, 7.662%) | 6.598% | 1, at step 50: "native Indic share 6.60% over the last 50 batches is outside 8% +/- 1 points" |
| this branch | 8.000% (7.991%, 8.007%) | 6.598% | 0 |

## Speed

| Stage | Time |
|---|---:|
| `batch_composition`, 25 packs, warm, alternating ([`timing.txt`](timing.txt)) | main 28.2 and 28.1 us per batch; this branch 28.5 and 28.5 us |
| 200 batches, loader to alarm ([`e2e_fix.log`](e2e_fix.log)) | main 3.60 s; this branch 3.66 s |

- **No Python loops over rows, documents, tokens or pairs:** yes. The added line sums 2 lanes per batch.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): one hit, `all_tokens` in that line, explained there.
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest -q -p no:cacheprovider teams/08-monitoring/metrics_logger/test_composition.py teams/08-monitoring/alarms/tests/test_indic_share.py teams/05-architecture/tests/test_composition_keys.py teams/08-monitoring/grafana/test_private_composition_panels.py
    cd teams/08-monitoring && python3 -m pytest -q -p no:cacheprovider -rsfE alarms cost data_run grafana metrics metrics_logger public-page clickhouse/tests
    PYTHONDONTWRITEBYTECODE=1 python3 teams/08-monitoring/jobs/2026-12-15-indic-share-translated/e2e_loader_to_alarm.py --work WORK --batches 200
    G6_MIXTURE_CONFIG=WORK/config.json python3 -m pytest -q -p no:cacheprovider "teams/05-architecture/tests/test_composition_keys.py::RealLoaderTests"

## Not covered

- ClickHouse-backed panel tests: no server here. The panel 35 change is its title only; its query still reads
  `indic_share`.
- `grafana/README.md` still says "native Indic share per batch" for panels 35 to 37. The next line is edited by #2104,
  so changing it here would conflict.
- `alarms/indic_share_false_alarm.py` and its log are left as they are. They model per-batch shares around a target and
  do not depend on what the share counts.
- The share a real main-run batch reads depends on that run's shards. The 6.81% above is from Team 02's caps files.
