# Team 08 (Monitoring): Lab 5 evidence list

Capstone Lab 5 brief (28 Nov), Team 08 block. Evidence owner: Sandeep Kunkunuru (Team 08 lead). Every row gives the
merged PR, its merge commit on `main`, the file, and the command that reproduces the number. Checked on `main` at
`d5aaaf07` (2 Dec 2026). Run the Team 08 suite with `PYTHONPATH=teams/08-monitoring pytest teams/08-monitoring/ -q`.

## Dashboard link

| What | Link | Status on 2 Dec 2026 (checked, commands below) |
|---|---|---|
| Public dashboard (`grafana/public_v1.json`, uid `era-v5-public-v1`) | https://training.theschoolofai.in → `https://training.theschoolofai.in/public-dashboards/efd2bc8757df4ed4aac1c8d740307ed3` | **Live, but behind `main`.** It serves 7 panels with auto-refresh off and **dry run 1's data** (Training Loss panel: last value 4.8906 at step 1,221 = `loss_ntp` of `teams/05-architecture/jobs/evidence/2026-11-15-dryrun1-full/metrics.jsonl`; dry run 2 ends at 5.2447). `main`'s `public_v1.json` has 10 panels and a 10 s refresh. |
| Private dashboard (`grafana/private_v1.json`, 70 panels, 58 charts and tables) | on the same host; needs a login | Not reachable without an account, so not checkable from the repo. |

**Blocker outside Team 08's control (named for TSAI):** deploying `main`'s `public_v1.json` and `private_v1.json` to the
host and loading dry run 2 there. Team 08 asked how to deploy (PR to main vs. Grafana editor access) and has no answer
yet. To load dry run 2 on the host, from the repo root:

```bash
python -I teams/08-monitoring/metrics_logger/dryrun2_composition.py teams/05-architecture/results/dryrun2-1234/metrics.jsonl --out ./out/dryrun2-1234/metrics.jsonl
python -I teams/08-monitoring/clickhouse/load_jsonl.py --run-id dryrun2-1234 ./out/dryrun2-1234/metrics.jsonl --url $CLICKHOUSE_URL
python -I teams/08-monitoring/alarms/alarms.py --jsonl ./out/dryrun2-1234/metrics.jsonl --coverage ./out/dryrun2-1234/coverage.jsonl > ./out/dryrun2-1234/alarms.jsonl
python -I teams/08-monitoring/clickhouse/load_run_events.py --run-id dryrun2-1234 --url $CLICKHOUSE_URL \
  --commits teams/05-architecture/results/dryrun2-1234/commits.jsonl \
  --alarms ./out/dryrun2-1234/alarms.jsonl --alarm-coverage ./out/dryrun2-1234/coverage.jsonl
# then import grafana/private_v1.json and grafana/public_v1.json (grafana/README.md sections 3-4) and pick run dryrun2-1234
```

How the status was checked (anonymous, Grafana's public-dashboard API):

```bash
curl -s https://training.theschoolofai.in | grep -o 'public-dashboards/[0-9a-f]*'
curl -s https://training.theschoolofai.in/api/public/dashboards/efd2bc8757df4ed4aac1c8d740307ed3   # title, uid, panels, refresh
# Training Loss (panel 2), last 60 days: last row = step 1221, value 4.890637489035726
curl -s -X POST -H 'Content-Type: application/json' \
  https://training.theschoolofai.in/api/public/dashboards/efd2bc8757df4ed4aac1c8d740307ed3/panels/2/query \
  -d '{"intervalMs":60000,"maxDataPoints":2000,"timeRange":{"from":"<now - 60 d, ms>","to":"<now, ms>"}}'
```

## Tasks

| # | Task (brief) | Evidence | Merge commit | How to check |
|---|---|---|---|---|
| T1 | Log per-batch composition (Indic share, lane shares) and the data position next to loss | #925: `metrics_logger/composition.py`, `docs/composition_w5.md`; private panels 35-37 | `c2959217` | `pytest teams/08-monitoring/metrics_logger/test_composition.py -q`; dry run 2: 20,004,864 tokens seen at step 1,221 (`metrics_logger/dryrun2_composition.py`) |
| T2 | Alarm if native Indic share leaves 8% ± a tolerance we propose | #925: `alarms/alarms.py` rule 8; `alarms/replay_dryrun2_indic_share.log` | `c2959217` | `python -I teams/08-monitoring/alarms/alarms.py --jsonl <dryrun2 + composition>`: `indic_share` page at step 50. Measured false-alarm rate and new tolerance: follow-up PR to TSAI's #925 review (see below). |
| T3 | Show the rota and one test alarm | This file: [Rota](#rota) and [Test alarm](#test-alarm) | this PR | below |

## Design tasks from TSAI

| # | Task | Evidence | Merge commit | How to check |
|---|---|---|---|---|
| 1 | Build the training dashboard (V4 reference) | `grafana/private_v1.json` (70 panels, ids unique, no overlaps: #1064's all-pairs test) and `grafana/public_v1.json` (10 panels) | panels from #925 `c2959217`, #988 `5ab11e68`, #1031 `c904404f`, #1064 `897e6a4e`, #1087 `7d9e3465`, #997 `37128b38`, #1155 `a2e138b0`, #1168 `97cce479` | `pytest teams/08-monitoring/grafana -q` |
| 2 | Research: panels a training dashboard needs, why, which failure | #903: `docs/dashboard_research_w5.md` (V4 audit, panel table) | `804506e6` | read the file |
| 3 | Deliver: running dashboard on dry run 2 at a link; each alarm firing once on a replay | Link: [above](#dashboard-link) (blocker named). Replay: #990 `alarms/replay_dryrun2_all_alarms.py` and `.log` (sha256 `9057e443…`), 9 of 9 rules | `6bb1e523` | `python -I teams/08-monitoring/alarms/replay_dryrun2_all_alarms.py` |
| 4 | Bits per byte as the main loss line, and why loss per position is not enough | #988: private BPB panels 44-46, `docs/training_bpb.md`; #903 section 3 (proof on dry run 2) | `5ab11e68`, `804506e6` | `pytest teams/08-monitoring/grafana/test_private_bpb.py -q` |

**Replay log, 9 of 9 rules** (#990, input `dryrun2-1234/metrics.jsonl` sha256 `2b764501…`): `indic_share` page at 50,
`throughput_drop` warn at 226, `spike_score` page at 1,184 (natural, default settings); `ema_z` warn at 544,
`val_regression` warn at 50 (natural, opt-in settings); `non_finite` stop at 1,221, `moe_routing` warn at 1,221,
`static_bound` warn at 1,221, `eval_lag` page at 590 (one injected fault each). Panel 39 shows each rule's state on the
raw log as fired / ok / **could not evaluate** / off (#1168 `97cce479`; `moe_routing` could not evaluate the raw
`expert_load`).

## Rota

Who looks at the dashboard and answers its pages during the main run. **Names are TBD: Team 08 confirms them in the
team channel before the main run starts**; the duties below hold whoever is on watch.

| Day (IST) | On watch | Backup |
|---|---|---|
| Monday | TBD | TBD |
| Tuesday | TBD | TBD |
| Wednesday | TBD | TBD |
| Thursday | TBD | TBD |
| Friday | TBD | TBD |
| Saturday, Sunday | TBD | TBD |

What the person on watch does: open the private dashboard at the start, middle and end of their day; for a **page**
(spike_score, indic_share, eval_lag) or a **stop** (non_finite), post in the Team 08 channel within 30 minutes with the
rule, step and panel, and tell the team that owns the cause (Team 05 for loss and routing, Team 07 for restarts and
system, Team 09 for evaluation); for a **warn**, note it in the day's update. A rule that reads **could not evaluate**
on panel 39 is reported like a warn: the alarm is blind, not quiet.

## Test alarm

One test alarm, end to end, from the replay to the alarm-state panel:

```bash
python -I teams/08-monitoring/metrics_logger/dryrun2_composition.py teams/05-architecture/results/dryrun2-1234/metrics.jsonl --out /tmp/dr2/metrics.jsonl
python -I teams/08-monitoring/alarms/alarms.py --jsonl /tmp/dr2/metrics.jsonl --coverage /tmp/dr2/coverage.jsonl > /tmp/dr2/alarms.jsonl
```

Its log line (`alarms/replay_dryrun2_indic_share.log`, `main` `d5aaaf07`):

```
{"step": 50, "metric": "indic_share", "rule": "indic_share", "severity": "page", "value": 0.0, "target": 0.08, "tolerance": 0.01, "window": 50, "detail": "native Indic share 0.00% over the last 50 batches is outside 8% +/- 1 points"}
```

Under the rota above, the person on watch posts it as a page. Loaded with `load_run_events.py --alarms ... --alarm-coverage`,
it shows on private panel 39 as `indic_share` **fired** (page, step 50), and on panel 40 as an event at step 50.

## Open follow-ups

- **#925 review follow-up** (branch `shivam_w5_925_review_followup`): the trainer keys Team 05 must write, the measured
  false-alarm rate (8% ± 1 point over 50 batches: 220 false pages per 100,000 batches even when the loader holds 8% per
  batch; proposed 8% ± 3 points over 100 batches: 0), and the dry run 2 finding at the top of the doc. With it, the test
  alarm above fires at step 100.
- **Trainer**: Team 05's trainer does not yet write `indic_share`, `lane_share_tokens` or `data_tokens_seen`, so panels
  35-37 stay empty for a live run until it does.
