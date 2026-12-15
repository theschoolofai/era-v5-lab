# Run report: Monitoring the Training Run (first draft)

**Date:** 11 Dec 2026
**Owner of this section:** Monitoring
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Monitoring the Training Run

A long training run can lose hours of compute if a fault goes unnoticed.
The Monitoring team built the logging pipeline, the storage tables, the dashboards and the alarm suite for the run.
This section records the tools the team built, how it tested them and what waits on the main run.

### Metrics logging and storage

The Monitoring team built a buffered JSON Lines writer (`MetricsWriter`) for the training loop ([#250](https://github.com/theschoolofai/era-v5-lab/pull/250), [#1271](https://github.com/theschoolofai/era-v5-lab/pull/1271)).
It buffers ordinary rows in memory and flushes them on a fixed step cadence.
When a row holds NaN or Inf, the writer flushes it at once so a crash never loses the fault.
An adapter connects Architecture's trainer to `MetricsWriter` and preserves step time and token counts for downstream panels ([#1498](https://github.com/theschoolofai/era-v5-lab/pull/1498)).

The writer records training loss, validation loss, validation bits per byte, throughput, gradient norms, clipping flags and routing balance.
It also logs per-batch data composition and data position next to loss, including native Indian-language share and per-lane shares ([#925](https://github.com/theschoolofai/era-v5-lab/pull/925), [#1232](https://github.com/theschoolofai/era-v5-lab/pull/1232)).
With Post-training, the team added reinforcement-learning metrics to the same catalogue and writer ([#493](https://github.com/theschoolofai/era-v5-lab/pull/493), [#551](https://github.com/theschoolofai/era-v5-lab/pull/551)).
For incident diagnosis, the team added a per-token Parquet writer that activates on fault triggers ([#494](https://github.com/theschoolofai/era-v5-lab/pull/494)).

ClickHouse stores the run metrics, system events, checkpoint commits, alarm hits and shard composition ([#250](https://github.com/theschoolofai/era-v5-lab/pull/250), [#732](https://github.com/theschoolofai/era-v5-lab/pull/732), [#774](https://github.com/theschoolofai/era-v5-lab/pull/774)).
A live file watcher (`watch_jsonl.py`) streams new rows from disk into ClickHouse as the trainer writes them.
On a replay of the first dry run, rows reached ClickHouse and Grafana within the Gate 3 latency target with no missing steps ([#703](https://github.com/theschoolofai/era-v5-lab/pull/703)).
The watcher tags each row with its attempt and rollback lineage, so charts separate surviving steps from abandoned rollback branches ([#1480](https://github.com/theschoolofai/era-v5-lab/pull/1480), [#1523](https://github.com/theschoolofai/era-v5-lab/pull/1523), [#1643](https://github.com/theschoolofai/era-v5-lab/pull/1643)).

### Private and public dashboards

The team audited the V4 reference dashboard and documented the panels needed to catch training failures ([#903](https://github.com/theschoolofai/era-v5-lab/pull/903)).
The lab runs two separate dashboards: a private dashboard for operators and a public view for outside readers.

The private Grafana dashboard (`private_v1.json`) plots bits per byte as the main training loss line alongside loss per token ([#988](https://github.com/theschoolofai/era-v5-lab/pull/988), [#1064](https://github.com/theschoolofai/era-v5-lab/pull/1064)).
Bits per byte does not depend on the tokenizer, so runs with different tokenizers compare on one axis.
The private dashboard also shows batch composition, routing balance, step time, checkpoint events, system health and data-run progress ([#925](https://github.com/theschoolofai/era-v5-lab/pull/925), [#997](https://github.com/theschoolofai/era-v5-lab/pull/997), [#1031](https://github.com/theschoolofai/era-v5-lab/pull/1031), [#1155](https://github.com/theschoolofai/era-v5-lab/pull/1155), [#1475](https://github.com/theschoolofai/era-v5-lab/pull/1475)).
A private cost panel computes running spend and cost per billion tokens from logged step times and caller-supplied node prices ([#1465](https://github.com/theschoolofai/era-v5-lab/pull/1465)).
The cost panel stores no price: the saved price is 0, and the panel stays empty until one is set.

The public Grafana dashboard (`public_v1.json`) is read-only and shows training progress, pace and shard composition ([#495](https://github.com/theschoolofai/era-v5-lab/pull/495), [#732](https://github.com/theschoolofai/era-v5-lab/pull/732), [#779](https://github.com/theschoolofai/era-v5-lab/pull/779), [#817](https://github.com/theschoolofai/era-v5-lab/pull/817)).
Automated tests verify that the public dashboard never exposes compute costs, hardware names or private host details ([#732](https://github.com/theschoolofai/era-v5-lab/pull/732), [#841](https://github.com/theschoolofai/era-v5-lab/pull/841)).
The team also compared public training dashboard references and added a lightweight custom public dashboard page ([#1389](https://github.com/theschoolofai/era-v5-lab/pull/1389), [#1654](https://github.com/theschoolofai/era-v5-lab/pull/1654)).

### Alarms and replay tests

The Monitoring team built two groups of automated alarms: row rules and clock rules.

Row rules inspect every metrics row as it arrives ([#136](https://github.com/theschoolofai/era-v5-lab/pull/136), [#839](https://github.com/theschoolofai/era-v5-lab/pull/839), [#925](https://github.com/theschoolofai/era-v5-lab/pull/925), [#1256](https://github.com/theschoolofai/era-v5-lab/pull/1256)):

- **Non-finite stop:** stops the run when any metric is NaN or Inf.
- **Loss spike:** pages when training loss or gradient norm jumps far above its trailing mean.
- **Throughput drop:** warns when tokens per second fall well below the trailing baseline for a sustained window.
- **Native Indian-language share:** pages when the batch share drifts outside the 8% target band approved at Gate 3.
- **Routing balance and static bounds:** warn on dead experts, routing collapse or out-of-range values.

Clock rules catch silent failures when a process stops writing rows ([#1417](https://github.com/theschoolofai/era-v5-lab/pull/1417), [#1497](https://github.com/theschoolofai/era-v5-lab/pull/1497)):

- **No new step:** pages when no new metrics row arrives within the stall limit.
- **Node lost:** pages when one training node stops writing event lines while other nodes keep writing.
- **Data part failed and worker silent:** page when a data-run part fails repeatedly or a data worker stops sending heartbeats.

With Evaluation, the team built an evaluation-lag alarm (`eval_lag.py`) that pages when checkpoint scoring falls behind training ([#769](https://github.com/theschoolofai/era-v5-lab/pull/769), [#822](https://github.com/theschoolofai/era-v5-lab/pull/822)).
After rollback support landed, the team updated this alarm to apply every rollback cut rather than only the newest one ([#1480](https://github.com/theschoolofai/era-v5-lab/pull/1480), [#1643](https://github.com/theschoolofai/era-v5-lab/pull/1643)).

To stop silent blind spots, the private alarm panel distinguishes three states for every rule: fired, ok and could not evaluate ([#1168](https://github.com/theschoolofai/era-v5-lab/pull/1168)).
Each row rule and the evaluation-lag alarm fired once in a replay of the second dry run ([#990](https://github.com/theschoolofai/era-v5-lab/pull/990)).
The rules for non-finite values, routing balance, static bounds and evaluation lag fired on copies with one injected fault.
The EMA z-score and validation regression rules fired with opt-in settings.
The clock rules have tests on made-up rows, event lines and part states ([#1417](https://github.com/theschoolofai/era-v5-lab/pull/1417), [#1497](https://github.com/theschoolofai/era-v5-lab/pull/1497)).
Fault-injection tests cover dead experts, GPU memory and throughput drops ([#839](https://github.com/theschoolofai/era-v5-lab/pull/839)).
An alarm router (`notify.py`) maps stop and page severities to the daily on-call rota and warns to the team channel ([#1417](https://github.com/theschoolofai/era-v5-lab/pull/1417)).
Demo mode always forces dry-run output so sample alarms can never page the live rota ([#1499](https://github.com/theschoolofai/era-v5-lab/pull/1499)).

### Health checks and watch rota

With Infrastructure, the team defined the `v5-health/1` node health-check JSON contract and validator ([#125](https://github.com/theschoolofai/era-v5-lab/pull/125)).
The team also prepared a companion job request for live monitoring during dry runs ([#833](https://github.com/theschoolofai/era-v5-lab/pull/833)).
For the main run, Monitoring set a seven-day watch rota in IST with a primary watcher and a backup for every day ([#1316](https://github.com/theschoolofai/era-v5-lab/pull/1316)).
The backup takes any page that is not answered within [number: waiting for TSAI] minutes.

[text: waiting for TSAI. Live monitoring outcomes, alarm counts and uptime during the main run]

### What this section cannot tell

- Live alarm paging awaits lab-owned credentials and notification endpoints from TSAI.
  Until those are configured, every sender stays in dry-run or unconfigured mode.
- Node-to-controller transport for event files under `$V5_EVENTS_DIR` is not built inside Monitoring (`alarms/r1_alarms.md`, [#1417](https://github.com/theschoolofai/era-v5-lab/pull/1417)).
  Monitoring owns watchers, parsers and loaders, and waits on TSAI to assign file shipping or a shared mount.
- The throughput-drop alarm catches sudden drops, but a very slow downward slide can pull its trailing baseline down with it ([#839](https://github.com/theschoolofai/era-v5-lab/pull/839)).
- Live main-run dashboard uptime, alert volume and incident response times can be reported only after the main run ends.

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Monitoring writes the section, or sends the text to Release.
2. Release edits for style only, and sends the edit back.
3. The Monitoring lead gives an OK in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Metrics logging and storage | Monitoring, with Architecture and Post-training | `teams/08-monitoring/metrics_logger/`, `teams/08-monitoring/clickhouse/`, [#250](https://github.com/theschoolofai/era-v5-lab/pull/250), [#493](https://github.com/theschoolofai/era-v5-lab/pull/493), [#494](https://github.com/theschoolofai/era-v5-lab/pull/494), [#551](https://github.com/theschoolofai/era-v5-lab/pull/551), [#703](https://github.com/theschoolofai/era-v5-lab/pull/703), [#732](https://github.com/theschoolofai/era-v5-lab/pull/732), [#774](https://github.com/theschoolofai/era-v5-lab/pull/774), [#925](https://github.com/theschoolofai/era-v5-lab/pull/925), [#1232](https://github.com/theschoolofai/era-v5-lab/pull/1232), [#1271](https://github.com/theschoolofai/era-v5-lab/pull/1271), [#1480](https://github.com/theschoolofai/era-v5-lab/pull/1480), [#1498](https://github.com/theschoolofai/era-v5-lab/pull/1498), [#1523](https://github.com/theschoolofai/era-v5-lab/pull/1523), [#1643](https://github.com/theschoolofai/era-v5-lab/pull/1643) | Monitoring: yes |
| Private and public dashboards | Monitoring, with Infrastructure and Release | `teams/08-monitoring/grafana/`, `teams/08-monitoring/cost/`, `teams/08-monitoring/public-page/`, [#495](https://github.com/theschoolofai/era-v5-lab/pull/495), [#732](https://github.com/theschoolofai/era-v5-lab/pull/732), [#779](https://github.com/theschoolofai/era-v5-lab/pull/779), [#817](https://github.com/theschoolofai/era-v5-lab/pull/817), [#841](https://github.com/theschoolofai/era-v5-lab/pull/841), [#903](https://github.com/theschoolofai/era-v5-lab/pull/903), [#925](https://github.com/theschoolofai/era-v5-lab/pull/925), [#988](https://github.com/theschoolofai/era-v5-lab/pull/988), [#997](https://github.com/theschoolofai/era-v5-lab/pull/997), [#1031](https://github.com/theschoolofai/era-v5-lab/pull/1031), [#1064](https://github.com/theschoolofai/era-v5-lab/pull/1064), [#1155](https://github.com/theschoolofai/era-v5-lab/pull/1155), [#1389](https://github.com/theschoolofai/era-v5-lab/pull/1389), [#1465](https://github.com/theschoolofai/era-v5-lab/pull/1465), [#1475](https://github.com/theschoolofai/era-v5-lab/pull/1475), [#1654](https://github.com/theschoolofai/era-v5-lab/pull/1654) | Monitoring: yes |
| Alarms and replay tests | Monitoring, with Evaluation | `teams/08-monitoring/alarms/`, [#136](https://github.com/theschoolofai/era-v5-lab/pull/136), [#769](https://github.com/theschoolofai/era-v5-lab/pull/769), [#822](https://github.com/theschoolofai/era-v5-lab/pull/822), [#839](https://github.com/theschoolofai/era-v5-lab/pull/839), [#925](https://github.com/theschoolofai/era-v5-lab/pull/925), [#990](https://github.com/theschoolofai/era-v5-lab/pull/990), [#1168](https://github.com/theschoolofai/era-v5-lab/pull/1168), [#1256](https://github.com/theschoolofai/era-v5-lab/pull/1256), [#1417](https://github.com/theschoolofai/era-v5-lab/pull/1417), [#1480](https://github.com/theschoolofai/era-v5-lab/pull/1480), [#1497](https://github.com/theschoolofai/era-v5-lab/pull/1497), [#1499](https://github.com/theschoolofai/era-v5-lab/pull/1499), [#1643](https://github.com/theschoolofai/era-v5-lab/pull/1643) | Monitoring: yes |
| Health checks and watch rota | Monitoring, with Infrastructure | `teams/08-monitoring/health-check/`, `teams/08-monitoring/EVIDENCE_W5.md`, [#125](https://github.com/theschoolofai/era-v5-lab/pull/125), [#833](https://github.com/theschoolofai/era-v5-lab/pull/833), [#1316](https://github.com/theschoolofai/era-v5-lab/pull/1316) | Monitoring: yes |
| What this section cannot tell | Monitoring | `teams/08-monitoring/EVIDENCE_W5.md`, `teams/08-monitoring/alarms/r1_alarms.md`, [#839](https://github.com/theschoolofai/era-v5-lab/pull/839) | Monitoring: yes |

`--numbers` notes: `8%` and `Gate 3` are approved in `updates/gate3.md`. `0` is the empty saved default price in `cost/README.md`. `two`, `three`, `seven` and `billion` are plain English words or standard units, not unapproved run measurements.

- [x] The text names teams only, and no person
- [x] The text states no model design detail
- [x] Every unapproved number is written as `[number: waiting for TSAI]`
- [x] `python teams/11-release/style/check_style.py teams/11-release/report/monitoring_the_training_run.md --numbers` passes with 0 errors
- [ ] Release reviewed for style
- [ ] TSAI approved this pull request
