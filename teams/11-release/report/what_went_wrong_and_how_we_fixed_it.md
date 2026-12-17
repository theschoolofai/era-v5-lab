# Run report: What Went Wrong and How We Fixed It (first draft)

**Date:** 17 Dec 2026
**Owner of this section:** Monitoring, with Infrastructure
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## What Went Wrong and How We Fixed It

This section lists the problems of the lab's runs: what went wrong, how the lab found it, and what fixed it.
Each item links the record and the pull request of the fix.
The main run comes first. The dry runs and rehearsals before it come next, and then the problems that reviews found before the launch.

### During the main run

[text: waiting for Monitoring and Infrastructure. Each problem of the main run: what happened, how the lab found it, what fixed it and its record]

### In the dry runs and rehearsals

#### Dry run 2 trained on other data than its job named

The run read one English web shard, not the sample mix of English, code and Indian languages ([run record](../../05-architecture/results/dryrun2-1234/README.md)).
So it saw no Indian-language text.
Monitoring's alarm on the share of Indian-language text fired when the team replayed the run's log ([#990](https://github.com/theschoolofai/era-v5-lab/pull/990)).
Architecture wrote down what the run read ([#1347](https://github.com/theschoolofai/era-v5-lab/pull/1347)). No result of dry run 2 stands for the full data mix.

#### Dry run 1 saved its model once, at the end, with no mark of a finished save

A kill during that save would have left a broken file that looked whole ([restore review](../../07-infrastructure/results/restore_dryrun1.md)).
Infrastructure found it when it restored the run.
The trainer now saves at set steps through Infrastructure's checkpoint code, and marks each save when it is complete ([#608](https://github.com/theschoolofai/era-v5-lab/pull/608)).
Dry run 2 used it.

#### Metric rows could be lost on a kill

The trainer wrote its metrics to disk only every few steps. The rows after the last write were lost when a run was killed, and a stall alarm could fire late.
The restore review and a later rehearsal found it ([issue #2063](https://github.com/theschoolofai/era-v5-lab/issues/2063)).
The trainer now also writes its metrics after a fixed time ([#2069](https://github.com/theschoolofai/era-v5-lab/pull/2069)).

#### Nothing watched dry run 1 for loss spikes

The trainer stopped only on a value that was not a number. Monitoring's rules, applied to the run's log afterwards, would have raised pages that nobody got ([loss record](../../05-architecture/experiments/results/dryrun1_loss.md)).
The trainer now holds the run on a loss spike ([#1907](https://github.com/theschoolofai/era-v5-lab/pull/1907)).
Starting Monitoring's alarms beside the main run is still open ([issue #2061](https://github.com/theschoolofai/era-v5-lab/issues/2061), [#2132](https://github.com/theschoolofai/era-v5-lab/pull/2132)).

#### The kill drill did not run in dry run 2

The plan was to kill dry run 2 and restore it. The run finished without the kill.
Infrastructure moved the drill to the main run, and rehearsed it on one graphics card on 1 Dec 2026 ([#1134](https://github.com/theschoolofai/era-v5-lab/pull/1134), [drill request](../../07-infrastructure/jobs/2026-12-01-mainrun-kill-drill.md)).
[text: waiting for Infrastructure. The result of the drill in the main run]

#### The data rehearsal of Data A failed twice

The final check of the data store failed on every part that was converted or split.
A repeated text stopped the cleaning stage, and a whole part was lost ([rehearsal record](../../01-data-a/jobs/logs/2026-12-13-streamed-rehearsal/README.md)).
Data A fixed the check ([#1949](https://github.com/theschoolofai/era-v5-lab/pull/1949)), and the converter now writes a repeated text once ([#1963](https://github.com/theschoolofai/era-v5-lab/pull/1963)).

### Found by review before the launch

Reviews of the launch path found these problems before any run hit them:

- A step that hung on every attempt was started again without end. The job wrapper now holds it ([issue #1924](https://github.com/theschoolofai/era-v5-lab/issues/1924), [#1941](https://github.com/theschoolofai/era-v5-lab/pull/1941)).
- A crash that came back on every attempt, with long gaps between attempts, was also started again without end. The wrapper now holds it ([issue #1971](https://github.com/theschoolofai/era-v5-lab/issues/1971), [#1975](https://github.com/theschoolofai/era-v5-lab/pull/1975)).
  One case is still open: a crash that the trainer reports with exit code 75 ([#2024](https://github.com/theschoolofai/era-v5-lab/pull/2024)).
- The launch path had no outside watcher for a frozen trainer. The wrapper now watches the trainer's heartbeat and ends a frozen trainer ([issue #2048](https://github.com/theschoolofai/era-v5-lab/issues/2048), [#2080](https://github.com/theschoolofai/era-v5-lab/pull/2080)).
- An upload of the final checkpoint to a store that did not answer could hold the machine with no limit. A separate watchdog now bounds it ([issue #1935](https://github.com/theschoolofai/era-v5-lab/issues/1935), [#1970](https://github.com/theschoolofai/era-v5-lab/pull/1970)).
- The message that holds the run after an approved change named a step that the launcher refuses. It now names steps that the main run accepts ([#1973](https://github.com/theschoolofai/era-v5-lab/pull/1973)). The question to TSAI on such changes is open ([issue #1943](https://github.com/theschoolofai/era-v5-lab/issues/1943)).

### What the lab learned

[text: waiting for Monitoring and Infrastructure. The lessons of the main run]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Each owner team writes its part in place of its `[text: ...]` line, or sends the text to Release.
2. Release edits each part for style only, and sends the edit back to the writer.
3. The lead of each owner team gives an OK on its part in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| During the main run | Monitoring, Infrastructure | Waits for the main run | Monitoring: no. Infrastructure: no |
| Dry run 2 data | Architecture, Monitoring | `teams/05-architecture/results/dryrun2-1234/README.md`; [#1347](https://github.com/theschoolofai/era-v5-lab/pull/1347), [#990](https://github.com/theschoolofai/era-v5-lab/pull/990) | Architecture: no. Monitoring: no |
| Dry run 1 save | Infrastructure, Architecture | `teams/07-infrastructure/results/restore_dryrun1.md`; [#608](https://github.com/theschoolofai/era-v5-lab/pull/608) | Infrastructure: no. Architecture: no |
| Metric rows | Architecture, Monitoring | [issue #2063](https://github.com/theschoolofai/era-v5-lab/issues/2063), [#2069](https://github.com/theschoolofai/era-v5-lab/pull/2069) | Architecture: no. Monitoring: no |
| Loss spikes | Monitoring, Infrastructure | `teams/05-architecture/experiments/results/dryrun1_loss.md`; [#1907](https://github.com/theschoolofai/era-v5-lab/pull/1907), [issue #2061](https://github.com/theschoolofai/era-v5-lab/issues/2061) | Monitoring: no. Infrastructure: no |
| Kill drill | Infrastructure | [#1134](https://github.com/theschoolofai/era-v5-lab/pull/1134), `teams/07-infrastructure/jobs/2026-12-01-mainrun-kill-drill.md` | Infrastructure: no |
| Data rehearsal | Data A | `teams/01-data-a/jobs/logs/2026-12-13-streamed-rehearsal/README.md`; [#1949](https://github.com/theschoolofai/era-v5-lab/pull/1949), [#1963](https://github.com/theschoolofai/era-v5-lab/pull/1963) | Data A: no |
| Found by review before the launch | Infrastructure | The issues and pull requests in the list | Infrastructure: no |
| What the lab learned | Monitoring, Infrastructure | Waits for the main run | Monitoring: no. Infrastructure: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
