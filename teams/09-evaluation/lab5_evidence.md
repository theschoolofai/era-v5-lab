# Team 9 (Evaluation): Lab 5 evidence list

**Owner: Rahul Uniyal (rahulni), Team 9 lead.** Named in G9 on 28 Nov 12:33 IST, in reply to the brief.
Last update: Sun 29 Nov 2026, 21:35 IST. Due: Wed 2 Dec, 07:00 IST.

The brief's "What counts as done" has three parts. The output exists and a reviewer can reproduce it from the PR's command.
It passes the named check. Every difference from the reference check is written down.
An approved PR is not a finished task. To correct a row, tell Rahul in G9 or send a PR on this file.

PR states are from GitHub at the time above. Each number below is in the file named next to it, at the commit named.

## The evidence the brief asks for

| Brief item | Where it is |
|---|---|
| Fingerprint set sha | In use: v2, `set_sha256` `2826a3b8…d22a` (`fingerprints/v2/MANIFEST.json`, main). Refresh: v3, `3f14c40a…e8da4b` ([#909](https://github.com/theschoolofai/era-v5-lab/pull/909) at `689c1d01`) |
| Watcher test log | `harness_lab/logs/watcher_restart_test.log` ([#902](https://github.com/theschoolofai/era-v5-lab/pull/902) at `684364b9`), ends `RESULT PASS` |
| Suite definition | `harness_lab/minibench_v1.yaml` and `results/minibench_v1_card.md` ([#929](https://github.com/theschoolofai/era-v5-lab/pull/929), merged; [#984](https://github.com/theschoolofai/era-v5-lab/pull/984) at `fa82592b`) |
| Script log | `teams/12-quantization/jobs/evidence/2026-11-28-run-loop-mini/` ([#886](https://github.com/theschoolofai/era-v5-lab/pull/886), merged). The mini-benchmark stage is in [#930](https://github.com/theschoolofai/era-v5-lab/pull/930) |
| Server design | `eval_server_design.md` ([#917](https://github.com/theschoolofai/era-v5-lab/pull/917) at `c2741238`) |
| Cost per checkpoint | Card section "Cost per checkpoint" (#984). Server cost rule: #917 section 7. Strip timings: #917 `harness_lab/logs/strip_bench.log` |

## Tasks

| # | Task (brief) | Owner | PR (state) | What it shows | Still needed by Wed 2 |
|---|---|---|---|---|---|
| O | Objective: step-0 eval near random, watcher survives failure | Rahul, with TSAI | [#549](https://github.com/theschoolofai/era-v5-lab/pull/549) (merged), #902 (approved) | #549 scored dry run 1 at or near chance. #902 shows the watcher survives kills | Step-0 task scores of dry run 2. Only the step 1,221 weights are shared ([#869](https://github.com/theschoolofai/era-v5-lab/pull/869)) |
| T1 | Refresh the F2 fingerprint set, cover every reported benchmark | Tanmay Sharma | **#909 merged 1 Dec 03:13** (`b2033519`) | **v3: 35 benchmarks, 195,406 items, 12,807,619 n-grams, 223 MB, `set_sha256 db85c9a0`.** v2 unchanged and still the checker default. Three sets added after #1039/#1043 because Team 10 had excluded data built on them: INCLUDE (2,792 items), IndicSentiment (13,000), IndicXParaphrase (20,020) | **v3 is frozen.** Additions go to **v3.1** (`454e129c`, 36 sets, IndicQA), open in #1148. Then Team 1 and TSAI decide when corpus F2 moves off v2 |
| T2 | Validation shards: bits per byte, per pack and lane | Sagar A Doshi, with Raghav Tayal | No PR yet (draft PR Mon 30) | Scorer built and checked with random weights. `heldout_v1` matches dry run 2's tokens and bytes on all 15 slices (G9, 29 Nov 17:15) | The PR, then real numbers once the weights and corpus-v1 validation shards arrive |
| T3 | Test that the watcher survives a restart | Nisarg Tike | #902 (approved, `684364b9`) | 9 dry run 2 commits replayed under 5 planned and 12 random kills. Each commit scored once, no two scorers at once. Built on [#896](https://github.com/theschoolofai/era-v5-lab/pull/896) (merged) | TSAI merge |
| D1 | Mini-benchmark | Rahul, with Shishir Maharaj | #929 (merged), #984 (approved, `fa82592b`) | Full: 1,021 items and 1,059 held-out documents. Quick: 365 items and 60 prefixes. Noise per score and early-signal table in the card | TSAI merge of #984. Check on the 100M to 1B checkpoint ladder (follow-up) |
| D2 | End-to-end loop with Team 12 | Shubham (Team 12), Rahul | #886 (merged), #930 (approved, `aed4f672`) | One restartable command: strip, quantize, score, gap. #886 smoke on a synthetic bundle. #930 adds the mini-benchmark to every format | The run on the dry run 2 checkpoint (needs the weights). TSAI merge of #930 |
| D3 | Separate evaluation server | Nisarg Tike | #917 (approved, `c2741238`) | Where checkpoints come from, picking the next one, hardware, falling behind, alarms. `strip_ckpt.py` matches the export bit for bit | TSAI merge |
| D4 | Metric across tokenizers | Raghav Tayal | [#971](https://github.com/theschoolofai/era-v5-lab/pull/971) (approved, `346bfe5d`) | `metric_v1.md`: p1536 gives dry run 2's 549,042 tokens, 3,775,551 bytes and 2.0561 bpb. One frozen segmentation file | TSAI merge |
| D5 | Leaks: F2 against every reported benchmark | Tanmay Sharma | **#1017 closed 1 Dec** with both approvals recorded (TSAI, Rahul); the notes are reference material | The mechanism write-up, the v2 to v3 measurement (400 real math rows: v2 1.25 % vs v3 7.75 %, 26 documents only v3 finds, several at 0.62 coverage), the v3 harm test (2,000 docs, **0 that v2 catches and v3 misses**, PASS with one document of margin), and the blind-list patch | Nothing. Closed by agreement; no deliverable depended on the merge |
| D6 | Score the rollout model each N steps | Shishir Maharaj | [#1008](https://github.com/theschoolofai/era-v5-lab/pull/1008) (approved, `dd5c6f3f`) | `rollout_scorer.py`: the Team 9 job that Team 10's `rollout_check.py` waits for. 13 tests | One run on dry run 2 weights. N set from a measured quick pass |
| D10 | Team 10 prompt sets and F2 check of their data | Tanmay Sharma (Rahul reassigned it from Mahesh, 29 Nov 16:03) | **part b: #1055 merged 30 Nov 15:30**; **part a: [#1148](https://github.com/theschoolofai/era-v5-lab/pull/1148)** | Part b: 13 instruction + 16 math held-out rows, built only where #929 has no coverage, F2 **29 rows 0 flagged**, and **Team 10's own `test_heldout.py` passes 35/35** against them. Part a: the v2 to v3 delta on 600 real rows, **13 of 300 (4.33 %) vs 4 (1.33 %)** on OpenMathReasoning and **3 (1.00 %) vs 1 (0.33 %)** on OpenR1-Math, both samples sha256-recorded | **The rerun itself is Team 10's**, not mine: Rahul approved Sai Teja's 19-set plan (G, 1 Dec 06:13) and Anirudh took G10-3. My read is in #1148: **do not rerun at `--min-hits 1`**, because 6 of 9 new MATH flags are one shared 13-word run |
| L7 | Peer table | Sourav Dhar | [#895](https://github.com/theschoolofai/era-v5-lab/pull/895) (approved, access row) | Access for the table runs: Kaggle only, item-free outputs | The table in `peer_table/` |
| L8 | Benchmark list | Rahul, with Tanmay Sharma | [#931](https://github.com/theschoolofai/era-v5-lab/pull/931) (merged); code score protocol in #1144 (Mahesh, open) | `results/lab5_benchmark_plan.md`: seven areas, each marked with what F2 covers. **The code benchmarks #1144 depends on are all fingerprinted**: HumanEval 164, HumanEval+ 164, MBPP 500, MBPP+ 378, LiveCodeBench 1,055. **The 164 and 378 match #1144's own pinned task counts exactly**, so the fingerprint checks the same task list the score does | #1144 does not change the benchmark list, so this coverage statement still holds |
| L9 | Go and no-go numbers, with Team 5 | Rahul, with Team 5 | #931 (merged), [#951](https://github.com/theschoolofai/era-v5-lab/pull/951) (merged) | Team 9's proposed checks. #951 reads Team 9's verdict as gate `team9_holds` | The bpb tolerance agreed with Team 5. The go or hold verdict |

Supporting PRs, all merged:
- [#827](https://github.com/theschoolofai/era-v5-lab/pull/827): checks a score against its run's manifest.
- [#867](https://github.com/theschoolofai/era-v5-lab/pull/867): code protocol check.
- [#854](https://github.com/theschoolofai/era-v5-lab/pull/854): canary scan of job logs.
- [#933](https://github.com/theschoolofai/era-v5-lab/pull/933): records after #867 and #869.
Open: [#1016](https://github.com/theschoolofai/era-v5-lab/pull/1016), the job that scores Team 10's dry run 2 checkpoints (approved, `77856e66`).

## Findings

| Finding | Who | Where | Status |
|---|---|---|---|
| A watcher killed with SIGKILL left its scorer running, so two scorers shared the GPU slot after a restart | Nisarg Tike | #902 | Fixed in #902, approved by TSAI |
| Four scripts followed `fpset.VERSION`, so v3 would have moved the corpus F2 step to another set | Tanmay Sharma | #909, `6b02ae80` | Fixed: `DEFAULT_VERSION` stays v2 |
| HellaSwag: wikiHow DMCA takedown, so it is not fingerprinted | Tanmay Sharma | #909, v3 `MANIFEST.json` | Skip with reason. Label-only in the card. TSAI decides public tables |
| LiveCodeBench IDs with no letter are LeetCode, not Codeforces | Rahul | #909 review comment | Open: `livecodebench_platforms.tsv` still counts them as Codeforces |
| The tokenizer's normalizer changes the bytes of as, bn and pa text, so bytes from decoded shards are wrong | Raghav Tayal | #971 | Accepted. `metric_v1` counts stored UTF-8 bytes (`n_raw_bytes`) |
| Token windows restart context in different places per tokenizer | Raghav Tayal | #971 | One frozen segmentation file for tokenizer comparisons |

## Handoffs

| To or with | What | Evidence | Status |
|---|---|---|---|
| Teams 1 and 2 | F2 fingerprints | v2 `2826a3b8…` in Data A's F2 step. v3 in #909 | v2 in use. Move to v3 decided by Team 1 and TSAI |
| Team 10 | Code problem IDs to exclude | #909 `results/code_benchmark_ids/` (477 problems) | Same 477 as Rahul's list in lab G. Team 10 confirmed it for the rebuild in [#985](https://github.com/theschoolofai/era-v5-lab/pull/985) |
| Teams 10 and 12 | Mini-benchmark and its checks | #929, #984, #930, #1008 | Waiting for TSAI merges |
| Team 8 | Evaluation rows | `eval_mini_v1` rows, diagnostic tasks under `minibench/diagnostic/` (#930) | Metric names and run ID still to agree |
| Team 5 | Pass levels | #931, #951 | bpb tolerance still to agree |
| Team 11 | Model card, Evaluation part | [#922](https://github.com/theschoolofai/era-v5-lab/pull/922) | Team 9's text used as written |
| Team 1 | Corpus-v1 shard check (Nisarg Tike, Sourav Dhar, Sagar A Doshi) | [#755](https://github.com/theschoolofai/era-v5-lab/pull/755) (merged) | Waiting for the corpus-v1 shards |

## Waiting on others

- The step 1,221 weights of dry run 2 (TSAI). Rows O, T2, D2 and D6 and the #1016 job need them.
- Corpus-v1 shards (TSAI, after the dedup fix in issue [#986](https://github.com/theschoolofai/era-v5-lab/issues/986)). Rows T2 and the #755 check need them.
- Team 10's SFT and RL runs, for #1016 and row D10.
