# Team 9 (Evaluation): Lab 5 evidence list

**Owner: Rahul Uniyal (rahulni), Team 9 lead.** Named in G9 on 28 Nov 12:33 IST, in reply to the brief.
Last update: Tue 1 Dec 2026, 23:31 IST. Due: Wed 2 Dec, 07:00 IST.

The brief's "What counts as done" has three parts. The output exists and a reviewer can reproduce it from the PR's command.
It passes the named check. Every difference from the reference check is written down.
An approved PR is not a finished task. To correct a row, tell Rahul in G9 or send a PR on this file.

PR states are from GitHub at the time above. Each number below is in the file named next to it, at the commit named.
A merged PR is cited by its merge commit on main. An open PR is named by its number only, as its head can still change.
Every commit hash here passes Release's check (`teams/11-release/checks/check_evidence_hashes.py`, [#1100](https://github.com/theschoolofai/era-v5-lab/pull/1100)).

## The evidence the brief asks for

| Brief item | Where it is |
|---|---|
| Fingerprint set sha | In use: v2, `set_sha256` `2826a3b8…d22a` (`fingerprints/v2/MANIFEST.json`, main). Team 1's F2 step and `fpset.DEFAULT_VERSION` still pin v2. Refresh: v3, `set_sha256` `db85c9a0…9150`, frozen ([#909](https://github.com/theschoolofai/era-v5-lab/pull/909), merged as `b9419514`). Freeze note: `fingerprints/V3_FROZEN.md`. Next: v3.1, `set_sha256` `454e129c…0166`, 36 sets, v3 plus IndicQA ([#1148](https://github.com/theschoolofai/era-v5-lab/pull/1148), merged as `ba63ff07`) |
| Watcher test log | `harness_lab/logs/watcher_restart_test.log` ([#902](https://github.com/theschoolofai/era-v5-lab/pull/902), merged as `4de5eed5`), ends `RESULT PASS` |
| Suite definition | `harness_lab/minibench_v1.yaml` and `results/minibench_v1_card.md` ([#929](https://github.com/theschoolofai/era-v5-lab/pull/929), merged; [#984](https://github.com/theschoolofai/era-v5-lab/pull/984), merged as `b7525c66`) |
| Script log | `teams/12-quantization/jobs/evidence/2026-11-28-run-loop-mini/` ([#886](https://github.com/theschoolofai/era-v5-lab/pull/886), merged). The mini-benchmark stage: [#930](https://github.com/theschoolofai/era-v5-lab/pull/930), merged as `a2e63b9a`. Device rule: [#1062](https://github.com/theschoolofai/era-v5-lab/pull/1062), merged as `baee7bf8` |
| Server design | `eval_server_design.md` ([#917](https://github.com/theschoolofai/era-v5-lab/pull/917), merged as `90cd27ae`) |
| Cost per checkpoint | Card section "Cost per checkpoint" (#984). Server cost rule: #917 section 7. Strip timings: #917 `harness_lab/logs/strip_bench.log` |
| Scorer proof (short run) | Three proofs that the trainer's held-out bpb and Team 9's scorers agree on a short-run checkpoint. Rahul: step-40 bpb 4.254999 from the trainer, `val_bpb.py` and `rollout_scorer.py --profile full`, difference 0 on pooled, 4 groups and 15 slices ([#1051 comment](https://github.com/theschoolofai/era-v5-lab/pull/1051#issuecomment-7271941000), [#1008 comment](https://github.com/theschoolofai/era-v5-lab/pull/1008#issuecomment-7271941770)). Tanmay: `results/scorer_proof.md`, pooled difference 4.75e-09, same 549,042 tokens and 3,775,551 bytes ([#1078](https://github.com/theschoolofai/era-v5-lab/pull/1078), merged as `1481668e`). #1148 adds a weights check to `harness_lab/verify_bpb_scorer.py`: it fails unless the weights hash matches the trainer's `final_model_sha256`. `scorer_proof.md` still records the run before that check. Sagar: his own retrain of the same config, step-40 bpb 4.241562 from the trainer and from `val_bpb.py`, difference 0 on every row, counts exact ([#1051](https://github.com/theschoolofai/era-v5-lab/pull/1051), `val_bpb/results/2026-11-30_shortrun_reference/`) |

## Tasks

| # | Task (brief) | Owner | PR (state) | What it shows | Still needed by Wed 2 |
|---|---|---|---|---|---|
| O | Objective: step-0 eval near random, watcher survives failure | Rahul, with TSAI | [#549](https://github.com/theschoolofai/era-v5-lab/pull/549) (merged), #902 (merged) | #549 scored dry run 1 at or near chance. #902 shows the watcher survives kills | Step-0 task scores of dry run 2. Only the step 1,221 weights are shared ([#869](https://github.com/theschoolofai/era-v5-lab/pull/869)) |
| T1 | Refresh the F2 fingerprint set, cover every reported benchmark | Tanmay Sharma | #909 (merged as `b9419514`), #1148 (merged as `ba63ff07`) | v3 is frozen: 35 sets. 13 benchmarks not covered, each with a reason: 4 `skip` (HellaSwag by TSAI's DMCA ruling, FrontierMath, RULER, OneRULER) and 9 `planned`. v2 is unchanged. #1148 adds the freeze note and v3.1: v3 plus IndicQA, 36 sets, 12 not covered | Two of TSAI's three #909 merge points are done in #1148: the freeze note, and the split-name note in `benchmarks.toml`. Open: the licence rows of IndicSentiment and IndicXParaphrase still say "flagged to TSAI". They do not yet record TSAI's ruling: contamination checks only (Tanmay). Move of corpus F2 to v3: Team 1 and TSAI. Team 1's v3 harm check passes 31 of 31 packs ([#1136](https://github.com/theschoolofai/era-v5-lab/pull/1136), merged as `174e4716`) |
| T2 | Validation shards: bits per byte, per pack and lane | Sagar A Doshi, with Raghav Tayal | [#1051](https://github.com/theschoolofai/era-v5-lab/pull/1051) (open, approved by Rahul; TSAI's change request of 30 Nov still stands) | `val_bpb/`: per pack and lane, group PASS/FAIL, lane check on every shard. Corpus-v1 validation run: 33 shards, 37,397,114 scored tokens, 177,345,810 bytes (random weights). The short-run proofs above use `val_bpb.py`. Sagar's own proof was added on 1 Dec: PASS, difference 0 | TSAI's merge. Real numbers once the step 1,221 weights are shared |
| T3 | Test that the watcher survives a restart | Nisarg Tike | #902 (merged as `4de5eed5`) | 9 dry run 2 commits replayed under 5 planned and 12 random kills. Each commit scored once, no two scorers at once. Built on [#896](https://github.com/theschoolofai/era-v5-lab/pull/896) (merged) | Done |
| D1 | Mini-benchmark | Rahul, with Shishir Maharaj | #929 (merged), #984 (merged as `b7525c66`) | Full: 1,021 items and 1,059 held-out documents. Quick: 365 items and 60 prefixes. Noise per score and early-signal table in the card | Check on the 100M to 1B checkpoint ladder (follow-up) |
| D2 | End-to-end loop with Team 12 | Shubham (Team 12), Rahul | #886 (merged), #930 (merged as `a2e63b9a`), #1062 (merged as `baee7bf8`) | One restartable command: strip, quantize, score, gap. #886 smoke on a synthetic bundle. #930 adds the mini-benchmark to every format. #1062 marks the native-to-bf16 gap as not compared when devices differ | The run on the dry run 2 checkpoint (needs the weights) |
| D3 | Separate evaluation server | Nisarg Tike | #917 (merged as `90cd27ae`) | Where checkpoints come from, picking the next one, hardware, falling behind, alarms. `strip_ckpt.py` matches the export bit for bit | Done |
| D4 | Metric across tokenizers | Raghav Tayal | [#971](https://github.com/theschoolofai/era-v5-lab/pull/971) (merged as `cab9c597`) | `metric_v1.md`: p1536 gives dry run 2's 549,042 tokens, 3,775,551 bytes and 2.0561 bpb. One frozen segmentation file | Done |
| D5 | Leaks: F2 against every reported benchmark | tanmays369 | #909 (merged), [#1017](https://github.com/theschoolofai/era-v5-lab/pull/1017) (merged as `78df9ff9`), [#1183](https://github.com/theschoolofai/era-v5-lab/pull/1183) (merged as `71655415`) | #1017: how a fingerprint set can hide a leak, measured. It gives the mechanism and the v2 to v3 measurement. On 400 real math rows, v2 flags 1.25 % and v3 flags 7.75 %. 26 documents only v3 finds, several at 0.62 coverage. Harm test: 2,000 docs, **0 that v2 catches and v3 misses**, PASS with one document of margin. Also the blind-list patch. #1183 updates the "proposed, not adopted" lines now that v3 is merged | Regression test with planted leaks (TSAI's production step) |
| D6 | Score the rollout model each N steps | Shishir Maharaj | [#1008](https://github.com/theschoolofai/era-v5-lab/pull/1008) (merged as `4e9aa524`), [#1181](https://github.com/theschoolofai/era-v5-lab/pull/1181) (merged as `972b0616`) | `rollout_scorer.py`: the Team 9 job that Team 10's `rollout_check.py` waits for. 13 tests. Matches the trainer exactly on the short run (proof above). #1181: the README links the proof and says the model's `block_size` must fit the mini-benchmark items | One run on dry run 2 weights. N set from a measured quick pass (Team 10) |
| D10 | Team 10 prompt sets and F2 check of their data | tanmays369 (design 10 moved to him on 29 Nov) | Part a: [#1148](https://github.com/theschoolofai/era-v5-lab/pull/1148) (merged as `ba63ff07`), [#1175](https://github.com/theschoolofai/era-v5-lab/pull/1175) (merged as `1228e73a`). Part b: [#1055](https://github.com/theschoolofai/era-v5-lab/pull/1055) (merged as `f1bf6331`; **its `test_heldout.py` passes 35/35**) | Part a: `results/g10_math_v3_delta.md`, the v2 to v3 delta measured on the sources of Team 10's math SFT sets. #1175 points the older delta note at #1148 and TSAI's #1151 ruling. Part b: `prompts_heldout/`, 13 instruction and 16 math prompts, only where #929 and Team 10's own sets have no coverage. Team 10 uses them in its scorer. #1148 fixes 3 of the prompts | Part a: Team 10 reruns its 19 SFT sets once, on v3.2, not v3 (TSAI on #1151 and #1173). v3.2 is [#1194](https://github.com/theschoolofai/era-v5-lab/pull/1194) (open): v3.1 plus IndicGenBench. The rerun also waits for TSAI's rule on the rerun gate (asked on #1148) |
| L7 | Peer table | Sourav Dhar | [#1131](https://github.com/theschoolofai/era-v5-lab/pull/1131) (merged as `3d3db8ff`), [#895](https://github.com/theschoolofai/era-v5-lab/pull/895) (merged, access row), [#1164](https://github.com/theschoolofai/era-v5-lab/pull/1164) (merged as `13f3bf3c`) | `peer_table/results/peer_table_v1.md`: sarvam-1, Qwen3-30B-A3B-Base, Sarvam-30B, SmolLM3-3B-Base. 3 published scores checked, all within 2 points. HellaSwag held (TSAI). #1164 ends the access row on 1 Dec, with the deletion confirmed in G9 | Our checkpoint's row (needs the step 1,221 weights) |
| L8 | Benchmark list | Rahul, with Tanmay Sharma | [#931](https://github.com/theschoolofai/era-v5-lab/pull/931) (merged), [#1144](https://github.com/theschoolofai/era-v5-lab/pull/1144) (Mahesh SV, open, approved by Rahul) | `results/lab5_benchmark_plan.md`: seven areas, each marked with what F2 covers. #1144 adds the code score protocol: evalplus 0.3.1, greedy decoding, pinned stop strings, and how to compare with a published score | TSAI's merge of #1144. Follow-up: TSAI's small points, IndicSentiment and IndicXParaphrase (now in v3) |
| L9 | Go and no-go numbers, with Team 5 | Rahul, with Team 5 | #931 (merged), [#951](https://github.com/theschoolofai/era-v5-lab/pull/951) (merged), [#1066](https://github.com/theschoolofai/era-v5-lab/pull/1066) (merged as `22687a1f`), [#1171](https://github.com/theschoolofai/era-v5-lab/pull/1171) (merged as `3aac223d`) | #951 reads Team 9's verdict as gate `team9_holds`. #1066: the Gate B rule in TSAI's words. #1171: the verdict, `results/go_no_go_holds.json` and `go_no_go_holds.md`. Gate A go: Team 9's scorer and the trainer give the same number on a CPU smoke checkpoint (bpb 4.25). It is not about the dry run 2 weights (TSAI). Watcher go: largest Tier A lag 940 s, limit 1,800 s. Gate B not measured | Team 5 reruns its checker with `--team9`. Recheck on the step 1,221 weights once shared: a miss turns Gate A into a hold |

Supporting PRs, all merged:
- [#827](https://github.com/theschoolofai/era-v5-lab/pull/827): checks a score against its run's manifest.
- [#867](https://github.com/theschoolofai/era-v5-lab/pull/867): code protocol check.
- [#854](https://github.com/theschoolofai/era-v5-lab/pull/854): canary scan of job logs.
- [#933](https://github.com/theschoolofai/era-v5-lab/pull/933): records after #867 and #869.
- [#1016](https://github.com/theschoolofai/era-v5-lab/pull/1016): the job that scores Team 10's dry run 2 checkpoints (merged as `2f943089`).
- [#851](https://github.com/theschoolofai/era-v5-lab/pull/851) and [#1182](https://github.com/theschoolofai/era-v5-lab/pull/1182): code generation on the Apple GPU, and code samples run in Docker without network (merged as `a9989ee0` and `046ec485`).

Open at 23:31: #1051, #1144, #1172, #1194. Merged on 1 Dec: #851, #909, #1017, #1131, #1136, #1148, #1164, #1171, #1175, #1181, #1182, #1183.

## Findings

| Finding | Who | Where | Status |
|---|---|---|---|
| A watcher killed with SIGKILL left its scorer running, so two scorers shared the GPU slot after a restart | Nisarg Tike | #902 | Fixed in #902, merged |
| Four scripts followed `fpset.VERSION`, so v3 would have moved the corpus F2 step to another set | Tanmay Sharma | #909, merged as `b9419514` | Fixed: `DEFAULT_VERSION` stays v2 |
| HellaSwag: wikiHow DMCA takedown, so it is not fingerprinted | Tanmay Sharma | #909, v3 `MANIFEST.json` | Skip with reason. Label-only in the card. Held in the peer table. TSAI decides public tables |
| LiveCodeBench IDs with no letter are LeetCode, not Codeforces | Rahul | #909 review comment | Open: `livecodebench_platforms.tsv` still counts them as Codeforces |
| The tokenizer's normalizer changes the bytes of as, bn and pa text, so bytes from decoded shards are wrong | Raghav Tayal | #971 | Accepted. `metric_v1` counts stored UTF-8 bytes (`n_raw_bytes`) |
| Token windows restart context in different places per tokenizer | Raghav Tayal | #971 | One frozen segmentation file for tokenizer comparisons |
| v3 flags 608 rows of Team 1's RL math pool (584 MATH test, 24 MMLU-Pro test). v2 has no MATH, so it could not see them | Team 1 (Sourav Dhar), with Team 9's v3 | `teams/01-data-a/post_training/rl_math_pool_v1_v3_drop_list.json` and `data_request_reply_v1.md` §1.2 ([#914](https://github.com/theschoolofai/era-v5-lab/pull/914), merged as `39172cfb`). Run on the v3 draft, `set_sha256` `3f14c40a…` | Fixed: the 608 rows are left out. The pool is 108,638 rows, 0 flagged on v2 and on v3 |
| v3 flags 5 corpus-v1 validation docs. All are false positives: a C loop that is also in MATH items' `[asy]` code | Nisarg Tike | G9, 1 Dec 09:18. [#1172](https://github.com/theschoolofai/era-v5-lab/pull/1172) (open) | Not changed in v3.1. Tanmay's test on 600 other maths rows: dropping `[asy]` did not remove their false positives, which come from shared maths notation (`results/math_asy_negative.md`, #1148). His proposed fix is a coverage threshold, which is TSAI's rerun-gate decision |
| IndicQA had no fingerprints, so AssameseQA rows taken from it could not be flagged | Tanmay Sharma | `fingerprints/V3_FROZEN.md` (#1148, merged as `ba63ff07`) | Fixed in v3.1: IndicQA flags 1,250 of the 1,335 AssameseQA rows that are not author-written. Checkers still default to v2 |
| 2 rows of aya `templated_telugu_news` each hold one full IndicGenBench CrossSum-IN te summary (8 words). IndicGenBench has no fingerprints | Rahul | [#1043 comment](https://github.com/theschoolofai/era-v5-lab/issues/1043#issuecomment-7319185443) | Team 10 asked to drop the 2 rows. IndicGenBench is added in v3.2 ([#1194](https://github.com/theschoolofai/era-v5-lab/pull/1194), open, Tanmay) |

## Handoffs

| To or with | What | Evidence | Status |
|---|---|---|---|
| Teams 1 and 2 | F2 fingerprints | v2 `2826a3b8…` in Data A's F2 step. v3 `db85c9a0…` from #909. v3.1 `454e129c…` from #1148 | v2 in use. v3 passes Team 1's harm check, 31 of 31 packs (#1136). Any move off v2 is for Team 1 and TSAI to decide |
| Team 10 | Code problem IDs to exclude | #909 `results/code_benchmark_ids/` (477 problems) | Same 477 as Rahul's list in lab G. Team 10 confirmed it for the rebuild in [#985](https://github.com/theschoolofai/era-v5-lab/pull/985) (merged) |
| Team 10 | Rerun of the SFT sets, held-out prompt sets | #1017, #1148, #1055, #1194 (open, v3.2) | Team 10 runs its 19 sets once, on v3.2 (TSAI, #1151). #1055 is in Team 10's scorer |
| Team 10 | Fingerprint check of the 44 sources in section 1b of Team 10's Indic inventory | [#1043 comment](https://github.com/theschoolofai/era-v5-lab/issues/1043#issuecomment-7319185443), 1 Dec 22:52 | Posted. 17 are built from plan benchmarks, and Team 10's v2 run already removed their flagged rows. Team 10 drops 2 Telugu news rows |
| Teams 10 and 12 | Mini-benchmark and its checks | #929, #984, #930, #1008 | Merged |
| Team 8 | Evaluation rows | `eval_mini_v1` rows, diagnostic tasks under `minibench/diagnostic/` (#930) | Metric names and run ID still to agree |
| Team 5 | Pass levels and the go/no-go verdict | #931, #951, #1066, #1171 | Gate B rule merged. Gate A tolerance used in all three scorer proofs. Verdict merged: Gate A go, watcher go, Gate B not measured. Team 5 reruns its checker with `--team9` |
| Team 11 | Model card, Evaluation part | [#922](https://github.com/theschoolofai/era-v5-lab/pull/922) (merged) | Team 9's text used as written |
| Team 1 | Corpus-v1 shard check (Nisarg Tike, Sourav Dhar, Sagar A Doshi), with [#755](https://github.com/theschoolofai/era-v5-lab/pull/755) (merged) | G9, 1 Dec 09:18 (Nisarg) and 00:10 (Sagar). Results file: [#1172](https://github.com/theschoolofai/era-v5-lab/pull/1172) (open) | PASS on v2: 33 shards, 40,958 docs, 37,438,072 tokens, 0 flagged, 0 canary hits. The two runs match. #1172 waits for its last fixes, then TSAI's merge |

## Waiting on others

- The step 1,221 weights of dry run 2 (TSAI). Rows O, T2, D2, D6, L7 and the #1016 job need them.
- TSAI's merges of #1144 and #1051 (both approved by Rahul), #1172 (after its last fixes) and #1194 (v3.2, after review).
- TSAI's rule on the SFT rerun gate: a coverage floor or `--min-hits 1` (asked on #1148). Team 10's rerun on v3.2 waits on it.
- Team 10 drops the 2 Telugu news rows (#1043).
- TSAI stores Team 10's RL code pool `402956d1…`. Then Team 9 runs the fingerprint check on it (issue #1043, step 3).
- Team 10's SFT and RL runs, for #1016 and row D10.
