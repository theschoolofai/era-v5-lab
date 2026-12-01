# Team 5, Lab 5: evidence list

**Owner of this list:** Stephen Raj Arokiasamy (the brief asks each team to name one person; claimed in 05 Architecture, 28 Nov).
**Due:** Wed 2 Dec 2026, 07:00 IST, with 70% by Mon 30 Nov (three-day rule).
**State as of:** Tue 1 Dec, lab main `99f7b172`. PR heads are the commits read for this update. This is the final update for the deadline.

How to read it: one row per brief item. **Evidence** names the command or the file behind each number. **Kind** says
whether the numbers are *measured* (a run or a count), *computed* (exact arithmetic from configs), *estimated* (a
formula with assumptions) or *not yet* (approach only, with the date and the commit it was checked at). An item is
done when a reviewer can reproduce it from the command, it passes its named check, and every difference from the
reference is written down (brief, "What counts as done").

The model size is not named here. A1 and B3 below are **design examples, not the production scale**; TSAI sets the
production scale, and `config_v1.yaml` stays empty until then.

Rows for other owners' items use the text each owner posted on #968 on 1 Dec, checked against the PRs.

## Tasks (evidence: a PR with the packed format and the config)

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| Packed-row format with document mask, and how the trainer reads it; match Team 6's loader | Deepjyoti Saha | #890 (merged `bcef047a`); #1006 (merged `7ecd9ecd`) | merged | `lab5/packed_rows/` (`measure_fill.py`, `measure_attention.py`, `piece_check.py`); `tests/test_mixture_source.py`. Team 6's loader matches the format (PASS, 0 differences); Team 6's mixture loader (#991) is the trainer's batch source (#1006) | measured | |
| Fill `data.seq_len` | Revant Gupta; Deepjyoti Saha | #825 (merged `aec02c3b`); #891 (merged `0b24f3b8`) | input only | #825: 2,048 to start, 4,096 as the first extension. #891 (30 Nov): proposed, to be tested, 4,096 from the start now that packing removes the padding | measured (Kaggle T4, fp32, early screens) | stays empty until TSAI accepts a value; it does not wait on the corpus-v1 count |
| Fill the model size | Shivanshu Thapliyal | #1048 (`4d05d7e3`) | open | `docs/model_size_proposal.md`: one shape filed from `python3 teams/05-architecture/harness/sizing.py --corpus-tokens 3.61e9` (#821), d_model 4096, 24 layers, 31,836,934,177 total / 6,469,783,585 active (re-run for this list: equal) | computed | TSAI's decision; config v1 unchanged |
| Sequence-length strategy, and review of pre-training speed-ups (TST first) | Deepjyoti Saha | #891 (merged `0b24f3b8`) | merged | `lab5/sequence_length/` (`seq_numbers.py`, `speed_check.py`, `distant_fact.py`): rate at 2,048 1,163 to 1,279 real tokens/s on T4; a 4,096 row of dry run 2's model does not fit a 15 GB T4 in fp32 | measured (T4) | |
| TST in the paper's form, a small screen (follow-up to #891) | Deepjyoti Saha | #1089 (`92f4344b`, draft) | plan | the code and notebooks are built; the screen has not been run | not yet (1 Dec, `92f4344b`) | not run by the Lab 5 deadline |

## Design tasks from TSAI

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| 1. Study table (Qwen3/3.5, Kolibri-1, DeepSeek-V3/V4, GLM-4.5, MiniMax M2) | Tanmay Sharma | #906 (merged `8e45f2ab`) | merged | `docs/model_study_table.md`, `scripts/model_study_table.py` (counts from each `config.json`) | computed | |
| 2. Two sparse designs (30B at 8-10% active, 100B at 2-3% active) | Tanmay Sharma | #906 (merged `8e45f2ab`; `docs/model_designs_v1.md` blob `2b4c8f4b`) | merged | `docs/model_designs_v1.md`, `scripts/model_design_search.py`. Design examples, not the production scale: A1 29,729,754,145 / 2,550,664,225 (8.6%), B3 98,382,319,649 / 4,010,479,649 (4.1%); equal to `sizing.py` to the parameter | counts computed; memory estimated (sharding formula, 20 GB activation reserve assumed) | **B3's 4.1% is outside the brief's 2-3%.** B3 does not fit 8 x 80 GB with FP32 weights and gradients (167.6 GB resident, 118.4 GB offloaded) |
| 3. Growth strategy: dense to MoE, depth growth, expert growth | Udit Singhania | #897 (`ed437cc7`, evidence); #1137 (`3fc18adf`, implementation) | both open, ready for review | `lab5/growth/GROWTH_STUDY.md`, `RESULTS.md`, `DT3_DELIVERY.md`, `REVIEW_READINESS.md`; target paths and eight-GPU estimates linked from the delivery checklist. Run 2: 20 continuations over two seeds, 55,030,260 aggregate targets, models 52.63M to 92.46M; recovery: 132 checks across eight stage/seed cases with SIGKILL receipts (T4) | measured short screens and recovery checks; computed parameter counts; estimated eight-GPU memory | below TSAI's 100M-500M tokens per growth-step protocol; no decisive overall winner; routing health fails in the screens; interior-ending head repair proposed, untested; eight-GPU placement estimated, not executed |
| 4. Router balance | Deepjyoti Saha | #892 (merged `0250c4f0`); #1093 (`484ce503`, ready for review) | #892 merged; #1093 open | `lab5/router_balance/` (#892's screens); `lab5/router_adamw/README.md` and `jobs/evidence/2026-12-01-router-adamw/` (`measures.py` recomputes every number) | measured (one seed each) | proposal changed on 1 Dec to A4b+A7, replacing A4b+A7x (#1093): A4b+A7x's first run failed the router gate (over 31.25% until step 510), had 9 dead experts against 0, and held-out bpb 2.080 against A4b+A7's 2.031. A8 (router on AdamW, TSAI's ablation) is not proposed: it balances worse, although its bpb is 0.063 lower |
| 5. Residual stream | Shivanshu Thapliyal | #946 (`056840ef`) | open | `lab5/design_5_6/residual_stream.py`, `residual_stream_result.json`, `test_residual_stream.py`: width 64, 8 layers, seeds 1234, 1235, 1236; held-out cross-entropy on a two-token-sum task, not held-out bits per byte | measured (small, synthetic) | not at 49M-100M; not bits per byte |
| 5b. When to introduce DroPE | Shivanshu Thapliyal | #946 (`056840ef`) | plan | `lab5/design_5_6/README.md` | not yet (1 Dec, `056840ef`) | |
| 6. Architecture discovery at 49M-100M (four comparisons) | Shivanshu Thapliyal | #946 (`056840ef`) | plan | `lab5/design_5_6/README.md` | not yet (1 Dec, `056840ef`) | |
| 7. Speed profile of one step, test two fusions or overlaps | Vedang Patel | none found | claimed 28 Nov | | not yet (1 Dec, no PR; main `99f7b172`) | |
| 7, support. Shared gradient-coverage check for speed and kernel claims | Vardhan Walavalkar | #953 (`c057a9a3`) | open | `lab5/gradient_coverage/grad_coverage.py`, `tests/test_lab5_grad_coverage.py` | code + tests | |
| 8. bf16 vs fp8 (per-tensor, block) for the expert matmuls | Anusha Umashankar (trainer side); Sourav Dhar (kernel level) | #1030 (merged `1d73f716`); #1015 (`e396bdde`, draft) | #1030 merged; #1015 draft | #1030: `lab5/precision/`: why fp8 cannot run in the current trainer, the L4 crossover and eager control, the L4 ablation running both scripts side by side, the simulated scale-granularity error. #1015: `lab5/fp8_expert_matmuls/` (`fp8_bench.py`, raw H100 log and jsonl): per-tensor, rowwise and block scaling for 8 expert shapes | measured (L4: #1030; H100: #1015, draft) | measured on the H100 (#1015, draft): bf16 was faster than every fp8 arm for 768-wide experts (the #906 design examples) up to 16,384 tokens per expert; fp8 wins only for experts at least 1,536 wide at at least 4,096 tokens per expert. The current trainer cannot use fp8 |
| Optimizer rule: Muon on every 2D matrix, AdamW on 1D, no weight decay on Muon | Udit Singhania | #913 (merged `08fc4db8`) | merged | `harness/week2/optim.py`: grouping by tensor shape | code | |
| Optimizer rule: idle experts (exact-zero gradients) | Udit Singhania; Tanmay Sharma | #919 (merged `9fc2fb0d`) fix; #875 (merged `ddc36a66`, head `0cc600b6`) tests | merged | `tests/test_week2_muon_idle.py`; `harness/week2/test_muon_zero_grad.py`: 4 passed on main `99f7b172` (re-run for this list); router tests updated after #919 (`16c5768a`) | code + tests | |
| Optimizer rule: save and restore Muon momentum | Team 7 | #899 (merged `725fa613`), #945 (merged `d9745be9`) | merged | Team 7 `support/tests/test_ckpt.py` T32-T34 | tests | |

## Lead additions

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| 9. Scaling-law fit (3 sizes x 3 token budgets, one held back) | Shivanshu Thapliyal | #946 (`056840ef`) | plan | `lab5/design_5_6/README.md` | not yet (1 Dec, `056840ef`) | the 9 runs; Gate B and the loss gate in `lab5/go_no_go/` need the fit |
| 10. Training recipe (schedule, batch, reset after growth, spike guards, checkpoint averaging; two tests at 100M) | Deepjyoti Saha | #893 (merged `cb16a382`) | merged | `lab5/recipe_and_gates/` (`recipe_evidence.py`, `average_weights.py`): read from dry run 2 and #892's runs; split posted on #893 (LR reset: Udit, #897; gate sheet: #951; tokens/s and router values: Deepjyoti, given on #893 on 30 Nov) | measured (early screens, from existing runs) | the two tests at 100M |
| 10, contribution. Learning-rate reset and warm-up after growth | Udit Singhania | #897 (`ed437cc7`) | open | `lab5/growth/RUN3_LR_RESULTS.md`, `LR_RESET_HANDOFF.md`, `evidence/lr-length-v1/`: six matched continuations, 0%, 1% and 5% warm-up x two seeds, 16,507,212 aggregate targets | measured (early screen) | seed rankings disagree, no proven optimal warm-up; all optimizer groups were reset; to be tested to TSAI's protocol |
| 11. Context plan (which stage at which length; recalibration and/or a longer stage) | Vardhan Walavalkar | none found | claimed 28 Nov | | not yet (1 Dec, no PR; main `99f7b172`) | |
| 12. Go / no-go gates for the main run | Stephen Raj Arokiasamy | #951 (merged `d593af8a`), #1032 (merged `ce3ef64b`), #1066 (merged `22687a1f`), #1128 (merged `4ef50397`), #1132 (merged `ab26bf89`) | merged | `lab5/go_no_go/check_gates.py`, `gates_v1.yaml`. Dry run 2: health PASS, router FAIL, five PENDING. #1032: TSAI's review points on #951, the measured idle share (24%) and the packed-rows check. #1066 (lead): TSAI accepted the Team 9 Gate B rule on 30 Nov. #1128: #891's same-window rule. #1132: the router values from #893 are an early screen, and the speed reference gives its dtype and profile | measured (dry run 2) | Gate B not measured until the fit and a matched baseline exist; the token budget (corpus-v1 count times passes) and the time budget; Team 7's main-config restart test; Team 9's step-0 scores. Every gate except Gate B's rule is a proposal |
| 12, automation. Gates on every run report; a failed or pending gate blocks the next stage's job request | Deepjyoti Saha | #1118 (merged `a5da1f75`, 1 Dec) | merged | `lab5/go_no_go/gate_record.py`, `check_request.py` (a request without a `Follows:` line is refused; the check re-runs the checker instead of trusting `gates.json`); `harness/run_report.py`. `go_no_go`: 51 tests pass on main `99f7b172` (re-run for this list) | code + tests | |

## Follow-ups to TSAI's reviews

| Item | Owner | PR | State | Evidence |
|---|---|---|---|---|
| TSAI's small points on #891 and #893 (GitHub handles; attention-score tracking is a screen-only switch) | Deepjyoti Saha | #1114 (merged `d1c02c7e`) | merged | tests in the PR |
| The held-out guard covers the file the run scores (follow-up to #1006) | Deepjyoti Saha | #1116 (merged `d0d6a574`) | merged | the scored file is keyed and its sha256 required; tests |
| Head chunking with dropout and bf16; the chunk size from the memory budget (follow-up to #891) | Deepjyoti Saha | #1117 (merged `35fcaeae`) | merged | `tests/test_head_chunk.py`: chunked loss and gradients match the unchunked ones |
| The mixture loader on several processes; a 2 to 1 resume (follow-up to #1006) | Deepjyoti Saha | #1119 (merged `02907fdf`) | merged | tests |

## Tasks for every team

| Item | State | Evidence |
|---|---|---|
| Reply in the team channel within 2 hours | done | 05 Architecture, 28 Nov |
| Every number in a PR comes with a command or a file | checked per row above | |
| Name one person who owns the evidence list | done | this file |
| TSAI status: fix the stale comment in `dryrun2.yaml` | done | #871 (merged `37059c37`) |

## Checks run for this list

1. **#906's parameter counts against `harness/sizing.py`** (exact against the real model, #821), with the shapes in
   #906 and no shared expert:

   ```
   python3 -c "import sys; sys.path.insert(0, 'teams/05-architecture/harness'); import sizing as s
   for n, a in [('A1', (3072, 32, 24, 4, 768, 128, 8)), ('B3', (4096, 40, 32, 8, 768, 256, 6))]:
       c = s.count(s.spec(*a[:5], num_experts=a[5], num_shared=0, top_k=a[6]))
       print(n, c['total'], c['active'], round(c['active'] / c['total'], 3))"
   ```

   The published figures are exact to the parameter: A1 29,729,754,145 / 2,550,664,225 (8.6%), B3 98,382,319,649 /
   4,010,479,649 (4.1%). (The first version of #906 differed by 0.02B to 0.05B; #906 traced it to four omitted terms
   in its script and fixed them at `13184013`.) These are design examples, not the production scale. With one
   shared expert (the Gate 2 setting), the active ratio rises to A1 9.3% and B3 4.4%. **B3 is outside the brief's 2-3%
   active band** either way.

2. **The router result on dry run 2, two ways.** `run_report.py` (#892) and `check_gates.py` (#951) on #869's
   `metrics.jsonl` agree: 8 x the even share at step 50, over the 5 x line until step 300, zero-token experts late in
   the run; 2,299 real tokens/s at 41.8% row fill.

3. **Re-run on main `99f7b172` for this list:** `harness/week2/test_muon_zero_grad.py` 4 passed (#875 after #919);
   `lab5/go_no_go/` 51 passed (#951, #1128, #1132, #1118); #1048's shape through `sizing.py` gives the same two integers.

4. **#875 to #919, a finding-to-fix chain.** #875's tests caught a real bug (an idle expert's all-zero gradient was
   not skipped by Muon), #919 landed the guard, the two `xfail(strict=True)` markers came off in `0cc600b6`, and the
   test passes on main.

## Corrections since the first draft

- Design task 5: the first draft gave the earlier run (width 32, 4 layers, 2 seeds). The held-out run in #946 is width
  64, 8 layers, seeds 1234 to 1236, scored as held-out cross-entropy on a two-token sum, not bits per byte.
- #875: the first draft marked it merged when it was open (it read a commit that mentions #875 as its merge). It
  merged later, after #919, in the lead's order.
- #906's counts are now exact against `sizing.py`; the "within 0.02B" note is removed.
- `data.seq_len` does not wait on the corpus-v1 count; it stays empty until TSAI accepts a value (lead, 30 Nov). The
  model size is the line that waits on the count.
- The gate row said #893 "confirmed" the router values; they come from an early screen (lead, 1 Dec; fixed in #1132).
- Design task 3: the 30 Nov row said "not yet"; #897 and #1137 now carry measured screens (owner's row, 1 Dec).

## Not delivered by the deadline

- Design task 7 (speed profile) and lead addition 11 (context plan): claimed 28 Nov, no PR found on main `99f7b172`.
- Design tasks 5b and 6 and lead addition 9 (scaling-law fit): plans only; Gate B and the loss gate depend on lead addition 9.
- TST in the paper's form (#1089): built, not run.
- Open at the deadline: #897, #1137, #1093, #946, #953, #1048, #1015 (draft), #1089 (draft).
- `config_v1.yaml` stays empty: the model size waits on TSAI's pick from #1048; `data.seq_len` waits on TSAI accepting a value.
