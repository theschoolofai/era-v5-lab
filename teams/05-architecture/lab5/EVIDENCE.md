# Team 5, Lab 5: evidence list

**Owner of this list:** Stephen Raj Arokiasamy (the brief asks each team to name one person; claimed in 05 Architecture, 28 Nov).
**Due:** Wed 2 Dec 2026, 07:00 IST, with 70% by Mon 30 Nov (three-day rule).
**State as of:** Mon 30 Nov, lab main `76ae64cc`. PR heads are the commits read for this update. Updated again at the deadline.

How to read it: one row per brief item. **Evidence** names the command or the file behind each number. **Kind** says
whether the numbers are *measured* (a run or a count), *computed* (exact arithmetic from configs), *estimated* (a
formula with assumptions) or *not yet* (approach only, with the date and the commit it was checked at). An item is
done when a reviewer can reproduce it from the command, it passes its named check, and every difference from the
reference is written down (brief, "What counts as done").

The model size is not named here. A1 and B3 below are **design examples, not the production scale**; TSAI sets the
production scale, and `config_v1.yaml` stays empty until then.

Owners: keep your PR description current; this list is built from the PRs and the claims in 05 Architecture.

## Tasks (evidence: a PR with the packed format and the config)

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| Packed-row format with document mask, and how the trainer reads it; match Team 6's loader | Deepjyoti Saha | #890 (merged `bcef047a`); #1006 (merged `7ecd9ecd`) | merged | `lab5/packed_rows/` (`measure_fill.py`, `measure_attention.py`, `piece_check.py`); `tests/test_mixture_source.py`. Team 6's loader matches the format (PASS, 0 differences); Team 6's mixture loader (#991) is the trainer's batch source (#1006) | measured | |
| Fill `data.seq_len` | Revant Gupta; Deepjyoti Saha | #825 (merged `aec02c3b`); #891 (merged `0b24f3b8`) | input only | #825: 2,048 to start, 4,096 as the first extension. #891 (30 Nov): proposed, to be tested, 4,096 from the start now that packing removes the padding | measured (Kaggle T4, fp32, early screens) | stays empty until TSAI accepts a value; it does not wait on the corpus-v1 count |
| Fill the model size | Shivanshu Thapliyal | #1048 (`4d05d7e3`) | open | `docs/model_size_proposal.md`: one shape filed from `python3 teams/05-architecture/harness/sizing.py --corpus-tokens 3.61e9` (#821), d_model 4096, 24 layers, 31.84B total / 6.47B active; TSAI picks the size | computed | TSAI's decision; config v1 unchanged |
| Sequence-length strategy, and review of pre-training speed-ups (TST first) | Deepjyoti Saha | #891 (merged `0b24f3b8`) | merged | `lab5/sequence_length/` (`seq_numbers.py`, `speed_check.py`, `distant_fact.py`): rate at 2,048 1,163 to 1,279 real tokens/s on T4; a 4,096 row of dry run 2's model does not fit a 15 GB T4 in fp32 | measured (T4) | TST: costed proposal, not run before Wed |

## Design tasks from TSAI

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| 1. Study table (Qwen3/3.5, Kolibri-1, DeepSeek-V3/V4, GLM-4.5, MiniMax M2) | Tanmay Sharma | #906 (merged `8e45f2ab`) | merged | `docs/model_study_table.md`, `scripts/model_study_table.py` (counts from each `config.json`) | computed | |
| 2. Two sparse designs (30B at 8-10% active, 100B at 2-3% active) | Tanmay Sharma | #906 (merged `8e45f2ab`) | merged | `docs/model_designs_v1.md`, `scripts/model_design_search.py`. Design examples, not the production scale: A1 29.73B / 2.55B (8.6%), B3 98.38B / 4.01B (4.1%); equal to `sizing.py` to the parameter | counts computed; memory estimated (sharding formula, 20 GB activation reserve assumed) | **B3's 4.1% is outside the brief's 2-3%.** B3 does not fit 8 x 80 GB with FP32 weights and gradients (167.6 GB resident, 118.4 GB offloaded) |
| 3. Growth path from a small dense model, kill and resume at every stage | Udit Singhania | #897 (`1bf32c34`) | open | `lab5/growth/README.md` | not yet (30 Nov, `1bf32c34`) | also owns the learning-rate reset after growth (from #893) |
| 4. Router balance | Deepjyoti Saha | #892 (merged `0250c4f0`) | merged | `lab5/router_balance/`: dry run 2 report and charts; screens in `results/results.md` from `charts.py` on `jobs/evidence/2026-11-29-router-balance/` (one seed, 1234, fp32, dry run 2's model and recipe); #951's checker gives the same dry run 2 result | measured (one seed) | |
| 5. Residual stream | Shivanshu Thapliyal | #946 (`056840ef`) | open | `lab5/design_5_6/residual_stream.py`, `residual_stream_result.json`, `test_residual_stream.py`: width 64, 8 layers, seeds 1234, 1235, 1236; held-out cross-entropy on a two-token-sum task, not held-out bits per byte | measured (small, synthetic) | not at 49M-100M; not bits per byte |
| 5b. When to introduce DroPE | Shivanshu Thapliyal | #946 (`056840ef`) | plan | `lab5/design_5_6/README.md` | not yet (30 Nov, `056840ef`) | |
| 6. Architecture discovery at 49M-100M (four comparisons) | Shivanshu Thapliyal | #946 (`056840ef`) | plan | `lab5/design_5_6/README.md` | not yet (30 Nov, `056840ef`) | |
| 7. Speed profile of one step, test two fusions or overlaps | Vedang Patel | none found | claimed 28 Nov | | not yet (30 Nov, no PR; main `76ae64cc`) | |
| 7, support. Shared gradient-coverage check for speed and kernel claims | Vardhan Walavalkar | #953 (`c057a9a3`) | open | `lab5/gradient_coverage/grad_coverage.py`, `tests/test_lab5_grad_coverage.py` | code + tests | |
| 8. bf16 vs fp8 (per-tensor, block) for the expert matmuls | Anusha Umashankar (trainer side); Sourav Dhar (kernel level) | #1030 (merged `1d73f716`); #1015 (`e396bdde`, draft) | #1030 merged; #1015 draft | #1030: `lab5/precision/`: why fp8 cannot run in the current trainer, the L4 crossover and eager control, the L4 ablation running both scripts side by side, the simulated scale-granularity error. #1015: `lab5/fp8_expert_matmuls/` (`fp8_bench.py`, raw H100 log and jsonl): per-tensor, rowwise and block scaling for 8 expert shapes | measured (L4: #1030; H100: #1015, draft) | measured on the H100 (#1015, draft): bf16 was faster than every fp8 arm for 768-wide experts (the #906 design examples) up to 16,384 tokens per expert; fp8 wins only for experts at least 1,536 wide at at least 4,096 tokens per expert. The current trainer cannot use fp8 |
| Optimizer rule: Muon on every 2D matrix, AdamW on 1D, no weight decay on Muon | Udit Singhania | #913 (merged `08fc4db8`) | merged | `harness/week2/optim.py`: grouping by tensor shape | code | |
| Optimizer rule: idle experts (exact-zero gradients) | Udit Singhania; Tanmay Sharma | #919 (merged `9fc2fb0d`) fix; #875 (`59d71bea`) xfail tests | #919 merged; #875 open | `tests/test_week2_muon_idle.py`; `harness/week2/test_muon_zero_grad.py`; router tests updated after #919 (`16c5768a`) | code + tests | merge order (lead, 29 Nov): #875 not before #919. #919 is now on main, so #875's two `xfail(strict=True)` tests would pass and fail strict mode: #875 needs its markers removed before it merges |
| Optimizer rule: save and restore Muon momentum | Team 7 | #899 (merged `725fa613`), #945 (merged `d9745be9`) | merged | Team 7 `support/tests/test_ckpt.py` T32-T34 | tests | |

## Lead additions

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| 9. Scaling-law fit (3 sizes x 3 token budgets, one held back) | Shivanshu Thapliyal | #946 (`056840ef`) | plan | `lab5/design_5_6/README.md` | not yet (30 Nov, `056840ef`) | the 9 runs; Gate B and the loss gate in `lab5/go_no_go/` need the fit |
| 10. Training recipe (schedule, batch, reset after growth, spike guards, checkpoint averaging; two tests at 100M) | Deepjyoti Saha | #893 (merged `cb16a382`) | merged | `lab5/recipe_and_gates/` (`recipe_evidence.py`, `average_weights.py`): read from dry run 2 and #892's runs, no new training; split posted on #893 (LR reset: Udit, #897; gate sheet: #951; tokens/s and router thresholds: Deepjyoti, given on #893 on 30 Nov) | measured (from existing runs) | the two tests at 100M |
| 11. Context plan (which stage at which length; recalibration and/or a longer stage) | Vardhan Walavalkar | none found | claimed 28 Nov | | not yet (30 Nov, no PR; main `76ae64cc`) | split with #891 proposed by Deepjyoti |
| 12. Go / no-go gates for the main run | Stephen Raj Arokiasamy | #951 (merged `d593af8a`), #1032 (merged `ce3ef64b`); #1066 (merged `22687a1f`); #1128 (open) | merged; #1128 open | `lab5/go_no_go/check_gates.py`, `gates_v1.yaml`, 42 tests. Dry run 2: health PASS, router FAIL, five PENDING. #1032: TSAI's review points on #951 and #893's measured idle share (24%) and packed-rows check. #1066 (lead): TSAI accepted the Team 9 Gate B rule on 30 Nov. #1128: #891's same-window rule (the loss gate compares a run with the fit only at the same eval window) and the two gate values from #893 (router values confirmed; T4 rates as reference only) | measured (dry run 2) | Gate B not measured until the fit and a matched baseline exist; the token budget (corpus-v1 count times passes) and the time budget; Team 7's main-config restart test; Team 9's step-0 scores. Every other gate is still a proposal |
| 12, automation. Gates on every run report; a failed or pending gate blocks the next stage's job request | Deepjyoti Saha | #1118 (`2b2c4e9b`) | open, ready for review | `lab5/go_no_go/gate_record.py` (writes `gates.json` with the hashes of every input), `check_request.py`, `harness/run_report.py`; runs the #951 checker unchanged; 63 passed on main (go_no_go and test_run_report) | code + tests | the `Follows:` job-template line is proposed to Team 7 |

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

   On 28 Nov the two differed by 0.02B to 0.05B. #906 traced it to four causes in its script (KAS head terms, the
   norms, the router, and the vocabulary) and fixed them at `13184013`. They now agree to the parameter:
   A1 29,729,754,145 / 2,550,664,225 (8.6%), B3 98,382,319,649 / 4,010,479,649 (4.1%). These are design examples,
   not the production scale. With one shared expert (the Gate 2 setting), the active ratio rises to A1 9.3% and
   B3 4.4%. In both cases **B3 is outside the brief's 2-3% active band.**

2. **The router result on dry run 2, two ways.** `run_report.py` (#892) and `check_gates.py` (#951) on #869's
   `metrics.jsonl` agree: 8 x the even share at step 50, over the 5 x line until step 300, zero-token experts late in
   the run; 2,299 real tokens/s at 41.8% row fill.

## Corrections since the first draft

- Design task 5: the first draft gave the earlier run (width 32, 4 layers, 2 seeds). The held-out run in #946 is width
  64, 8 layers, seeds 1234 to 1236, scored as held-out cross-entropy on a two-token sum, not bits per byte.
- #875 is open, not merged. The first draft read a commit on main that mentions #875 as its merge. The merge order
  is the lead's: not #875 before #919.
- #906's counts are now exact against `sizing.py`; the "within 0.02B" note is removed.
- `data.seq_len` does not wait on the corpus-v1 count; it stays empty until TSAI accepts a value (lead, 30 Nov). The
  model size is the line that waits on the count.

## Gaps at the Mon 30 Nov check (70%)

- No PR found for design task 7 and lead addition 11.
- Design tasks 5b and 6 and lead addition 9 are plans with no run; Gate B depends on lead addition 9.
- Design task 3 (growth) has no measured result yet.
- Open PRs: #897, #946, #953, #875, #1015 (draft), #1048.
- `config_v1.yaml` stays empty: the model size waits on TSAI's pick from #1048; `data.seq_len` waits on TSAI accepting a value.
