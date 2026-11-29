# Team 5, Lab 5: evidence list

**Owner of this list:** Stephen Raj Arokiasamy (the brief asks each team to name one person; claimed in 05 Architecture, 28 Nov).
**Due:** Wed 2 Dec 2026, 07:00 IST, with 70% by Mon 30 Nov (three-day rule).
**State as of:** Sun 29 Nov, lab main `4464cddb`. PR heads are the commits read for this update. Updated again on Mon 30 Nov and at the deadline.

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
| Packed-row format with document mask, and how the trainer reads it; match Team 6's loader | Deepjyoti Saha | #890 (`f5556bfe`) | draft | `lab5/packed_rows/` (format spec, `measure_fill.py`, `measure_attention.py`), `tests/test_packed_rows.py`; fill on all 41 sample-v0 shards | measured | Team 6 to confirm the five fields |
| Fill `data.seq_len` | Revant Gupta | #825 (merged `aec02c3b`) | input only | `docs/long_context_plan.md`, `harness/context_length_profile.py`: 2,048 to start, 4,096 as the first extension | measured (profile) | `config_v1.yaml` stays empty until TSAI accepts |
| Fill the model size | Shivanshu Thapliyal | none | waits | input: `harness/sizing.py` (#821, merged), exact against the model at T1/T2/T3 and dry run 2 | not yet (29 Nov, main `4464cddb`) | waits on the corpus-v1 token count; config v1 stays empty |
| Sequence-length strategy, and review of pre-training speed-ups (TST first) | Deepjyoti Saha | #891 (`fd5e06a7`) | draft, approach | `lab5/sequence_length/README.md` | not yet (29 Nov, `fd5e06a7`) | stage table and review; split with lead addition 11 being agreed |

## Design tasks from TSAI

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| 1. Study table (Qwen3/3.5, Kolibri-1, DeepSeek-V3/V4, GLM-4.5, MiniMax M2) | Tanmay Sharma | #906 (`13184013`) | draft | `docs/model_study_table.md`, `scripts/model_study_table.py` (counts from each `config.json`) | computed | |
| 2. Two sparse designs (30B at 8-10% active, 100B at 2-3% active) | Tanmay Sharma | #906 (`13184013`) | draft | `docs/model_designs_v1.md`, `scripts/model_design_search.py`. Design examples, not the production scale: A1 29.73B / 2.55B (8.6%), B3 98.38B / 4.01B (4.1%); equal to `sizing.py` to the parameter | counts computed; memory estimated (sharding formula, 20 GB activation reserve assumed) | **B3's 4.1% is outside the brief's 2-3%.** B3 does not fit 8 x 80 GB with FP32 weights and gradients (167.6 GB resident, 118.4 GB offloaded, #906) |
| 3. Growth path from a small dense model, kill and resume at every stage | Udit Singhania | #897 (`e7af723e`) | draft, approach | `lab5/growth/README.md`; local conversion checks reported in 05 Architecture, real-data runs pending | not yet (29 Nov, `e7af723e`) | also owns the learning-rate reset after growth (from #893) |
| 4. Router balance | Deepjyoti Saha | #892 (`bb47ae2e`) | draft | `lab5/router_balance/dryrun2_report.md` from `run_report.py` (#829) on #869; #951's checker gives the same result | measured (dry run 2) | the six test arms (GPU) |
| 5. Residual stream | Shivanshu Thapliyal | #946 (`056840ef`) | draft | `lab5/design_5_6/residual_stream.py`, `residual_stream_result.json`, `test_residual_stream.py`: width 64, 8 layers, seeds 1234, 1235, 1236; held-out cross-entropy on a two-token-sum task, not held-out bits per byte | measured (small, synthetic) | not at 49M-100M; not bits per byte |
| 5b. When to introduce DroPE | Shivanshu Thapliyal | #946 (`056840ef`) | plan | `lab5/design_5_6/README.md` | not yet (29 Nov, `056840ef`) | |
| 6. Architecture discovery at 49M-100M (four comparisons) | Shivanshu Thapliyal | #946 (`056840ef`) | plan | `lab5/design_5_6/README.md` | not yet (29 Nov, `056840ef`) | |
| 7. Speed profile of one step, test two fusions or overlaps | Vedang Patel | none found | claimed 28 Nov | baseline trace promised Mon 30 | not yet (29 Nov, no PR; main `4464cddb`) | |
| 7, support. Shared gradient-coverage check for speed and kernel claims | Vardhan Walavalkar | #953 | open | `lab5/gradient_coverage/grad_coverage.py`, `tests/test_lab5_grad_coverage.py` | code + tests | |
| 8. bf16 vs fp8 (per-tensor, block) for the expert matmuls | Sourav Dhar (kernel level); Anusha Umashankar (trainer side) | #1015; #1030 | open; separate folders, merge independently in either order | #1015: `lab5/fp8_expert_matmuls/` (`fp8_bench.py`, raw H100 log and jsonl): per-tensor, rowwise and block scaling for 8 expert shapes, both compile modes. #1030: `lab5/precision/`: why fp8 cannot run in the current trainer, the L4 crossover and eager control, the L4 ablation running both scripts side by side, the simulated scale-granularity error; cites #1015 for H100 and block scaling | measured (H100: #1015; L4: #1030) | combined answer as posted by the owners on #968: the trainer cannot use fp8 today; on the H100, fp8 wins only for experts at least 1,536 wide at at least 4,096 tokens per expert, so 768-wide experts (the #906 design examples) stay in bf16 |
| Optimizer rule: Muon on every 2D matrix, AdamW on 1D, no weight decay on Muon | Udit Singhania | #913 (merged `08fc4db8`) | merged | `harness/week2/optim.py`: grouping by tensor shape | code | |
| Optimizer rule: idle experts (exact-zero gradients) | Udit Singhania; Tanmay Sharma | #919 (`938000fb`) fix; #875 (`59d71bea`) xfail tests | both open | `tests/test_week2_muon_idle.py`; `harness/week2/test_muon_zero_grad.py` | code + tests | merge order (lead, 29 Nov): do not merge #875 before #919; the two idle tests are still written to fail, and #919 is the change that skips an exact-zero gradient. #875's author had proposed the opposite order; the strict xfail markers must be reconciled with #919 |
| Optimizer rule: save and restore Muon momentum | Team 7 | #899 (merged `725fa613`), #945 (merged `d9745be9`) | merged | Team 7 `support/tests/test_ckpt.py` T32-T34 | tests | |

## Lead additions

| Item | Owner | PR (head read) | State | Evidence | Kind | Open |
|---|---|---|---|---|---|---|
| 9. Scaling-law fit (3 sizes x 3 token budgets, one held back) | Shivanshu Thapliyal | #946 (`056840ef`) | plan | `lab5/design_5_6/README.md` | not yet (29 Nov, `056840ef`) | the 9 runs; the loss gate in #951 needs the fit |
| 10. Training recipe (schedule, batch, reset after growth, spike guards, checkpoint averaging; two tests at 100M) | Deepjyoti Saha | #893 (`6ca27dee`) | draft, approach | `lab5/recipe_and_gates/README.md`; split posted on #893 (LR reset: Udit, #897; gate sheet: #951; tokens/s and router thresholds: Deepjyoti) | not yet (29 Nov, `6ca27dee`) | the two tests and their machine |
| 11. Context plan (which stage at which length; recalibration and/or a longer stage) | Vardhan Walavalkar | none found | claimed 28 Nov | | not yet (29 Nov, no PR; main `4464cddb`) | split with #891 proposed by Deepjyoti |
| 12. Go / no-go gates for the main run | Stephen Raj Arokiasamy | #951 (merged `d593af8a`) | merged; every gate a proposal, TSAI sets the gates | `lab5/go_no_go/check_gates.py`, `gates_v1.yaml`, 31 tests. Dry run 2: health PASS, router FAIL, five PENDING | measured (dry run 2) | the fit (9), the token and time budgets (empty until posted), Team 7's main-config restart test, Team 9's step-0 scores and its #931 holds; router and tokens/s numbers from #892/#893 |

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

## Gaps for the Mon 30 Nov check (70%)

- No PR found yet for design task 7 and lead addition 11.
- Design task 8: two PRs, split by the owners (kernel level #1015, trainer side #1030), both open.
- Design tasks 5b and 6 and lead addition 9 are plans with no run.
- The GPU items (router arms, recipe tests, growth runs, architecture discovery) have no measured result yet.
- The model size and `data.seq_len` stay empty in `config_v1.yaml`, by the lead's decision, until the corpus-v1 count.
