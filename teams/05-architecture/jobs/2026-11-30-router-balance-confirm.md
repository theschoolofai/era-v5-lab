# Router balance (design task 4): confirm the fix at full length, 2 seeds, bf16 (NOT REQUESTED)

**NOT REQUESTED (30 Nov).** TSAI's re-review of #892: a GPU request may be at most 60 minutes, with a Run ID, Devices and what stops a stuck step; each run here is about 80 minutes, and the runs are below TSAI's protocol (49M to 100M parameters, 100M to 500M tokens, 2 seeds), so they would not back the proposal. TSAI does not fund runs of this size (05 Architecture, 30 Nov). Kept as the written plan of a check at dry run 2's size; the proposal (A4b+A7x, A4b+A7 the fallback) and the proposed test to TSAI's protocol are in `lab5/router_balance/README.md`.

No lead approval and no run result is claimed. Replaces the eight-arm request `jobs/2026-11-29-router-balance.md`: the Colab and Kaggle runs since then narrowed eight arms to one candidate.

> **Final (29 Nov, late):** the last T4 run is in; A4b+A7 is the only arm that passed every balance condition (test log section 8).
```text
Team:            05-architecture
Owner:           Deepjyoti Saha (@deepjyotisaha)
Lead approval:   pending review by shivman (Shivanshu Thapliyal)
Question:        TSAI's Lab 5 design task 4: "Is balancing working?" Dry run 2 (#869) has two problems: an early collapse (busiest expert above 31.25% of a layer's choices to step 350) and late idle experts. On Colab and Kaggle T4s (fp32, one seed) A4b+A7 is the candidate fix. Does it pass at dry run 2's setup (bf16, the staged inputs) with 2 seeds, at what cost in bits per byte and speed?
Script:          teams/05-architecture/harness/train_week2.py from #892's branch, the same command as dry run 2 (jobs/2026-11-22-dryrun2.md) with --config set to the arm file and --expert-load-every 1 (TSAI's review, 30 Nov: every step through the first 400 steps shows whether A4b+A7's 30.9% at step 255 is the true peak; kept for the whole run, simpler than a second flag). All runs on one commit; the manifest records it.
Command (arm X): PYTHONPATH=teams/07-infrastructure python teams/05-architecture/harness/train_week2.py --config teams/05-architecture/configs/arms/router_balance/<arm>.yaml --runtime teams/05-architecture/configs/runtime.yaml --resolution ./inputs/resolution.yaml --tokenizer-release frozen-p1536 --tokenizer ./inputs/tokenizer_p1536.json --byte-table teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz --train-data ./inputs/train.jsonl --heldout-data ./inputs/heldout_v1.jsonl --heldout-sources ./inputs/heldout_v1_sources.jsonl --heldout-sha256 ./inputs/heldout_v1.sha256 --heldout-report ./inputs/heldout_report.json --device cuda --seed <seed> --run-id rb-<arm>-<seed> --checkpoint-store /shared/ckpt --checkpoint-interval-s 600 --checkpoint-at-start --expert-load-every 1 --out ./out/rb-<arm>-<seed>
Config:          teams/05-architecture/configs/arms/router_balance/base.yaml (A0, the control) and sample_window_bias_guard_mask.yaml (A4b+A7); optional: sample_window_bias_guard_mask_exact.yaml (A4b+A7x, Sourav Dhar's exact row mask: routers only, no threshold). All inherit configs/arms/dryrun2.yaml: dry run 2's model (8 blocks, width 512, 16 routed experts + 1 shared, top-2, KAS v2 head; 176.4M parameters), recipe, data and length.
Inputs:          the same TSAI-staged inputs as dry run 2 (./inputs/train.jsonl, heldout_v1, frozen p1536 tokenizer, raw P32 table).
Hardware:        1 GPU with native bf16, as dry run 2 (one run at a time)
Max time:        90 minutes per run (dry run 2 took 79.8 minutes for 1,221 steps); 4 runs, about 5.5 hours in all (6 runs, about 8 hours, with the optional pair)
Precision:       bf16, as dry run 2
Measures:        expert_load every step; val/bpb and per-slice bpb at the runtime's eval steps; loss, gradient norm, perf/step_ms, real tokens/s; gpu_peak_gb; wall time and time outside training steps (run_report.py)
Expected result: no outcome is assumed. A run that stops early is INCOMPLETE_NOT_A_RESULT; a NaN or inf voids the run.
Outputs:         per run, in ./out/rb-<arm>-<seed>/: metrics.jsonl, manifest.json, summary.json (about 5 MB per run with load every step; 50 MB or less in total). Checkpoints go to the store as in dry run 2, only to resume a run that stops.
Test log:        teams/05-architecture/jobs/evidence/2026-11-29-router-balance/test-log.md (sections 3, 6 and 7: the same script and arms on Colab and Kaggle T4s)
```

## Runs, in order

| # | Arm | Seed | Why |
|---|---|---|---|
| 1 | A0 `base` | 1234 | The control on today's commit (main has changed since dry run 2) |
| 2 | A4b+A7 `sample_window_bias_guard_mask` | 1234 | The candidate |
| 3 | A0 `base` | 1235 | Second seed: the seed spread for the pass rule |
| 4 | A4b+A7 | 1235 | Second seed for the candidate |

| 5, 6 (optional) | A4b+A7x `sample_window_bias_guard_mask_exact` | 1234, 1235 | Whether the exact mask (no threshold; the cost of #919's guard, where A7 is about 19% slower per Muon step and runs out of memory at A1's size on an L4) does as well as A7. Not yet trained; evidence in `jobs/evidence/2026-11-29-router-balance/a7x/` |

If only two runs fit, runs 1 and 2 answer the question at one seed.

## What the T4 runs already show (one seed, fp32)

| Arm | Highest busiest share from step 25 | Idle experts from step 300 (50+ steps at zero) | Held-out bpb, step 1,221 |
|---|---|---|---|
| A0 (control) | 50.0% (above the line to step 385) | layer 7, expert 10: from step 945 to the end | 2.032 |
| A4b (to step 800) | **30.9%** (never above the line) | none | (2.187 at step 600; A0 2.297) |
| A7 | 50.0% (to step 280) | layer 8, expert 3: 125 steps, then back in use | **1.959** |
| A6 (#919's guard) | 50.0% (to step 305) | three: 290, 125 and 245 steps; one back only at step 1,220 | 2.010 |
| **A4b+A7** | **30.9%** (never above the line) | **none** | 2.031 (2.194 at step 600; A0 2.297) |

Charts and every number: `lab5/router_balance/README.md` (generated by `lab5/router_balance/charts.py` from the committed metrics).

## How the result will be read

The arm passes if, in every layer and at both seeds: the busiest expert stays under 31.25% at every logged step from step 25; no expert stays at zero for 50+ steps in a row to the end of the run; held-out bits per byte at the end are no worse than A0 by more than the seed spread; real tokens per second are within 5% of A0. The optional A4b+A7x pair is read the same way; if it matches A4b+A7, A7x is the version for the main run. A pass makes A4b+A7 the recommendation for the main run (and the sampling window the setting after growth, design task 3); a fail is reported with the condition and by how much.

## TSAI's rules

As in the eight-arm request (`jobs/2026-11-29-router-balance.md`, "TSAI's rules, item by item"), with two changes: **2 seeds** for the control and the candidate (the rule is now met in full), and **4 runs, about 5.5 GPU hours** instead of 11 runs and about 15. The two stated deviations stand: dry run 2's model (176.4M parameters, above the 49M to 100M range, because the question is about dry run 2's router) and dry run 2's length (about 8.4M real tokens, where both problems happen). The length is below the 100M to 500M of TSAI's protocol, as for #893; a longer run can follow if TSAI wants it.
