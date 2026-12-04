# Scrub list of the public repository

**Date:** 4 Dec 2026
**Owner of this file:** Release

`public_repo.py --scrub` wrote this list from main `7b731c8d`. Run it again for the current list.

A file with a hardware name or a person's name stays out of the public repository until its owner team cleans it.
Release then takes it off `layout.json`, and the checker lets it in. A home folder name does not keep a file out.
The owner team still clears it.

How to clean a file:

- **A hardware name:** write the hardware type only, such as "a 16 GB GPU".
- **A person's name:** write the name of the team, or leave the name out.
- **A home folder name:** write a path from the repository root, or `<home>`.

The line is the first one that the checker finds, so check the whole file. Release found the names of people by hand.
Held-back files wait for TSAI's decision, not for a clean-up, so they are only counted here.

| Team folder | Hardware names | Names of people | Home folder names | Held back, TSAI decides |
|---|---:|---:|---:|---:|
| `01-data-a` | 1 | 3 | 0 | 0 |
| `02-data-b` | 6 | 12 | 0 | 0 |
| `03-tokenizer` | 4 | 3 | 0 | 0 |
| `04-ke2` | 3 | 0 | 0 | 31 |
| `05-architecture` | 4 | 0 | 0 | 19 |
| `06-performance` | 5 | 4 | 0 | 21 |
| `07-infrastructure` | 0 | 0 | 0 | 0 |
| `08-monitoring` | 6 | 6 | 0 | 0 |
| `09-evaluation` | 8 | 0 | 0 | 1 |
| `10-post-training` | 11 | 0 | 0 | 11 |
| `11-release` | 0 | 7 | 0 | 0 |
| `12-quantization` | 3 | 0 | 1 | 5 |
| **All** | 51 | 35 | 1 | 88 |

## `01-data-a`

| File | What to clean | Line |
|---|---|---:|
| `dedup/README_hash_overlap.md` | a hardware name | 50 |
| `spec_v1_1/sheets/medicine_english.md` | a person's name | by hand |
| `spec_v1_1/sheets/specv1_1.md` | a person's name | by hand |
| `spec_v1_1/sheets/specv1_1_additions.md` | a person's name | by hand |

## `02-data-b`

| File | What to clean | Line |
|---|---|---:|
| `audit/rotation_ANkumar-ai.md` | a person's name | by hand |
| `audit/rotation_ANkumar-ai.py` | a person's name | by hand |
| `audit/rotation_AjaySnl.md` | a person's name | by hand |
| `audit/rotation_abinesh1.md` | a person's name | by hand |
| `audit/rotation_rjvim.md` | a person's name | by hand |
| `audit/rotation_uz9ai.md` | a person's name | by hand |
| `audit/rotation_uz9ai.py` | a person's name | by hand |
| `audit/rotation_varshith2000.md` | a person's name | by hand |
| `audit/task0_reader_agreement.csv` | a person's name | by hand |
| `audit/task0_reader_labels.csv` | a person's name | by hand |
| `audit/task0_reader_summary.csv` | a person's name | by hand |
| `audit/test_rotation_uz9ai.py` | a person's name | by hand |
| `mix/telugu-tokenizer-experiments/README.md` | a hardware name | 5 |
| `mix/telugu-tokenizer-experiments/exp1/04_train_frozen_hybrid_100m_two_gpus.ipynb` | a hardware name | 8 |
| `mix/telugu-tokenizer-experiments/exp1/OBJECTIVE.txt` | a hardware name | 7 |
| `mix/telugu-tokenizer-experiments/exp1/frozen-vs-hybrid128.json` | a hardware name | 16 |
| `mix/telugu-tokenizer-experiments/exp2/06_train_matched_vemana.ipynb` | a hardware name | 21 |
| `mix/telugu-tokenizer-experiments/exp2/hybrid128-vs-vemana.json` | a hardware name | 15 |

## `03-tokenizer`

| File | What to clean | Line |
|---|---|---:|
| `results/chat_format_check.md` | a hardware name | 10 |
| `results/rotation_Nisarg189.json` | a person's name | by hand |
| `results/rotation_Nisarg189.md` | a person's name | by hand |
| `results/rotation_millermuttu.md` | a person's name | by hand |
| `results/speed_crosscheck.json` | a hardware name | 4 |
| `results/speed_v1.json` | a hardware name | 16 |
| `results/speed_v1.md` | a hardware name | 23 |

## `04-ke2`

| File | What to clean | Line |
|---|---|---:|
| `src/arch/screen_arch.py` | a hardware name | 19 |
| `src/build_bf16_codes.py` | a hardware name | 25 |
| `src/margins/build_min_margin.py` | a hardware name | 22 |

## `05-architecture`

| File | What to clean | Line |
|---|---|---:|
| `configs/arms/ke2_units/u49m_screen.yaml` | a hardware name | 2 |
| `configs/arms/recipe/control.yaml` | a hardware name | 5 |
| `harness/week2/MUON_IDLE_GUARD.md` | a hardware name | 29 |
| `jobs/evidence/2026-11-15-dryrun1/smoke.md` | a hardware name | 62 |

## `06-performance`

| File | What to clean | Line |
|---|---|---:|
| `correctness/rotation_SomaKorada07.py` | a person's name | by hand |
| `correctness/rotation_f20201351h-maker.py` | a person's name | by hand |
| `correctness/rotation_revantg.py` | a person's name | by hand |
| `correctness/rotation_sandeepkunkunuru.py` | a person's name | by hand |
| `correctness/test_bench.py` | a hardware name | 91 |
| `correctness/test_metrics.py` | a hardware name | 105 |
| `correctness/test_mfu_method.py` | a hardware name | 189 |
| `correctness/test_review_perfkit.py` | a hardware name | 86 |
| `correctness/test_roofline.py` | a hardware name | 86 |

## `08-monitoring`

| File | What to clean | Line |
|---|---|---:|
| `alarms/rotation_murthyap63-a11y.md` | a person's name | by hand |
| `alarms/rotation_pratik-2025.md` | a person's name | by hand |
| `alarms/rotation_pyru.md` | a person's name | by hand |
| `alarms/rotation_raghavTayal.md` | a person's name | by hand |
| `alarms/rotation_s9k96.md` | a hardware name | 30 |
| `alarms/rotation_sohamniyogi.md` | a person's name | by hand |
| `alarms/rotation_swatibansal.md` | a person's name | by hand |
| `clickhouse/check_rows.py` | a hardware name | 179 |
| `clickhouse/load_node_logs.py` | a hardware name | 455 |
| `clickhouse/tests/test_clickhouse.py` | a hardware name | 54 |
| `clickhouse/tests/test_shard_composition.py` | a hardware name | 66 |
| `grafana/test_public_dashboard.py` | a hardware name | 226 |

## `09-evaluation`

| File | What to clean | Line |
|---|---|---:|
| `decontam/README.md` | a hardware name | 355 |
| `harness/README.md` | a hardware name | 36 |
| `harness/run_all_v0.sh` | a hardware name | 2 |
| `harness_lab/README.md` | a hardware name | 75 |
| `harness_lab/logs/strip_bench.log` | a hardware name | 5 |
| `harness_lab/logs/watcher_gpu_test.log` | a hardware name | 2 |
| `harness_lab/tests/bench_strip.py` | a hardware name | 193 |
| `val_bpb/README.md` | a hardware name | 163 |

## `10-post-training`

| File | What to clean | Line |
|---|---|---:|
| `capstone/b5_tables.py` | a hardware name | 51 |
| `capstone/kaggle_e2e/push.py` | a hardware name | 1 |
| `capstone/kaggle_e2e/stage.py` | a hardware name | 50 |
| `capstone/rehearsal_20261130/collect.py` | a hardware name | 476 |
| `capstone/test_rl_job_v1.py` | a hardware name | 464 |
| `capstone/test_watcher_rows_to_report.py` | a hardware name | 105 |
| `docs/post_training_plan_v1.md` | a hardware name | 44 |
| `dt/run_ladder.py` | a hardware name | 126 |
| `rl-loop/config/dr2_matched_compare_template.yaml` | a hardware name | 11 |
| `rl-loop/test_completion_logprobs.py` | a hardware name | 189 |
| `rl/fast_rollouts_v1.md` | a hardware name | 13 |

## `11-release`

| File | What to clean | Line |
|---|---|---:|
| `model_card/rotation_Anusha-raju.md` | a person's name | by hand |
| `model_card/rotation_Hemaaaa04.md` | a person's name | by hand |
| `model_card/rotation_SreekanthZipsy.md` | a person's name | by hand |
| `model_card/rotation_adinathauti.md` | a person's name | by hand |
| `model_card/rotation_aneeshads.md` | a person's name | by hand |
| `model_card/rotation_mukund-23.md` | a person's name | by hand |
| `model_card/rotation_pyru_tokenizer.md` | a person's name | by hand |

## `12-quantization`

| File | What to clean | Line |
|---|---|---:|
| `ollama/README.md` | a hardware name | 242 |
| `quantize/parts/README.md` | a hardware name | 75 |
| `quantize/parts/results/kl_olmoe.json` | a hardware name | 2 |
| `scripts/test_chain_gpu.py` | a home folder name | 25 |
