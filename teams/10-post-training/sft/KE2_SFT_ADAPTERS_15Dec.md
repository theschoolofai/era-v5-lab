# Post-training pick: adapters for the 8 sets without one (15 Dec 2026)

Pins: `sft_pins_15Dec.json` (Hub head of 15 Dec). Real files, first 400 rows, real dictionary 12940dda, native route, max-len 32768 (the provisional SFT profile).
Code: `convert_newsets.diff` against `sft/convert.py` (full copy `convert_sft_newsets.py`), `test_new_sets.py` (38 tests), `build_hub_tasks.py` + `test_build_hub_tasks.py` (28 tests, RL). Nothing pushed.

| Set | Pin | Result on real rows | Rule |
|---|---|---|---|
| sft-code-opencodeinstruct | 8f3ba5bafe4d | 392 kept of first 3,000 rows (13%), 80k tokens, about 205 per row | all unit tests pass and judge score 5 on all three criteria (licence table opinion) |
| sft-reasoning-openthoughts-114k | bd093c3994fd | 400 of 400, 1.98M tokens | thought and solution blocks become think and answer; R1 system prompt dropped. At max-len 4096 only 197 survive |
| sft-agentic-toucan (OSS config) | 0df3cf37f2ab | 393 of 400, 2.22M tokens, 19% trained | Hermes boilerplate replaced by the Tools turn; split steps merged; each result carries its call id; rows without a final answer skipped |
| sft-code-swe-hero-openhands | 150bc119e52c | 281 of 400, 7.08M tokens | SWE-Zero adapter; repository licence MIT, Apache-2.0, BSD-2, BSD-3 |
| sft-safety-aegis-v1 | bd96d862068e | no adapter | classifier pool: one `text` column, no turn split, annotator labels, no safe-response column; 72% of first 3,000 carry an unsafe label. Use for guard or reward, not SFT |
| rl-code-apps | 21e74ddf8de1 | train.jsonl: 5,000 problems, 3,062 call-based, 1,937 stdio, only 322 with 3 or more tests | stdio only, at least 3 tests; judge sites codechef 1,112, codeforces 477 (overlap with code_contests and benchmarks: use --exclude-urls and decontaminate) |
| rl-code-swe-rebench | 89cdfbab4ab1 | first 400: 230 candidates | swe-envs import_pool rules (before 2023, not a benchmark repo, permissive licence, tests present, no AI marker) |
| rl-code-swe-rebench-v2 | d7608f017a29 | first 400: 11 candidates (most rows are Go, Java and others; Python only) | same rules, Python rows only |

Tests were mutation-checked (call/result pairing, the OpenCodeInstruct score rule, the block-marker check, APPS call-based rule, V2 language rule, recipe leak): each mutation fails a test.
