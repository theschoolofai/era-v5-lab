# PR hygiene examples

Checked against commits on `theschoolofai/era-v5-lab` `main` from 24 Nov 2026 through 30 Nov 2026. The lines below are the committed text. Expected output is what `tools/pr_hygiene_check.py` prints for that line.

## 1. Personal path and temp path in a result JSON

- PR: [#995](https://github.com/theschoolofai/era-v5-lab/pull/995), commit `33bacff5` (30 Nov 2026)
- Category: personal path and temporary path
- Location: `teams/06-performance/results/v4_1b/pin_dense_s1234.json` line 168
- Rules: `PERSONAL_PATH`, `TEMP_PATH`

```
[FAIL] teams/06-performance/results/v4_1b/pin_dense_s1234.json:168 | PERSONAL_PATH | /home/sunil-jakkaraju/sjk/erav5/.venv-cuda/bin/python
[FAIL] teams/06-performance/results/v4_1b/pin_dense_s1234.json:168 | TEMP_PATH | /tmp/claude-1000/-home-sunil-jakkaraju-sjk-erav5/d84e1a5d-6582-496f-9c45-cc1362d9f801/scratchpad/v4pin/pin_dense_s1234.json
```

## 2. Temp path and home path in a job note

- PR: [#973](https://github.com/theschoolofai/era-v5-lab/pull/973), commit `00172bb9` (29 Nov 2026)
- Category: temporary path and personal path
- Location: `teams/01-data-a/jobs/logs/2026-11-28-corpus-v1-validation-policy/README.md` lines 14 and 17
- Rules: `TEMP_PATH`, `PERSONAL_PATH`

```
[FAIL] teams/01-data-a/jobs/logs/2026-11-28-corpus-v1-validation-policy/README.md:14 | TEMP_PATH | /tmp/pr973-integration
[FAIL] teams/01-data-a/jobs/logs/2026-11-28-corpus-v1-validation-policy/README.md:17 | PERSONAL_PATH | /home/vijay/envs/llm/bin/python
```

## 3. macOS home path in review evidence

- PR: [#996](https://github.com/theschoolofai/era-v5-lab/pull/996), commit `db0ae974` (29 Nov 2026)
- Category: personal path
- Location: `teams/06-performance/docs/g6_w5_review_evidence/proofs.json` line 214
- Rule: `PERSONAL_PATH`

```
[FAIL] teams/06-performance/docs/g6_w5_review_evidence/proofs.json:214 | PERSONAL_PATH | /Users/siva/Downloads/g6-w5-review-results/synthetic-shards
```

## Added checks, from the same week

WSL and Colab paths are personal paths. These two committed lines match.

- PR [#767](https://github.com/theschoolofai/era-v5-lab/pull/767), commit `fb46161e` (24 Nov 2026). `teams/01-data-a/spec_v1_1/results/cleaner/harm_2026_11_23/summary.json` line 8. Rule `PERSONAL_PATH`, value `/mnt/c/Users/heman/Documents/vijay/erav5-lab-other-files/packs`.
- PR [#891](https://github.com/theschoolofai/era-v5-lab/pull/891), commit `0b24f3b8` (30 Nov 2026). `teams/05-architecture/jobs/evidence/2026-11-30-seq-length-speed/colab-switch/phase1/manifest.json` line 675. Rule `PERSONAL_PATH`, value `/content/store`.

`/private/tmp`, `C:\tmp`, and the secret patterns (AWS key, private key, GitHub token, `sk-` API key, Slack token) had no match in commits from 24 Nov 2026 through 30 Nov 2026. Those rules are covered by `tests/test_pr_hygiene_check.py`. A secret finding prints the kind, for example `AWS key`, and not the secret.
