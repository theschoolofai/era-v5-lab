# Guard logs of the sarvam-1 and Granite 3.0 3B-A800M wide passes

The logs under `sarvam-1/logs/` and `granite-3.0-3b-a800m/logs/` are the guard-test logs and session records of the wide-pass runs (#737),
committed in #1142 as they were written by the Kaggle sessions. They are not edited. This file says how to read them.

## Which log belongs to which committed rows
All times are as recorded in each session's `environment.json`.

| Model, format | Log (guard result, check 3 cache diff) | Session | GGUF bytes in the session record |
|---|---|---|---|
| sarvam-1 bf16 | `test_llamacpp_lm_bf16.log` (PASS, 0.0001) | 22 Nov 13:37 to 17:49, notebook `3a0ad2a48b0d` | 5,052,487,264 |
| sarvam-1 Q8_0 | `test_llamacpp_lm_Q8_0.log` (PASS, 0.0093) | 22 Nov 13:37 to 19:19, notebook `3a0ad2a48b0d` | 2,685,326,944 |
| sarvam-1 Q4_K_M (MMLU, ARC-C, MILU) | `test_llamacpp_lm_Q4_K_M.log` (PASS, 0.0074) | 23 Nov 02:37 to 04:32, notebook `3a0ad2a48b0d` | 1,581,512,288 |
| sarvam-1 Q4_K_M (Belebele) | `test_llamacpp_lm_Q4_K_M_run3_belebele.log` (PASS, 0.0074) | 23 Nov 05:12 to 05:59, notebook `3923b69bd917` | 1,581,512,288 |
| Granite bf16 | `test_llamacpp_lm_bf16.log` (PASS, 0.0434) | 23 Nov 06:37 to 09:47, notebook `3923b69bd917` | 6,754,445,120 |
| Granite Q8_0 | `test_llamacpp_lm_Q8_0.log` (PASS, 0.0097) | same session | 3,592,988,480 |
| Granite Q4_K_M | `test_llamacpp_lm_Q4_K_M.log` (PASS, 0.0424) | same session | 2,077,632,320 |

## Guard settings: strict mode is inferred, not recorded
The guard test can run with relaxed settings (`EVAL_GUARD_CHECK4=warn`, or a check 3 limit other than the default 0.05); see [`guard_status.py`](../../guard_status.py) (`teams/12-quantization/eval_wide/guard_status.py`),
which reads them from the `guard_overrides` of a session record. These sessions ran older notebook versions that did not record `guard_overrides`,
so no override is on file for them and [`guard_status.py`](../../guard_status.py) reads them as the defaults: check 4 as a failure and check 3 at 0.05 (strict mode).
**That is inferred from the absence of an override record, not a recorded setting.** The check 3 cache differences in the table above are all
below 0.05, which agrees with it but does not prove it.
The Granite Q5_K_M guard was run separately in check 4 warn mode (the `_check4warn` logs, which are not in this table); that is why it is outside the ship table.

## What is not here
- The 22 Nov run of sarvam-1 Q4_K_M (`summary_run1.json`: MMLU and ARC-C) has no surviving log. Its two tasks were scored again in the 23 Nov 02:37
  session (`summary_run2.json`); the committed sample files are that session's, whose log is committed.
- The Q3_K_M log of the 23 Nov 02:37 session (check 3 failed at 0.0862; no Q3_K_M result is committed) and a duplicate bf16 log from the sarvam-1 Q8_0 session
  (the same values) were not committed.
- Granite has no Q6_K: it was not scored (the guard stopped it).
