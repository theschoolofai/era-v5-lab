# Release check: `ship_check.py`

Recomputes each format's ship-table row from the per-item files and writes `ship_rows.json` (TSAI's follow-up on #1104).

```
python teams/12-quantization/eval_wide/ship_check.py teams/12-quantization/e2e/results/qwen2.5-coder-1.5b --out ship_rows.json   # --out keeps the committed results folder unchanged
python teams/12-quantization/eval_wide/ship_check.py teams/12-quantization/eval_wide/results/raw/llama-3.2-1b-instruct --base bf16 --out ship_rows_llama.json
python -m pytest teams/12-quantization/eval_wide/test_ship_check.py -q
```

Per format and task it uses `paired.py`'s statistics (difference, 95% interval, McNemar's exact p), reads the format's guard
record (`<format>/guard.json`, else `logs/test_llamacpp_lm_<format>.log`) and applies `../docs/bitwidth_proposal.md`:
a drop past the limit (ARC-C -2, MMLU -3, Belebele -3 per language; a drop equal to the limit passes) or a drop with
McNemar p < 0.01 fails. The guard must have run with check 4 not in warn mode, check 3 at its limit of 0.05 and no warning
raised; a guard-prompt override is labelled in the row, not excluded (it relaxes no check, #857). A check-3 miss is a `fail`
in any mode (#998). MMLU and ARC-C are required, and every gated task must be on its full split (14,042, 1,172 and 900 items).

| Verdict | Meaning |
|---|---|
| `pass` | inside every limit, no significant drop, guard passed without a relaxed check, full splits |
| `fail` | a limit or the p rule, or a guard check failed (check 3 in any mode) |
| `not-eligible` | no guard record, check 4 in warn mode, another check-3 limit or a warning raised, a required task missing, or a task not on its full split (`rule_verdict` still shows what the numbers say) |

Exit code 0 if it ran (a `fail` row is a result, not an error); 2 on a missing base, doc_ids that do not match the base,
duplicate rows, or a score that is not 0 or 1. The file records the sha256 of every per-item and guard file it read, the
rule version and the limits; `ship_rows.json` records where the results folder is relative to itself or to the repository root, never an absolute path. `../ollama/package_ollama.py` checks them on every run (`--ship-rows`; skipping needs an explicit, logged `--skip-ship-check "<reason>"`; see `../ollama/README.md`).
