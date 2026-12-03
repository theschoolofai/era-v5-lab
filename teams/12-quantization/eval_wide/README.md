# Release check: `ship_check.py`

Recomputes each format's ship-table row from the per-item files and writes `ship_rows.json` (TSAI's follow-up on #1104).

```
python teams/12-quantization/eval_wide/ship_check.py teams/12-quantization/e2e/results/qwen2.5-coder-1.5b --out ship_rows.json   # --out keeps the committed results folder unchanged
python teams/12-quantization/eval_wide/ship_check.py teams/12-quantization/eval_wide/results/raw/llama-3.2-1b-instruct --base bf16 --out ship_rows_llama.json
python teams/12-quantization/eval_wide/ship_check.py <results folder> --gguf-sha256-from <results folder>/chain.json    # explicit chain (a file inside the folder)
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

**The scored bytes and the model (TSAI's follow-up on #1140).** Each row has `scored_gguf` (`file`, `bytes`, `sha256`, `from`): the sha256 of
the GGUF that was scored. It is read from the e2e `chain.json` in the results folder (or `--gguf-sha256-from`, a file inside the folder; its score stages must list the very
per-item files hashed here, else exit 2) or from `run_meta.gguf_sha256` in `<format>/summary.json`; two sources that disagree are an error. `run_wide_gguf.py` itself writes only `gguf_bytes` today, so only an e2e `chain.json` gives a scored
sha256 (the `run_meta.gguf_sha256` route is planned, not built); every other run has `scored_gguf` `null`, nothing is invented. The chain's score stage must list *all* of the format's per-item files. `model_identity` (`name`, `revision`) comes from the chain and from every `run_meta`; two
models in one folder are an error, no name anywhere gives `null`. `package_ollama.py` compares both with what it packages and refuses a real release (`--card` with a finished card) that lacks them; see `../ollama/README.md`.

**Notes (no verdict changes).** A gated task of a passing row that dropped, with McNemar p < 0.05 and a 95% interval entirely below zero, gets the note
"interval excludes zero" (row `notes`; a gain gets none; every task also has `interval_excludes_zero`, true on either side of zero), printed by the script.
Two committed rows get it: Qwen2.5-Coder-1.5B Q6_K MMLU -0.34 (95% interval -0.64 to -0.05, p 0.0266) and sarvam-1 Q6_K Belebele Bengali -1.78 (-3.28 to -0.27, p 0.0293);
both still pass (TSAI on #1081; Soma Korada suggested it in the G12 chat, 1 Dec 05:35Z).

Exit code 0 if it ran (a `fail` row is a result, not an error); 2 on a missing base, doc_ids that do not match the base,
duplicate rows, or a score that is not 0 or 1. The file records the sha256 of every per-item and guard file it read, the
rule version and the limits; `ship_rows.json` records where the results folder is relative to itself or to the repository root, never an absolute path. `../ollama/package_ollama.py` checks them on every run (`--ship-rows`; skipping needs an explicit, logged `--skip-ship-check "<reason>"` and is refused on a real release; see `../ollama/README.md`). The file is schema `ship_rows/2`.
