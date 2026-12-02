# Dry run 2 quantize, request 2 of 2: ERNIE export (router bias kept)

REQUEST FOR TSAI REVIEW, in the queue form (TSAI review of #1028). No approval and no run result is claimed. Shared settings, staging, scoring and the rehearsal are in [`2026-11-27-dryrun2-quantize-eval.md`](2026-11-27-dryrun2-quantize-eval.md); this file is the request.

```text
Team:            12-quantization
Owner:           therahulbhati, s9k96
Lead approval:   SreekanthZipsy
Run ID:          g12-dryrun2-ernie-20261130-01
Question:        The same for the ERNIE 4.5 MoE export (#838: export_hf.py --target ernie4_5_moe, through quantize_eval.py --target), which keeps G5's router selection bias: does it match G5's model as trained (A1), and how far does each format move from its own bf16?
Script:          teams/12-quantization/scripts/run_flow.py (it runs quantize_eval.py, then flow_fixed_prompts.py), with export_hf.py, check_gguf_logits.py, tokenizer/convert_frozen.py and Team 10's eval/effort_suite.py
Command:         python teams/12-quantization/scripts/run_flow.py --checkpoint ./inputs/dryrun2-1234/model.safetensors --tokenizer ./inputs/tokenizer.json --eval teams/12-quantization/prompts/eval_own_20.json --work ./work --out ./out/dryrun2-g12-ernie --formats bf16,Q8_0,Q6_K,Q5_K_M,Q4_K_M --manifest teams/10-post-training/eval/effort_manifest.json --source-dir code_contests=./inputs/code_contests --source-dir hendrycks_math=./inputs/hendrycks_math --qe-args --llama-bin ./work/llama.cpp-b11669/build/bin --spec ./inputs/dryrun2-1234/manifest.json --verify 16 --target ernie4_5_moe --drop-head-bias
Config:          none. Every setting is on the command line or is a default of the scripts.
Inputs:          the dry run 2 model at step 1,221 as model.safetensors, its manifest.json, the frozen p1536 tokenizer (sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b), the two Team 10 parquet sets (25 `code_contests` and 6 `hendrycks_math` files, as `effort_manifest.json` names them), and a prepared work folder. See "Source and staging".
Hardware:        1 GPU
Devices:         1
Max time:        45 minutes. The 29 Nov rehearsal took 13.1 min (run 1) and 11.2 min (run 2) on an 8 GB Apple M1, with export, A1 and A3 on CPU.
Precision:       bf16 baseline; Q8_0, Q6_K, Q5_K_M and Q4_K_M weights, router F32, output layer Q8_0
Measures:        as run 1, with A1 once: against G5's model as trained, with the head bias left out (must pass, or the export exits 1). A3 compares llama.cpp with G5's model as trained (router bias kept, and the folded head without its output bias).
Expected result: A1 PASS. A3 is reported, as in run 1. Per format, as in run 1.
Outputs:         the files of run 1 in ./out/dryrun2-g12-ernie/, with export_target ernie4_5_moe in scores.json, export=ernie4_5_moe in the runs.csv notes, an export_router_bias action that starts with "kept", and export_a1_zero_router_bias null.
Order:           after request 1, in the same ./work. Request 1 deletes its GGUF files at the end; if it stopped early, delete ./work/*.gguf first.
Own ./work:      Request 2 stages its own ./work if it runs on another host or first: python teams/12-quantization/scripts/stage_dryrun_inputs.py all --inputs ./inputs --work ./work (llama.cpp b11669 and the converter venv into ./work, Team 10's 31 files into ./inputs; "Source and staging" in 2026-11-27-dryrun2-quantize-eval.md), then python teams/12-quantization/scripts/stage_dryrun_inputs.py check --inputs ./inputs --work ./work --tokenizer ./inputs/tokenizer.json --model ./inputs/dryrun2-1234/model.safetensors (9 of 9 in #1220's check.log); "the same ./work" in Order applies only after request 1.
Test log:        "Rehearsal of the exact commands (29 Nov)" and "Two-format check of these commands (30 Nov)" in 2026-11-27-dryrun2-quantize-eval.md
```

All commands run from the repository root (they use repo-relative paths: teams/..., ./inputs, ./work, ./out).

What stops a stuck step: every wait on llama-server is bounded (startup: 600 checks of 1 s; each request: 600 s), and llama-server exiting stops the job with a non-zero code. The export, A1, A3 and the prompt step have no limit of their own, so TSAI's Max time stops them. quantize_eval.py writes scores.json after every format, so a stopped run keeps the formats it finished.
