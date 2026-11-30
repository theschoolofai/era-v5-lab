# Dry run 2 quantize, request 1 of 2: Granite export (both biases dropped)

REQUEST FOR TSAI REVIEW, in the queue form (TSAI review of #1028). No approval and no run result is claimed. Shared settings, staging, scoring and the rehearsal are in [`2026-11-27-dryrun2-quantize-eval.md`](2026-11-27-dryrun2-quantize-eval.md); this file is the request.

```text
Team:            12-quantization
Owner:           therahulbhati, s9k96
Lead approval:   SreekanthZipsy
Run ID:          g12-dryrun2-granite-20261130-01
Question:        Does the G12 flow take the dry run 2 checkpoint (KAS V2 head, loss-free router bias) to bf16, Q8_0, Q6_K, Q5_K_M and Q4_K_M GGUF files with no manual step, is the export wired exactly once the two biases Granite cannot hold are set aside, and how far does each format move from bf16 in score and on 100 fixed prompts?
Script:          teams/12-quantization/scripts/run_flow.py (it runs quantize_eval.py, then flow_fixed_prompts.py), with export_hf.py, check_gguf_logits.py, tokenizer/convert_frozen.py and Team 10's eval/effort_suite.py
Command:         python teams/12-quantization/scripts/run_flow.py --checkpoint ./inputs/dryrun2-1234/model.safetensors --tokenizer ./inputs/tokenizer.json --eval teams/12-quantization/prompts/eval_own_20.json --work ./work --out ./out/dryrun2-g12 --formats bf16,Q8_0,Q6_K,Q5_K_M,Q4_K_M --manifest teams/10-post-training/eval/effort_manifest.json --source-dir code_contests=./inputs/code_contests --source-dir hendrycks_math=./inputs/hendrycks_math --qe-args --llama-bin ./work/llama.cpp-b11669/build/bin --spec ./inputs/dryrun2-1234/manifest.json --verify 16 --drop-router-bias --drop-head-bias
Config:          none. Every setting is on the command line or is a default of the scripts.
Inputs:          the dry run 2 model at step 1,221 as model.safetensors, its manifest.json, the frozen p1536 tokenizer (sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b), the two Team 10 parquet sets (25 `code_contests` and 6 `hendrycks_math` files, as `effort_manifest.json` names them), and a prepared work folder. See "Source and staging".
Hardware:        1 GPU
Devices:         1
Max time:        45 minutes. The 29 Nov rehearsal took 13.1 min (run 1) and 11.2 min (run 2) on an 8 GB Apple M1, with export, A1 and A3 on CPU.
Precision:       bf16 baseline; Q8_0, Q6_K, Q5_K_M and Q4_K_M weights, router F32, output layer Q8_0
Measures:        Export test A1 twice: against G5's model as trained (shows how far routing moves without the router bias) and against G5 with router_bias set to zero (the wiring alone; must pass). The KAS head bias's effect on the same prompts (verify.head_bias_effect). Test A3 (llama.cpp against G5 with router_bias zeroed and the folded head without its output bias). Per format: size, bits per weight, score on 20 items, eval time, tokens per second. On the 100 prompts per format: finish reasons, tokens per second, outputs identical to bf16 and mean shared prefix with bf16, reported separately for Team 10's 55 slots and our 45 fill slots.
Expected result: A1 with router_bias zeroed PASS. A3 is reported: its 0.05 limit is not calibrated on a trained checkpoint, and on the full-shape stand-in below it was over the limit on both routes, so its top-1 count is the useful part. A1 against the trained routing FAILS by design; the size of the miss is the result. Q8_0 close to bf16 on the prompts and the score, Q6_K close, Q4_K_M further away. No score level is assumed: the model saw one English shard for 1,221 steps (TSAI's result note).
Outputs:         ./out/dryrun2-g12/{runs.csv,scores.json,manifest_<date>.json,prompts/summary.json,prompts/prompts_<format>.jsonl}, 50 MB or less (the dry run 1 smoke wrote 0.7 MB). GGUF files are deleted at the end. scores.json carries both A1 results and the statistics of the two dropped biases (export_a1, export_a1_zero_router_bias, export_router_bias, export_head_bias).
Order:           first. Start from a ./work with no *.gguf and no *-scores.json (the prompt step must find only this run's files).
Test log:        "Rehearsal of the exact commands (29 Nov)" and "Two-format check of these commands (30 Nov)" in 2026-11-27-dryrun2-quantize-eval.md
```

All commands run from the repository root (they use repo-relative paths: teams/..., ./inputs, ./work, ./out).

What stops a stuck step: every wait on llama-server is bounded (startup: 600 checks of 1 s; each request: 600 s), and llama-server exiting stops the job with a non-zero code. The export, A1, A3 and the prompt step have no limit of their own, so TSAI's Max time stops them. quantize_eval.py writes scores.json after every format, so a stopped run keeps the formats it finished.
