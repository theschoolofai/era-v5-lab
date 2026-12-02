#!/bin/sh
cd <repo>
R=.; PY=./work/.venv-convert/bin/python
python3 -I teams/12-quantization/scripts/stage_dryrun_inputs.py check --inputs $R/inputs --work $R/work --tokenizer $R/inputs/tokenizer.json --model $R/inputs/dryrun2-1234/model.safetensors > $R/logs/check.log 2>&1; echo $? > $R/logs/check.exit
FLAGS="--eval teams/12-quantization/prompts/eval_own_20.json --work $R/work --formats bf16,Q8_0,Q6_K,Q5_K_M,Q4_K_M --manifest teams/10-post-training/eval/effort_manifest.json --source-dir code_contests=$R/inputs/code_contests --source-dir hendrycks_math=$R/inputs/hendrycks_math"
COMMON="--qe-args --llama-bin $R/work/llama.cpp-b11669/build/bin --spec $R/inputs/dryrun2-1234/manifest.json --verify 16"
date -u +%FT%TZ > $R/logs/run1.start
/usr/bin/time -p $PY teams/12-quantization/scripts/run_flow.py --checkpoint $R/inputs/dryrun2-1234/model.safetensors --tokenizer $R/inputs/tokenizer.json $FLAGS --out $R/out/dryrun2-g12 $COMMON --drop-router-bias --drop-head-bias > $R/logs/run1.log 2>&1; echo $? > $R/logs/run1.exit; date -u +%FT%TZ > $R/logs/run1.end
if [ "$(cat $R/logs/run1.exit)" = "0" ]; then
date -u +%FT%TZ > $R/logs/run2.start
/usr/bin/time -p $PY teams/12-quantization/scripts/run_flow.py --checkpoint $R/inputs/dryrun2-1234/model.safetensors --tokenizer $R/inputs/tokenizer.json $FLAGS --out $R/out/dryrun2-g12-ernie $COMMON --target ernie4_5_moe --drop-head-bias > $R/logs/run2.log 2>&1; echo $? > $R/logs/run2.exit; date -u +%FT%TZ > $R/logs/run2.end
fi
