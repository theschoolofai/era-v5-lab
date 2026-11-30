#!/bin/bash
# Every run behind results/: data, the untrained reference, 2 seeds x heads A and B, the two ablations (B without the
# next token; A at B's learning rate), the evals (and A with a bf16 draft matrix), the divergence checks, the data check.
# Usage: MODEL=<local dir of unsloth/Llama-3.2-1B @ 9535bd9b> TRAIN=<training parquet> HELDOUT=<held-out parquet> \
#        ./run_all.sh [WORK_DIR]          # about 2.5 hours on an Apple M6; checkpoints (about 4.5 GB) go to WORK_DIR
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?set MODEL}" "${TRAIN:?set TRAIN}" "${HELDOUT:?set HELDOUT}"
W=${1:-${TMPDIR:-/tmp}/mtp_heads_work}
PY="python mtp_heads.py"
mkdir -p "$W" results
$PY prepare --model "$MODEL" --train "$TRAIN" --heldout "$HELDOUT" --out "$W" --train-tokens 3000000 --heldout-tokens 400000
$PY data-check --train "$TRAIN" --heldout "$HELDOUT" --data "$W" --out results/data_check.json
$PY train --model "$MODEL" --data "$W" --arm A --seed 1234 --out "$W/A0.pt" --steps 0
for seed in 1234 1235; do for arm in A B; do
  $PY train --model "$MODEL" --data "$W" --arm $arm --seed $seed --out "$W/$arm-$seed.pt" --steps 700
done; done
$PY train --model "$MODEL" --data "$W" --arm Bh --seed 1234 --out "$W/Bh-1234.pt" --steps 700
$PY train --model "$MODEL" --data "$W" --arm A --seed 1234 --lr 1e-3 --out "$W/A-lr1e-3-1234.pt" --steps 700
E=(--model "$MODEL" --data "$W" --prompts 32 --new-tokens 128)
for ck in A0 A-1234 A-1235 B-1234 B-1235 Bh-1234 A-lr1e-3-1234; do
  $PY eval "${E[@]}" --ckpt "$W/$ck.pt" --out "results/$ck.eval.json"
done
$PY eval "${E[@]}" --ckpt "$W/A-1234.pt" --draft-dtype bf16 --out results/A-1234-bf16.eval.json
$PY diverge "${E[@]}" --ckpt "$W/B-1234.pt" --out results/B-1234.diverge.json
$PY diverge "${E[@]}" --ckpt "$W/B-1234.pt" --dtype fp32 --cpu --out results/B-1234-fp32-cpu.diverge.json
$PY report results/*.json
