#!/usr/bin/env bash
# Early screen of one arm on a Mac GPU (MPS): 300 of 1,221 steps, rows of 1024, one seed. Local use only, not proposed.
# Run it from the root of a scratch tree that has harness_loop.patch, mps_patch.diff, the looped arms and the screen
# configs applied (see ../README.md, "Reproduce the screen"):
#   bash run_screen_arm.sh <R|AR|IM> <out dir> <train.jsonl> <tokenizer.json> <byte table .npz>
# Writes <out dir>/screen_<arm>/ and <out dir>/logs/screen_<arm>*.{log,txt}. Needs macOS (caffeinate, vm_stat) and torch with MPS.
set -u
A=$1; OUT=$2; TRAIN=$3; TOK=$4; BYTES=$5
arm=$(echo "$A" | tr 'A-Z' 'a-z')
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=teams/07-infrastructure PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.9
unset PYTORCH_ENABLE_MPS_FALLBACK
RUN="$OUT/screen_$A"; LOGS="$OUT/logs"; rm -rf "$RUN"; mkdir -p "$LOGS"
(date +%s; vm_stat | grep -i "pageouts\|swapouts"; sysctl vm.swapusage; memory_pressure | tail -1) > "$LOGS/screen_${A}_swap_before.txt"
caffeinate -i -s "${PYTHON:-python}" teams/05-architecture/harness/train_week2.py \
 --config teams/05-architecture/configs/arms/screen/${arm}_s300.yaml --runtime teams/05-architecture/configs/runtime_screen300.yaml \
 --tokenizer-release frozen-p1536 --tokenizer "$TOK" --byte-table "$BYTES" \
 --train-data "$TRAIN" --heldout-data teams/05-architecture/heldout_v1/data/heldout_v1.jsonl --heldout-sources teams/05-architecture/heldout_v1/data/heldout_v1_sources.jsonl \
 --device mps --seed 1234 --out "$RUN" --smoke --smoke-steps 1221 --stop-after 300 --expert-load-every 10 --no-checkpoint > "$LOGS/screen_$A.log" 2>&1
echo "exit $?" >> "$LOGS/screen_$A.log"
(date +%s; vm_stat | grep -i "pageouts\|swapouts"; sysctl vm.swapusage; memory_pressure | tail -1) > "$LOGS/screen_${A}_swap_after.txt"
echo done > "$LOGS/screen_$A.done"
