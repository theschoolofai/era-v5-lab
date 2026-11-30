#!/usr/bin/env bash
# B5: run the shard writer (run_shards.py) twice on the same input with the same settings, compare every file, report the
# rate. Run from the era-v5-lab repository root with the venv active. Each run's logs stay in its own folder (b5_lib.sh).
#
#   RUN_DIR=out/pipeline/b5-lanes TOKENIZER=inputs/b5/tokenizer.json WORKERS=<from the sweep, default 1> \
#   caffeinate -i bash ../b5_run.sh
#
# OUT defaults to lab5-b5-b6/b5_out (kept apart from the sweep's lab5-b5-b6/b5_sweep).
#   OUT/env.txt  OUT/run1/  OUT/run2/  OUT/compare.txt  OUT/compare_fields.txt  OUT/rate.txt
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/b5_lib.sh"
OUT=${OUT:-$B5_HERE/b5_out}
WORKERS=${WORKERS:-1}
for n in run1 run2; do [ ! -e "$OUT/$n" ] || { echo "$OUT/$n already exists: use a new OUT (nothing written)"; exit 1; }; done
mkdir -p "$OUT"
write_env "$OUT/env.txt"
echo "B5: two runs, --workers $WORKERS, $CORES cores, results in $OUT"

timed_run run1 "$WORKERS"
timed_run run2 "$WORKERS"

: > "$OUT/compare.txt"
sha_diff run1 run2 "$OUT/compare.txt"
python -I "$B5_HERE/b5_tools.py" compare "$OUT/run1" "$OUT/run2" | tee "$OUT/compare_fields.txt"
python -I "$B5_HERE/b5_tools.py" report "$CORES" "$OUT/run1" "$OUT/run2" | tee "$OUT/rate.txt"
echo "results in $OUT"
