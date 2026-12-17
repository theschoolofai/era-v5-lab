#!/bin/bash
# builds the sealed queue of ONE pack (called by make_queues.sh through xargs -P). env: PY CAPS PILOT_LEDGER ; arg: pack
set -uo pipefail
pack=$1; d=out/control/$pack; mkdir -p "$d"
[ -s "$d/queue.jsonl" ] && [ -s "$d/queue.jsonl.admission.json" ] && { echo "$pack kept"; exit 0; }
SRC=$(grep -l -m1 ",$pack," teams/02-data-b/supply/source_list_v1_files*.csv | head -1)
env PACK=$pack QUEUE=$d/queue.jsonl LANES=$CAPS PILOT_LEDGER=$PILOT_LEDGER PY=$PY HEADROOM_GB=10 FREE_KB=${FREE_KB:-9999999999} SPLIT_BYTES=134217728 PIECE_BYTES=0 SOURCE_LIST=$SRC \
  bash teams/02-data-b/pipeline/second_pack_queue.sh > $d/build.log 2>&1
if [ -s "$d/queue.jsonl" ] && [ -s "$d/queue.jsonl.admission.json" ]; then echo "$pack $(wc -l < $d/queue.jsonl) parts"; else echo "REFUSED $pack: $(grep -m1 -i refused $d/build.log | cut -c1-200)"; fi
