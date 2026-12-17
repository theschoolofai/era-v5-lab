#!/bin/bash
# Builds the sealed queue of ONE pack (called by make_queues.sh through xargs -P). env: PY CAPS PILOT_LEDGER ; arg: pack
# Exit 0 only when the pack has a sealed queue, its admission sidecar and its verify sample. Any other outcome exits 1 and says why (FL-002).
# An earlier queue in out/control/<pack> is NOT kept on sight: second_pack_queue.sh compares the stored request record with this request and
# refuses a changed request (RESUME_FROZEN=1 is the one deliberate way to keep a frozen queue). The old "kept" shortcut skipped that check.
set -uo pipefail
pack=${1:?pack}; d=out/control/$pack; mkdir -p "$d"
SRC=$(grep -l -m1 ",$pack," teams/02-data-b/supply/source_list_v1_files*.csv | head -1)
if [ -z "$SRC" ]; then echo "REFUSED $pack: no source list file names this pack"; exit 1; fi
build=${BUILD_SCRIPT:-teams/02-data-b/pipeline/second_pack_queue.sh}
if $PY -I teams/02-data-b/pipeline/run/make_stream_queue.py --is-stream "$pack"; then
  # IndicCorpV2 text packs: one logical stream per pack, cut into byte pieces by the join-aware converter (PT-001, PT-002)
  $PY -I teams/02-data-b/pipeline/run/make_stream_queue.py --pack "$pack" --out "$d/queue.jsonl" --caps "$CAPS" ${MATERIALIZE:+--materialize} > "$d/build.log" 2>&1
else
  env PACK=$pack QUEUE=$d/queue.jsonl LANES=$CAPS PILOT_LEDGER=$PILOT_LEDGER PY=$PY HEADROOM_GB=10 FREE_KB=${FREE_KB:-9999999999} SPLIT_BYTES=134217728 PIECE_BYTES=0 SOURCE_LIST=$SRC \
    bash "$build" > "$d/build.log" 2>&1
fi
rc=$?
if [ $rc -eq 0 ] && [ -s "$d/queue.jsonl" ] && [ -s "$d/queue.jsonl.admission.json" ] && [ -s "$d/verify_sample.json" ]; then
  echo "$pack $(wc -l < "$d/queue.jsonl" | tr -d ' ') parts"
  exit 0
fi
echo "REFUSED $pack: rc=$rc $(grep -m1 -i 'refused\|error' "$d/build.log" | cut -c1-200)"
exit 1
