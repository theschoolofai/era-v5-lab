#!/bin/bash
# Builds the sealed queue of ONE pack (called by make_queues.sh through xargs -P). env: PY CAPS PILOT_LEDGER ; arg: pack
# Exit 0 only when the pack has a sealed queue, its admission sidecar and its verify sample. Any other outcome exits 1 and says why (FL-002).
# An earlier queue in out/control/<pack> is NOT kept on sight: second_pack_queue.sh compares the stored request record with this request and
# refuses a changed request (RESUME_FROZEN=1 is the one deliberate way to keep a frozen queue). The old "kept" shortcut skipped that check.
set -uo pipefail
case "${MATERIALIZE:-}" in 1|yes|true) MATERIALIZE=1;; ""|0|no|false) MATERIALIZE=;; *) echo "refused: MATERIALIZE must be 1, yes, true, 0, no, false or empty (got '${MATERIALIZE}')" >&2; exit 2;; esac   # one convention in every script (Data A review)
pack=${1:?pack}; d=out/control/$pack; mkdir -p "$d"
# review c3c7b77c A: the pack's rows from EVERY source list (catalog.py), never the first list that mentions the pack. One list: that list. Several: a combined list and its catalog report in $d.
SRC=$($PY -I teams/02-data-b/supply/catalog.py resolve --pack "$pack" --supply teams/02-data-b/supply --workdir "$d") || { echo "REFUSED $pack: the source catalog does not give the pack a consistent file list"; exit 1; }
build=${BUILD_SCRIPT:-teams/02-data-b/pipeline/second_pack_queue.sh}
$PY -I teams/02-data-b/pipeline/run/make_stream_queue.py --is-stream "$pack" 2> "$d/classify.err"; crc=$?
if [ $crc -ne 0 ] && [ $crc -ne 3 ]; then echo "REFUSED $pack: the stream classifier failed (exit $crc: $(tail -1 "$d/classify.err" | cut -c1-160)); it is NOT treated as a non-stream pack"; exit 1; fi
if [ $crc -eq 0 ]; then
  # IndicCorpV2 text packs: one logical stream per pack, cut into byte pieces by the join-aware converter (PT-001, PT-002)
  $PY -I teams/02-data-b/pipeline/run/make_stream_queue.py --pack "$pack" --out "$d/queue.jsonl" --caps "$CAPS" ${MATERIALIZE:+--materialize} > "$d/build.log" 2>&1
else
  env PACK=$pack QUEUE=$d/queue.jsonl LANES=$CAPS PILOT_LEDGER=$PILOT_LEDGER PY=$PY HEADROOM_GB=10 FREE_KB=${FREE_KB:-} SPLIT_BYTES=134217728 PIECE_BYTES=0 SOURCE_LIST=$SRC SOURCES=${SOURCES:-teams/02-data-b/supply/source_list_v1.csv} \
    bash "$build" > "$d/build.log" 2>&1
fi
rc=$?
if [ $rc -eq 0 ] && [ -s "$d/queue.jsonl" ] && [ -s "$d/queue.jsonl.admission.json" ] && [ -s "$d/verify_sample.json" ]; then
  # a pack of thousands of parts gets a dispatch sidecar (a scheduling view over the sealed queue; the queue is untouched): workers start in different groups instead of all claiming the first part
  if [ "$(wc -l < "$d/queue.jsonl" | tr -d ' ')" -ge "${DISPATCH_MIN_PARTS:-2000}" ]; then
    $PY -I teams/02-data-b/pipeline/run/dolma_dispatch.py build --queue "$d/queue.jsonl" --pack "$pack" --out "$d/dispatch.jsonl" > /dev/null || { echo "REFUSED $pack: the dispatch sidecar could not be built"; exit 1; }
  fi
  echo "$pack $(wc -l < "$d/queue.jsonl" | tr -d ' ') parts"
  exit 0
fi
echo "REFUSED $pack: rc=$rc $(grep -m1 -i 'refused\|error' "$d/build.log" | cut -c1-200)"
exit 1
