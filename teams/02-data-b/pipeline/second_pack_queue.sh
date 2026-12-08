#!/bin/bash
# second_pack_queue.sh - the ONE command that makes a run's queue: the final bounded queue, its admission sidecar and its verify-sample plan, together (V3-PK-001).
# Run from the repository root. Steps, all or nothing (the three files are moved into place only when every step passed):
#   1. stream_v1.py make-queue   --source-list --registry --lanes [--pilot-ledger]  -> <QUEUE>.all and <QUEUE>.all.admission.json (sealed over the compiled queue)
#   2. stream_v1.py select-queue --free-kb --headroom-gb --max-parts ...            -> <QUEUE> and <QUEUE>.admission.json (a sealed subset of step 1)
#   3. verify_sample.py plan --queue <QUEUE> --out <VERIFY_SAMPLE>, then verify_sample.py check (the sample is bound to the FINAL queue)
# A re-run with the same QUEUE reuses the three files when they are all there and still match each other (same recorded identities, no new pilot reservation).
# There is no --allow-unadmitted here, and ALLOW_UNADMITTED is not read: the release path always has an admission sidecar.
# env (required): PACK  QUEUE (the final queue path)
# env (optional): PY (python3)  SOURCE_LIST (teams/02-data-b/supply/source_list_v1_files.csv)  REGISTRY (teams/02-data-b/registry/source_registry_v1.csv)
#   LANES (teams/02-data-b/supply/source_list_v1_caps_1t.csv)  SOURCES (the source list with the worker column)  ALLOCATION_CATALOG (default: the committed supply folder)
#   PILOT_LEDGER (the shared pilot ledger; needed when the pack is PILOT)  VERIFY_SAMPLE (default <QUEUE dir>/verify_sample.json)
#   FREE_KB HEADROOM_GB (default 10) MAX_PARTS MIN_BYTES PICK_SMALLEST=1  PIECE_BYTES SPLIT_BYTES
# prints on its last line:  QUEUE_ADMISSION=<digest> QUEUE=<path> VERIFY_SAMPLE=<path>      Exit 0 ok, 2 refused (nothing is left in place).
set -euo pipefail
PY=${PY:-python3}
: "${PACK:?set PACK}" "${QUEUE:?set QUEUE (the final queue path)}"
SOURCE_LIST=${SOURCE_LIST:-teams/02-data-b/supply/source_list_v1_files.csv}
REGISTRY=${REGISTRY:-teams/02-data-b/registry/source_registry_v1.csv}
LANES=${LANES:-teams/02-data-b/supply/source_list_v1_caps_1t.csv}
VERIFY_SAMPLE=${VERIFY_SAMPLE:-$(dirname "$QUEUE")/verify_sample.json}
SV="$PY -I teams/02-data-b/pipeline/stream_v1.py"
VS="$PY -I teams/01-data-a/pipeline/verify_sample.py"
refuse() { echo "REFUSED: $*" >&2; exit 2; }
[ -d teams/02-data-b/pipeline ] || refuse "not a repository root (no teams/02-data-b/pipeline)"
mkdir -p "$(dirname "$QUEUE")"
if [ -f "$QUEUE" ] && [ -f "$QUEUE.admission.json" ] && [ -f "$VERIFY_SAMPLE" ] && $VS check --sample "$VERIFY_SAMPLE" --queue "$QUEUE" >/dev/null 2>&1 \
   && $SV check-queue --queue "$QUEUE" >/dev/null 2>&1; then
  echo "reusing the queue, sidecar and sample already in place"
else
  T=$QUEUE.build.$$; rm -rf "$T"; mkdir -p "$T"; trap 'rm -rf "$T"' EXIT
  args=(make-queue --source-list "$SOURCE_LIST" --registry "$REGISTRY" --lanes "$LANES" --pack "$PACK" --out "$T/queue.jsonl.all")
  [ -n "${SOURCES:-}" ] && args+=(--sources "$SOURCES")
  [ -n "${ALLOCATION_CATALOG:-}" ] && args+=(--allocation-catalog "$ALLOCATION_CATALOG")
  [ -n "${PILOT_LEDGER:-}" ] && args+=(--pilot-ledger "$PILOT_LEDGER")
  [ -n "${PIECE_BYTES:-}" ] && args+=(--piece-bytes "$PIECE_BYTES")
  [ -n "${SPLIT_BYTES:-}" ] && args+=(--split-bytes "$SPLIT_BYTES")
  $SV "${args[@]}" || refuse "make-queue refused (see above)"
  sel=(select-queue --queue "$T/queue.jsonl.all" --out "$T/queue.jsonl" --headroom-gb "${HEADROOM_GB:-10}")
  [ -n "${FREE_KB:-}" ] && sel+=(--free-kb "$FREE_KB")
  [ -n "${MAX_PARTS:-}" ] && [ "${MAX_PARTS:-0}" != 0 ] && sel+=(--max-parts "$MAX_PARTS")
  [ -n "${MIN_BYTES:-}" ] && sel+=(--min-bytes "$MIN_BYTES")
  [ -n "${PICK_SMALLEST:-}" ] && sel+=(--pick-smallest)
  $SV "${sel[@]}" || refuse "select-queue refused (see above)"
  $VS plan --queue "$T/queue.jsonl" --out "$T/verify_sample.json" || refuse "verify_sample plan refused"
  $VS check --sample "$T/verify_sample.json" --queue "$T/queue.jsonl" || refuse "verify_sample check refused"
  # the sample records the queue's sha256 (its content), so it stays valid at the final path; all three move together
  mv -f "$T/queue.jsonl.all" "$QUEUE.all"; mv -f "$T/queue.jsonl.all.admission.json" "$QUEUE.all.admission.json"
  mv -f "$T/verify_sample.json" "$VERIFY_SAMPLE"; mv -f "$T/queue.jsonl.admission.json" "$QUEUE.admission.json"; mv -f "$T/queue.jsonl" "$QUEUE"
  trap - EXIT; rm -rf "$T"
  $VS check --sample "$VERIFY_SAMPLE" --queue "$QUEUE" >/dev/null || refuse "the sample does not match the queue in place"
fi
D=$($PY -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["digest"])' "$QUEUE.admission.json")
echo "QUEUE_ADMISSION=$D QUEUE=$QUEUE VERIFY_SAMPLE=$VERIFY_SAMPLE"
