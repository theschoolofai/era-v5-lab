#!/bin/bash
# FINISH ALL PACKS of one store (TSAI lead, 15 Dec 2026). One pack at a time: sync that pack's done markers and out folders from S3, run finish_pack.sh with the S3 readback, delete the local copy.
# Run on a node in the store's region with local disk of at least 8 TB for code-stack-v3 (about 5.75 TB), at least 3 TB for the rest. UNTESTED against S3 until the one short test.
# env: PY, SCRIPT_COMMIT, DICT_DIR, ENCODER, BYTE_TABLE_DIR (as finish_pack.sh), S3_STORE (s3://<bucket>/era-v5-lab/corpus-v1/<run>/corpus/shared or .../private),
#      NO_S3_READBACK=1 (rehearsal only: skip the S3 readback of finish_data_a.py)
#      CONTROL (folder with PACKS.txt and <pack>/queue.jsonl, the control bundle of this region), WORK (local scratch), RECEIPTS (where receipts are kept)
set -uo pipefail
: "${S3_STORE:?}" "${CONTROL:?}" "${WORK:?}" "${RECEIPTS:?}"; mkdir -p "$RECEIPTS"; ok=0; bad=0
while read -r pack; do
  q=$CONTROL/$pack/queue.jsonl; [ -s "$q" ] || continue
  # this store holds only the packs of its class (shared or private): the queue's worker field says which
  cls=$($PY -I -c "import json,sys;print(json.loads(open(sys.argv[1]).readline()).get('worker','shared'))" "$q")
  case "$S3_STORE" in */corpus/private) [ "$cls" = tsai-only ] || continue;; *) [ "$cls" = tsai-only ] && continue;; esac
  L=$WORK/$pack; rm -rf "$L"; mkdir -p "$L"
  aws s3 sync "$S3_STORE/done" "$L/done" --exclude "*" --include "$pack--*" --only-show-errors
  aws s3 sync "$S3_STORE/out" "$L/out" --exclude "*" --include "$pack--*/*" --only-show-errors
  if PACK=$pack STORE=$L QUEUE=$q SAMPLE=$CONTROL/$pack/verify_sample.json OUTDIR=$RECEIPTS/$pack S3_PREFIX=$([ -n "${NO_S3_READBACK:-}" ] && echo "" || echo "$S3_STORE") bash "$(dirname "$0")/finish_pack.sh" > "$RECEIPTS/$pack.log" 2>&1; then
    ok=$((ok+1)); echo "FINISH_OK $pack"; else bad=$((bad+1)); echo "FINISH_FAILED $pack (see $RECEIPTS/$pack.log)"; fi
  rm -rf "$L"
done < "$CONTROL/PACKS.txt"
echo "FINISH_SUMMARY ok=$ok failed=$bad"; [ $bad = 0 ]
