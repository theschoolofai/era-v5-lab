#!/bin/bash
# FINISH ALL PACKS of one store (region x class). TSAI lead, 15 Dec 2026; rewritten after the 17 Dec review (FL-005, FL-006).
# The packs to finish come from the RUN MANIFEST (this region, this class), not from whatever queue files are in a folder. A pack with no queue, a queue that is not the manifest's,
# no done markers, too little scratch, a failed fetch, a failed finish or a receipt that is not s3_verified (production) is a FAILED pack and the whole run exits 1.
# Per pack: plan (done markers -> exact winning objects, scratch check) -> fetch (resumable, hashed while streaming) -> finish_pack.sh (local checks + the remote read-back) -> receipt check.
# A failed pack KEEPS its local copy, with per-object receipts, so the retry fetches only what is missing; a finished pack's copy is deleted after its receipt is saved.
# env: PY SCRIPT_COMMIT DICT_DIR ENCODER BYTE_TABLE_DIR BYTE_TABLE_SHA256 (as finish_pack.sh; the byte table pin is the workers' own, never a copy in this script)  MANIFEST MANIFEST_SHA256 (the trusted pin)  REGION (east|west)  S3_STORE (s3://<bucket>/era-v5-lab/corpus-v1/<run>/corpus/shared or .../private)
#      CONTROL (the folder where this region's control bundle was extracted: <pack>/queue.jsonl)  WORK (scratch)  RECEIPTS (kept)  FINISH_PROFILE (production default | rehearsal)
#      NO_S3_READBACK: refused in production, whatever its value; in rehearsal it must be 1/true/yes or 0/false/no
set -uo pipefail
: "${PY:?}" "${MANIFEST:?}" "${MANIFEST_SHA256:?}" "${REGION:?}" "${S3_STORE:?}" "${CONTROL:?}" "${WORK:?}" "${RECEIPTS:?}"
PROFILE=${FINISH_PROFILE:-production}
# a production finish of a MANAGED run needs the frozen fleet spec (FLEET_SPEC): every slot must have a fence record and every winner a known attempt. A controller-free run says so with UNMANAGED_RUN=1.
if [ "$PROFILE" = production ] && [ -z "${FLEET_SPEC:-}" ] && [ "${UNMANAGED_RUN:-}" != 1 ]; then echo "FINISH_REFUSED production needs FLEET_SPEC (the frozen fleet_spec.json) or UNMANAGED_RUN=1"; exit 2; fi
HERE=${HERE:-$(cd "$(dirname "$0")" && pwd)}; FINISH_PACK=${FINISH_PACK_SCRIPT:-$HERE/finish_pack.sh}
case "$PROFILE" in
  production) [ -z "${NO_S3_READBACK+x}" ] || { echo "refused: NO_S3_READBACK is set (to '$NO_S3_READBACK'): production never skips the S3 read-back" >&2; exit 2; }; READBACK=1;;
  rehearsal) case "$(printf %s "${NO_S3_READBACK:-0}" | tr 'A-Z' 'a-z')" in 1|true|yes) READBACK=0;; 0|false|no|"") READBACK=1;; *) echo "refused: NO_S3_READBACK=$NO_S3_READBACK is not a boolean" >&2; exit 2;; esac;;
  *) echo "refused: FINISH_PROFILE=$PROFILE is not production or rehearsal" >&2; exit 2;;
esac
case "$S3_STORE" in */corpus/private) CLASS=tsai-only;; */corpus/shared) CLASS=shared;; *) [ "$PROFILE" = rehearsal ] && CLASS=shared || { echo "refused: S3_STORE must end in /corpus/shared or /corpus/private" >&2; exit 2; };; esac
mkdir -p "$RECEIPTS" "$WORK"; RESULTS=$RECEIPTS/results_${REGION}_${CLASS}.tsv; : > "$RESULTS"
PACKS=$($PY -I "$HERE/run_manifest.py" packs --manifest "$MANIFEST" --trusted-sha256 "$MANIFEST_SHA256" --region "$REGION" --class "$CLASS") || { echo "refused: the run manifest is not the pinned one"; exit 2; }
ok=0; bad=0
for pack in $PACKS; do
  fail() { bad=$((bad+1)); printf '%s\tFAILED\t\t\n' "$pack" >> "$RESULTS"; echo "FINISH_FAILED $pack: $1"; }
  case "$pack" in ""|.|..|*/*) fail "the pack name is not one plain folder name: no path is built from it"; continue;; esac   # the scratch delete below builds a path from it (Team 12's review of #2389)
  q=$CONTROL/$pack/queue.jsonl
  [ -s "$q" ] || { fail "no queue in the control bundle"; continue; }
  $PY -I "$HERE/run_manifest.py" queue-ok --manifest "$MANIFEST" --pack "$pack" --queue "$q" --sample "$CONTROL/$pack/verify_sample.json" || { fail "the queue is not the manifest's queue (or the verify sample is not its sample)"; continue; }
  # a retry never redoes an accepted pack: its ACCEPTED.json must still pass check_accepted against THIS manifest (and its finish receipt must still be there)
  if prev=$($PY -I "$HERE/finish_fetch.py" check-accepted --manifest "$MANIFEST" --pack "$pack" --file "$RECEIPTS/$pack/ACCEPTED.json" $([ "$PROFILE" = rehearsal ] && echo --rehearsal) 2>/dev/null); then
    rm -rf "${WORK:?}/${pack:?}" || echo "FINISH_WARNING $pack: its scratch copy could not be removed" >&2       # killed after ACCEPTED.json and before the scratch delete below: the copy of an accepted pack is never needed again
    printf '%s\tOK\t%s\n' "$pack" "$prev" >> "$RESULTS"; ok=$((ok+1)); echo "FINISH_OK $pack (already accepted: $(echo "$prev" | cut -f1))"; continue
  fi
  L=$WORK/$pack; mkdir -p "$L"
  $PY -I "$HERE/finish_fetch.py" plan --store "$S3_STORE" --queue "$q" --local "$L" --region "$REGION" --class "$CLASS" ${FLEET_SPEC:+--fleet-spec "$FLEET_SPEC"} > "$RECEIPTS/$pack.plan.json" 2> "$RECEIPTS/$pack.log" || { fail "plan refused: $(tail -1 "$RECEIPTS/$pack.log")"; continue; }
  $PY -I "$HERE/finish_fetch.py" fetch --store "$S3_STORE" --local "$L" >> "$RECEIPTS/$pack.log" 2>&1 || { fail "fetch failed (the verified objects are kept for the retry)"; continue; }
  if PACK=$pack STORE=$L QUEUE=$q SAMPLE=$CONTROL/$pack/verify_sample.json OUTDIR=$RECEIPTS/$pack FINISH_PROFILE=$PROFILE S3_PREFIX=$([ "$READBACK" = 1 ] && echo "$S3_STORE" || echo "") bash "$FINISH_PACK" >> "$RECEIPTS/$pack.log" 2>&1 \
     && $PY -I "$HERE/finish_fetch.py" receipt --file "$RECEIPTS/$pack/finish/finish_receipt.json" $([ "$PROFILE" = rehearsal ] && echo --rehearsal) >> "$RECEIPTS/$pack.log" 2>&1; then
    # the acceptance record binds the pack to THIS manifest, queue, store and finish receipt, and keeps the committed catalog for D3: written BEFORE the scratch is deleted
    if $PY -I "$HERE/finish_fetch.py" accept --manifest "$MANIFEST" --pack "$pack" --queue "$q" --receipts "$RECEIPTS/$pack" --local "$L" --store "$S3_STORE" --region "$REGION" --class "$CLASS" $([ "$PROFILE" = rehearsal ] && echo --rehearsal) >> "$RECEIPTS/$pack.log" 2>&1; then
      rsha=$($PY -I "$HERE/run_manifest.py" digest "$RECEIPTS/$pack/ACCEPTED.json")
      comp=$($PY -I -c "import json,sys;print(json.load(open(sys.argv[1])).get('completion'))" "$RECEIPTS/$pack/ACCEPTED.json")
      printf '%s\tOK\t%s\t%s\n' "$pack" "$comp" "$rsha" >> "$RESULTS"; ok=$((ok+1)); echo "FINISH_OK $pack ($comp)"; rm -rf "$L" || echo "FINISH_WARNING $pack: its scratch copy could not be removed" >&2
    else fail "the acceptance record was refused (see $RECEIPTS/$pack.log); the local copy is kept"; fi
  else fail "finish refused or failed (see $RECEIPTS/$pack.log); the local copy is kept"; fi
done
$PY -I "$HERE/finish_fetch.py" summary --manifest "$MANIFEST" --region "$REGION" --class "$CLASS" --results "$RESULTS" --receipts "$RECEIPTS" --out "$RECEIPTS/FINISH_RESULT_${REGION}_${CLASS}.json" $([ "$PROFILE" = rehearsal ] && echo --rehearsal)
src=$?
echo "FINISH_SUMMARY ok=$ok failed=$bad profile=$PROFILE"; [ $bad = 0 ] && [ $src = 0 ]
