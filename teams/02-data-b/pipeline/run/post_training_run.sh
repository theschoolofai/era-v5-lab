#!/bin/bash
# POST-TRAINING DATA RUN (run glue). Rewritten after the 17 Dec review (POST-001, POST-002, POST-005): a typed result ledger decides, not a final echo.
# env: PY  DICT_DIR ENCODER EXPECT_DICT_SHA EXPECT_ENC_SHA  PLAN (post_plan.json: the frozen selection AND the limits)  REVISIONS (pins json)  OUT (local folder)  RECORDS (record folder)
#      S3_OUT (s3://.../posttrain-v1: REQUIRED; publication is verified object by object. POST_LOCAL_ONLY=1 is a rehearsal and says so in the receipt)  LOCAL_ROOT (optional staged sources)  TEAM=teams/10-post-training/sft (repo path)
# Order: check the whole plan first (an empty, unknown, repeated, unpinned or refused set stops everything); convert each set (a failure is recorded and the others still run);
# publish each COMPLETE set (the manifest-listed parts first, the manifest last, then the pointer); reconcile; print POST_TRAINING_DONE only when every required set is complete
# and published. Exit 0 only then. Test hooks: SFT_CMD (replaces the sft_v1_records.py command), AWS_BIN.
set -uo pipefail
: "${PY:?}" "${PLAN:?}" "${REVISIONS:?}" "${OUT:?}" "${RECORDS:?}"; TEAM=${TEAM:-teams/10-post-training/sft}; AWSB=${AWS_BIN:-aws}
[ -n "${S3_OUT:-}" ] || [ "${POST_LOCAL_ONLY:-0}" = 1 ] || { echo "POST_TRAINING_REFUSED: S3_OUT is required (a local-only run is a rehearsal: POST_LOCAL_ONLY=1)"; exit 2; }
mkdir -p "$OUT" "$RECORDS"; LEDGER=$OUT/LEDGER.tsv; : > "$LEDGER"
SETS=$($PY -I "$TEAM/post_plan.py" check --plan "$PLAN" --revisions "$REVISIONS") || { echo "POST_TRAINING_REFUSED: the plan is not runnable"; exit 2; }
lim() { $PY -I "$TEAM/post_plan.py" limits --plan "$PLAN" --key "$1"; }
BUDGET=$(lim budget_gb) && GLOBAL=$(lim global_budget_gb) && HUB=$(lim max_hub_gb) && THREADS=$(lim threads) && ROLL=$(lim roll_mb) || { echo "POST_TRAINING_REFUSED: limits"; exit 2; }
echo "limits budget_gb=$BUDGET global_budget_gb=$GLOBAL max_hub_gb=$HUB threads=$THREADS roll_mb=$ROLL" | tee "$OUT/LIMITS.txt"
bad=0
while IFS= read -r set || [ -n "$set" ]; do
  [ -n "$set" ] || continue
  stage=$($PY -I -c "import json,sys;print(next(s['stage'] for s in json.load(open(sys.argv[1]))['sets'] if s['id']==sys.argv[2]))" "$PLAN" "$set")
  if [ "$stage" != sft ]; then printf '%s\t%s\tn/a\tn/a\n' "$set" "$stage" >> "$LEDGER"; continue; fi   # other stages have their own builders; reconcile below checks their declared outputs
  ${SFT_CMD:-$PY -I $TEAM/sft_v1_records.py} full --set "$set" --dictionary-dir "$DICT_DIR" --encoder "$ENCODER" --expect-dictionary-sha "$EXPECT_DICT_SHA" --expect-encoder-sha "$EXPECT_ENC_SHA" \
      --revisions-json "$REVISIONS" --out-dir "$OUT/parts" --record-dir "$RECORDS" --roll-mb "$ROLL" --budget-gb "$BUDGET" --global-budget-gb "$GLOBAL" --max-hub-gb "$HUB" --threads "$THREADS" \
      ${LOCAL_ROOT:+--local-root "$LOCAL_ROOT"} > "$OUT/$set.log" 2>&1
  crc=$?; prc=n/a
  if [ $crc -eq 0 ] && [ -n "${S3_OUT:-}" ]; then
    folder=$($PY -I -c "import json,sys;print(json.load(open(sys.argv[1]))['folder'])" "$OUT/parts/$set/CURRENT") && prc=0
    if [ "$prc" = 0 ]; then
      src=$OUT/parts/$set/$folder; dst=$S3_OUT/sft/$set/$folder
      names=$($PY -I -c "import json,sys;print(' '.join(p['name'] for p in json.load(open(sys.argv[1]))['parts']))" "$src/$set.PARTS.json") || prc=1
      # the same files a remote-only reader needs as a local one: the parts, RUN_STATUS.json, then the manifest, then (last) the pointer
      for f in $names RUN_STATUS.json $set.PARTS.json; do
        [ "$prc" = 0 ] || break
        $AWSB s3 cp "$src/$f" "$dst/$f" --only-show-errors || { prc=1; break; }
        want=$(wc -c < "$src/$f" | tr -d ' ')
        got=$($AWSB s3 ls "$dst/$f" 2>/dev/null | awk '{print $3}' | head -1)
        [ "$got" = "$want" ] || { echo "publication check failed for $f: remote size '$got', local $want"; prc=1; }
      done
      [ "$prc" = 0 ] && { $AWSB s3 cp "$OUT/parts/$set/CURRENT" "$S3_OUT/sft/$set/CURRENT" --only-show-errors || prc=1; }
    else prc=1; fi
  fi
  printf '%s\tsft\t%s\t%s\n' "$set" "$crc" "$prc" >> "$LEDGER"
  [ $crc -eq 0 ] && { [ "$prc" = n/a ] || [ "$prc" = 0 ]; } || { bad=$((bad+1)); echo "FAILED $set (convert exit $crc, publish $prc): $(tail -c 300 "$OUT/$set.log" | tr '\n' ' ')"; }
done <<< "$SETS"
$PY -I "$TEAM/post_plan.py" reconcile --plan "$PLAN" --out-dir "$OUT/parts" --rl-dir "$OUT" --out "$OUT/POST_RESULT.json" --receipt "$OUT/POST_RECEIPT.json"; rrc=$?
if [ $bad -eq 0 ] && [ $rrc -eq 0 ] && [ -s "$OUT/POST_RECEIPT.json" ]; then echo "POST_TRAINING_DONE"; exit 0; fi
echo "POST_TRAINING_INCOMPLETE failed=$bad reconcile=$rrc (see $LEDGER and $OUT/POST_RESULT.json)"; exit 1
