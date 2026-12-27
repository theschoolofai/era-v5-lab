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
mkdir -p "$OUT" "$RECORDS"; LEDGER=$OUT/LEDGER.tsv; : > "$LEDGER"; PUB=$OUT/PUBLISHED.tsv; : > "$PUB"
rm -f "$OUT/POST_RECEIPT.json" "$OUT/POST_RECEIPT.provisional.json" "$OUT/POST_RECEIPT.rehearsal.json"   # a failed rerun leaves no earlier success behind
if [ "${POST_LOCAL_ONLY:-0}" != 1 ]; then
  "$PY" -I -c 'import sys,json
p=json.load(open(sys.argv[1]))
if p.get("production_ready") is not True or p.get("production_blockers"):
    sys.exit("POST_TRAINING_REFUSED: the plan does not declare production_ready=true with zero blockers")' "$PLAN" || exit 2
fi
SETS=$($PY -I "$TEAM/post_plan.py" check --plan "$PLAN" --revisions "$REVISIONS") || { echo "POST_TRAINING_REFUSED: the plan is not runnable"; exit 2; }
lim() { $PY -I "$TEAM/post_plan.py" limits --plan "$PLAN" --key "$1"; }
BUDGET=$(lim budget_gb) && GLOBAL=$(lim global_budget_gb) && HUB=$(lim max_hub_gb) && THREADS=$(lim threads) && ROLL=$(lim roll_mb) || { echo "POST_TRAINING_REFUSED: limits"; exit 2; }
echo "limits budget_gb=$BUDGET global_budget_gb=$GLOBAL max_hub_gb=$HUB threads=$THREADS roll_mb=$ROLL" | tee "$OUT/LIMITS.txt"
bad=0
# OCR-2 rows take their withheld questions from a lookup built by ocr2_questions.py: a plan with that set needs the lookup as a file pinned by sha256 (OCR2_QUESTIONS,
# OCR2_QUESTIONS_SHA256), checked here, before the first set; convert.py reads it as G10_OCR2_QUESTIONS
if printf '%s\n' "$SETS" | grep -qx 'sft-code-opencodereasoning-2'; then
  [ -n "${OCR2_QUESTIONS:-}" ] && [ -n "${OCR2_QUESTIONS_SHA256:-}" ] || { echo "POST_TRAINING_REFUSED: the plan has sft-code-opencodereasoning-2: give its question lookup as OCR2_QUESTIONS (a file) and OCR2_QUESTIONS_SHA256"; exit 2; }
  got=$($PY -I -c 'import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],"rb") as f:
    for b in iter(lambda: f.read(1<<22), b""): h.update(b)
print(h.hexdigest())' "$OCR2_QUESTIONS") && [ "$got" = "$OCR2_QUESTIONS_SHA256" ] || { echo "POST_TRAINING_REFUSED: OCR2_QUESTIONS does not hash to OCR2_QUESTIONS_SHA256"; exit 2; }
  export G10_OCR2_QUESTIONS=$OCR2_QUESTIONS
fi
while IFS= read -r set || [ -n "$set" ]; do
  [ -n "$set" ] || continue
  stage=$($PY -I -c "import json,sys;print(next(s['stage'] for s in json.load(open(sys.argv[1]))['sets'] if s['id']==sys.argv[2]))" "$PLAN" "$set")
  if [ "$stage" != sft ]; then
    # other stages have their own builders; their declared output must exist, and (production) it is published and read back like an SFT set
    prc=n/a
    if [ -n "${S3_OUT:-}" ] && [ "${POST_LOCAL_ONLY:-0}" != 1 ] && [ "$stage" != d3 ]; then
      outp=$($PY -I -c "import json,sys;print(next(s.get('output','') for s in json.load(open(sys.argv[1]))['sets'] if s['id']==sys.argv[2]))" "$PLAN" "$set"); prc=1
      # the artifact is validated BEFORE anything is published; its referenced payloads are published FIRST and the artifact itself LAST; the whole set is then re-opened from the remote alone
      if [ -n "$outp" ] && [ -s "$OUT/$outp" ] && $PY -I "$TEAM/post_plan.py" reconcile --plan "$PLAN" --out-dir "$OUT/parts" --rl-dir "$OUT" --only "$set" > "$OUT/$set.validate.log" 2>&1; then
        names=$($PY -I "$TEAM/post_plan.py" files --plan "$PLAN" --rl-dir "$OUT" --set "$set") && prc=0 || prc=1
        adir=$(dirname "$OUT/$outp"); rdst=$S3_OUT/$stage/$set; rb=$(mktemp -d)
        for f in $names; do
          [ "$prc" = 0 ] || break
          $AWSB s3 cp "$adir/$f" "$rdst/$f" --only-show-errors || { prc=1; break; }
        done
        for f in $names; do      # clean-directory read-back: every file by CONTENT, into a folder that holds nothing else
          [ "$prc" = 0 ] || break
          mkdir -p "$rb/$(dirname "$outp")"; $AWSB s3 cp "$rdst/$f" "$rb/$(dirname "$outp")/$f" --only-show-errors && cmp -s "$adir/$f" "$rb/$(dirname "$outp")/$f" || { echo "readback differs for $rdst/$f"; prc=1; }
        done
        # the same validator, run on the REMOTE copy alone: the dataset must be reconstructable from where it was published
        if [ "$prc" = 0 ]; then
          $PY -I "$TEAM/post_plan.py" reconcile --plan "$PLAN" --out-dir "$rb/parts" --rl-dir "$rb" --only "$set" > "$OUT/$set.remote.log" 2>&1 || { echo "the published copy of $set does not validate on its own"; prc=1; }
        fi
        [ "$prc" = 0 ] && printf '%s\t%s\t1\n' "$set" "$rdst" >> "$PUB"
        rm -rf "$rb"
      fi
      [ "$prc" = 0 ] || { bad=$((bad+1)); echo "FAILED $set (stage $stage: the artifact is absent or its publication did not read back)"; }
    fi
    printf '%s\t%s\tn/a\t%s\n' "$set" "$stage" "$prc" >> "$LEDGER"; continue
  fi
  ${SFT_CMD:-$PY -I $TEAM/sft_v1_records.py} full --set "$set" --dictionary-dir "$DICT_DIR" --encoder "$ENCODER" --expect-dictionary-sha "$EXPECT_DICT_SHA" --expect-encoder-sha "$EXPECT_ENC_SHA" \
      --revisions-json "$REVISIONS" --out-dir "$OUT/parts" --record-dir "$RECORDS" --roll-mb "$ROLL" --budget-gb "$BUDGET" --global-budget-gb "$GLOBAL" --max-hub-gb "$HUB" --threads "$THREADS" \
      ${LOCAL_ROOT:+--local-root "$LOCAL_ROOT"} > "$OUT/$set.log" 2>&1
  crc=$?; prc=n/a
  if [ $crc -eq 0 ] && [ -n "${S3_OUT:-}" ] && [ "${POST_LOCAL_ONLY:-0}" != 1 ]; then
    folder=$($PY -I -c "import json,sys;print(json.load(open(sys.argv[1]))['folder'])" "$OUT/parts/$set/CURRENT") && prc=0
    if [ "$prc" = 0 ]; then
      src=$OUT/parts/$set/$folder; dst=$S3_OUT/sft/$set/$folder
      names=$($PY -I -c "import json,sys;print(' '.join(p['name'] for p in json.load(open(sys.argv[1]))['parts']))" "$src/$set.PARTS.json") || prc=1
      # the same files a remote-only reader needs as a local one: the parts, RUN_STATUS.json, then the manifest, then (last) the pointer
      for f in $names RUN_STATUS.json $set.PARTS.json; do
        [ "$prc" = 0 ] || break
        $AWSB s3 cp "$src/$f" "$dst/$f" --only-show-errors || { prc=1; break; }
        checkfile=$(mktemp) || { prc=1; break; }
        if ! "$AWSB" s3 cp "$dst/$f" "$checkfile" --only-show-errors || ! cmp -s "$src/$f" "$checkfile"; then
          rm -f "$checkfile"
          echo "remote content differs for $f"
          prc=1
          break
        fi
        rm -f "$checkfile"
        want=$(wc -c < "$src/$f" | tr -d ' ')
        got=$($AWSB s3 ls "$dst/$f" 2>/dev/null | awk '{print $3}' | head -1)
        [ "$got" = "$want" ] || { echo "publication check failed for $f: remote size '$got', local $want"; prc=1; }
      done
      if [ "$prc" = 0 ]; then
        $AWSB s3 cp "$OUT/parts/$set/CURRENT" "$S3_OUT/sft/$set/CURRENT" --only-show-errors || prc=1
        # read back: the small files by CONTENT (CURRENT, the manifest, RUN_STATUS), the parts were checked by size above
        rb=$(mktemp -d)
        for pair in "$OUT/parts/$set/CURRENT:$S3_OUT/sft/$set/CURRENT" "$src/$set.PARTS.json:$dst/$set.PARTS.json" "$src/RUN_STATUS.json:$dst/RUN_STATUS.json"; do
          [ "$prc" = 0 ] || break
          $AWSB s3 cp "${pair#*:}" "$rb/x" --only-show-errors && cmp -s "${pair%%:*}" "$rb/x" || { echo "readback differs for ${pair#*:}"; prc=1; }
        done
        rm -rf "$rb"
        [ "$prc" = 0 ] && printf '%s\t%s\t1\n' "$set" "$dst" >> "$PUB"
      fi
    else prc=1; fi
  fi
  printf '%s\tsft\t%s\t%s\n' "$set" "$crc" "$prc" >> "$LEDGER"
  [ $crc -eq 0 ] && { [ "$prc" = n/a ] || [ "$prc" = 0 ]; } || { bad=$((bad+1)); echo "FAILED $set (convert exit $crc, publish $prc): $(tail -c 300 "$OUT/$set.log" | tr '\n' ' ')"; }
done <<< "$SETS"
MODE=production; [ -n "${S3_OUT:-}" ] && [ "${POST_LOCAL_ONLY:-0}" != 1 ] || MODE=rehearsal
$PY -I "$TEAM/post_plan.py" reconcile --plan "$PLAN" --out-dir "$OUT/parts" --rl-dir "$OUT" --out "$OUT/POST_RESULT.json" --receipt "$OUT/POST_RECEIPT.provisional.json" --mode "$MODE" --publication "$PUB"; rrc=$?
# the provisional file becomes THE receipt only when every set converted, every SFT set was published and read back, and the plan reconciled; a rehearsal never becomes one
if [ $bad -eq 0 ] && [ $rrc -eq 0 ] && [ -s "$OUT/POST_RECEIPT.provisional.json" ]; then
  if [ "$MODE" = production ]; then mv "$OUT/POST_RECEIPT.provisional.json" "$OUT/POST_RECEIPT.json"; else mv "$OUT/POST_RECEIPT.provisional.json" "$OUT/POST_RECEIPT.rehearsal.json"; fi || exit 1
  echo "POST_TRAINING_DONE ($MODE)"; exit 0
fi
echo "POST_TRAINING_INCOMPLETE failed=$bad reconcile=$rrc (see $LEDGER and $OUT/POST_RESULT.json)"; exit 1
