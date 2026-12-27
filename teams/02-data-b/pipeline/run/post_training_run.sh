#!/bin/bash
# POST-TRAINING DATA RUN (run glue). Rewritten after the 17 Dec review (POST-001, POST-002, POST-005): a typed result ledger decides, not a final echo.
# env: PY  DICT_DIR ENCODER EXPECT_DICT_SHA EXPECT_ENC_SHA  PLAN (post_plan.json: the frozen selection AND the limits)  REVISIONS (pins json)  OUT (local folder)  RECORDS (record folder)
#      S3_OUT (s3://.../posttrain-v1: REQUIRED; publication is verified object by object. POST_LOCAL_ONLY=1 is a rehearsal and says so in the receipt)  LOCAL_ROOT (optional staged sources)  TEAM=teams/10-post-training/sft (repo path)
# Order: check the whole plan first (an empty, unknown, repeated, unpinned or refused set stops everything); convert each set (a failure is recorded and the others still run);
# publish each COMPLETE set (the manifest-listed parts first, the manifest last, then the pointer); reconcile; print POST_TRAINING_DONE only when every required set is complete
# and published. Exit 0 only then. Test hooks: SFT_CMD (replaces the sft_v1_records.py command), AWS_BIN.
set -uo pipefail
# every attempted run, also one that is refused below (a variable that is not set included), leaves no earlier success behind (Data A's re-review of #2354: a refused rerun used to keep the
# previous receipt); this comes before the required-variable check, so an attempt with PLAN or PY unset and OUT set removes it too
[ -z "${OUT:-}" ] || rm -f "$OUT/POST_RECEIPT.json" "$OUT/POST_RECEIPT.provisional.json" "$OUT/POST_RECEIPT.rehearsal.json"
: "${PY:?}" "${PLAN:?}" "${REVISIONS:?}" "${OUT:?}" "${RECORDS:?}"; TEAM=${TEAM:-teams/10-post-training/sft}; AWSB=${AWS_BIN:-aws}
[ -n "${S3_OUT:-}" ] || [ "${POST_LOCAL_ONLY:-0}" = 1 ] || { echo "POST_TRAINING_REFUSED: S3_OUT is required (a local-only run is a rehearsal: POST_LOCAL_ONLY=1)"; exit 2; }
# the exact remote inventory of a published set is mandatory, and the default is every published stage (`all`, the production run's setting, decided in CAP on 21 Dec: a variable that must be remembered
# is one a run can forget). `shard` narrows it to the shard cuts; any other value, `off` included, is refused before anything is published.
INV=${POST_REMOTE_INVENTORY:-all}
case "$INV" in shard|all) ;; *) echo "POST_TRAINING_REFUSED: POST_REMOTE_INVENTORY=$INV is not shard or all (the exact remote inventory of a published cut cannot be turned off)"; exit 2;; esac
# a production run (S3_OUT set, not POST_LOCAL_ONLY=1) publishes with `all`: `shard` would let a stale key under a preference, RL or SWE prefix through into a complete receipt (Data A's review of #2386).
# `shard` stays valid only with POST_LOCAL_ONLY=1, where nothing is published and no inventory runs.
if [ "$INV" = shard ] && [ -n "${S3_OUT:-}" ] && [ "${POST_LOCAL_ONLY:-0}" != 1 ]; then echo "POST_TRAINING_REFUSED: POST_REMOTE_INVENTORY=shard narrows the remote inventory and a production run publishes with all (CAP, 21 Dec); shard is accepted only with POST_LOCAL_ONLY=1"; exit 2; fi
# POST_UPLOAD_JOBS: how many files of a published non-SFT set (shard cut, preference, swe, rl) are uploaded, and read back, at the same time. Default 1 is the one-at-a-time behaviour of before.
# The artifact itself is always uploaded last, after every other file of its set has finished, whatever the value. A positive integer up to 64; anything else is refused before the first upload.
JOBS=${POST_UPLOAD_JOBS:-1}
case "$JOBS" in ''|*[!0-9]*|0?*) JOBS=bad;; esac
{ [ "$JOBS" != bad ] && [ "$JOBS" -ge 1 ] && [ "$JOBS" -le 64 ]; } || { echo "POST_TRAINING_REFUSED: POST_UPLOAD_JOBS=${POST_UPLOAD_JOBS:-} is not a whole number from 1 to 64"; exit 2; }
# several at a time needs `wait -n` (bash 4.3); one at a time (the default) uses nothing newer than bash 3.2, the /bin/bash of a stock Mac. POST_TEST_BASH_VERSION="3 2" is a test hook.
BV=(${POST_TEST_BASH_VERSION:-${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}})
if [ "$JOBS" -gt 1 ] && ! { [ "${BV[0]}" -gt 4 ] || { [ "${BV[0]}" -eq 4 ] && [ "${BV[1]}" -ge 3 ]; }; }; then
  echo "POST_TRAINING_REFUSED: POST_UPLOAD_JOBS=$JOBS needs bash 4.3 or newer (this is ${BV[0]}.${BV[1]}); leave it at 1 to run on this shell"; exit 2
fi
# pmap fn file...: run `fn file` for each file, at most $JOBS at a time (one at a time, in the order given, when JOBS is 1); after a failure no new one is started and the running ones finish;
# returns 1 if any failed. A job writes its own failure marker, so the result does not depend on how `wait` reports a job that has already finished.
pmap() {
  local fn=$1 f n=0 d rc=0; shift
  if [ "$JOBS" -le 1 ]; then for f in "$@"; do "$fn" "$f" || return 1; done; return 0; fi
  d=$(mktemp -d) || return 1
  for f in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n 2>/dev/null; done
    compgen -G "$d/fail.*" > /dev/null && break
    n=$((n+1))
    ( "$fn" "$f" || : > "$d/fail.$n" ) &
  done
  wait
  compgen -G "$d/fail.*" > /dev/null && rc=1
  rm -rf "$d"
  return $rc
}
mkdir -p "$OUT" "$RECORDS"; LEDGER=$OUT/LEDGER.tsv; : > "$LEDGER"; PUB=$OUT/PUBLISHED.tsv; : > "$PUB"
# the plan and the pins are read ONCE, here: a copy in OUT is what the check of the plan, every step and the receipt use, and what is checked is exactly what is run (Data A's re-review of #2354 at
# 6aee5716: a plan replaced after the check used to give a complete receipt bound to the replacement). Before the receipt is kept the copies and the files they were made from must still be the same bytes.
PLAN_SRC=$PLAN; REV_SRC=$REVISIONS; PLAN=$OUT/plan.snapshot.json; REVISIONS=$OUT/revisions.snapshot.json
snap_sha() { $PY -I -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$1"; }
{ cp "$PLAN_SRC" "$PLAN" && cp "$REV_SRC" "$REVISIONS" && PLAN_SHA=$(snap_sha "$PLAN") && REV_SHA=$(snap_sha "$REVISIONS"); } 2>/dev/null || { echo "POST_TRAINING_REFUSED: the plan or the pins cannot be read"; exit 2; }
same_plan() { [ "$(snap_sha "$PLAN")" = "$PLAN_SHA" ] && [ "$(snap_sha "$PLAN_SRC")" = "$PLAN_SHA" ] && [ "$(snap_sha "$REVISIONS")" = "$REV_SHA" ] && [ "$(snap_sha "$REV_SRC")" = "$REV_SHA" ]; } 2>/dev/null
if [ "${POST_LOCAL_ONLY:-0}" != 1 ]; then
  "$PY" -I -c 'import sys,json
p=json.load(open(sys.argv[1]))
if p.get("production_ready") is not True or p.get("production_blockers"):
    sys.exit("POST_TRAINING_REFUSED: the plan does not declare production_ready=true with zero blockers")' "$PLAN" || exit 2
fi
CMODE=production; [ "${POST_LOCAL_ONLY:-0}" != 1 ] || CMODE=rehearsal                       # a production check also needs the encoder pin of every shard set
SETS=$($PY -I "$TEAM/post_plan.py" check --plan "$PLAN" --revisions "$REVISIONS" --mode "$CMODE") || { echo "POST_TRAINING_REFUSED: the plan is not runnable"; exit 2; }
lim() { $PY -I "$TEAM/post_plan.py" limits --plan "$PLAN" --key "$1"; }
BUDGET=$(lim budget_gb) && GLOBAL=$(lim global_budget_gb) && HUB=$(lim max_hub_gb) && THREADS=$(lim threads) && ROLL=$(lim roll_mb) || { echo "POST_TRAINING_REFUSED: limits"; exit 2; }
echo "limits budget_gb=$BUDGET global_budget_gb=$GLOBAL max_hub_gb=$HUB threads=$THREADS roll_mb=$ROLL" | tee "$OUT/LIMITS.txt"
# inventory_check before|after BUCKET PREFIX ERRFILE name...: the remote prefix (s3api, JSON: the keys are exact, a trailing space is a different key) holds exactly `name...`. `before` (the upload has not
# started) refuses a key that is not one of them and ignores the missing ones; it returns 3 when the last name is already there (the shell compares it with the local one). `after` (read back) wants the exact set.
# pointer_state BUCKET KEY DEST ERRFILE: the state of ONE remote object (the SFT `CURRENT` pointer), never guessed (Data A's re-review of #2354 at 0668667d). Exit 0: it exists and DEST is its content.
# Exit 2: it is CONFIRMED absent: it could not be fetched AND a successful listing that is complete by the same rules as `inventory_check` does not hold it. A listing is evidence only when it is
# one JSON object of the whole answer (`--no-paginate`, so the raw `KeyCount` is there), `KeyCount` is a whole number equal to the keys listed, nothing says it is truncated or continued
# (IsTruncated, NextContinuationToken, NextToken), no key is grouped under a sub-prefix (CommonPrefixes) and every key is inside the prefix asked for (Data A's re-review of #2354 at 4269dd09:
# an empty answer, a missing KeyCount, grouped prefixes and keys outside the prefix were taken as absence).
# Exit 1: the state is unknown: the fetch failed and the listing failed or is not that evidence, or the key is listed but cannot be fetched.
pointer_state() {
  local bkt=$1 key=$2 dest=$3 err=$4 listing
  if $AWSB s3 cp "s3://$bkt/$key" "$dest" --only-show-errors 2>"$err"; then return 0; fi
  listing=$($AWSB s3api list-objects-v2 --bucket "$bkt" --prefix "$key" --no-paginate --output json 2>>"$err") || return 1
  printf '%s' "$listing" | $PY -I -c "
import json, sys
key = sys.argv[1]
try:
    doc = json.loads(sys.stdin.read())
    keys = [c['Key'] for c in (doc.get('Contents') or [])]
except (ValueError, KeyError, TypeError, AttributeError):
    sys.exit(1)
count = doc.get('KeyCount')
if not isinstance(doc, dict) or not isinstance(count, int) or isinstance(count, bool) or count != len(keys):
    sys.exit(1)                      # no KeyCount (an empty answer, or one without the listing's metadata) or one that is not the keys listed
if doc.get('IsTruncated') not in (None, False) or doc.get('NextContinuationToken') or doc.get('NextToken') or doc.get('CommonPrefixes'):
    sys.exit(1)
if any(not isinstance(k, str) or not k.startswith(key) for k in keys):
    sys.exit(1)                      # a key outside the prefix asked for
sys.exit(1 if key in keys else 2)
" "$key"
}

inventory_check() {
  local mode=$1 bkt=$2 pfx=$3 err=$4 listing; shift 4
  listing=$($AWSB s3api list-objects-v2 --bucket "$bkt" --prefix "$pfx/" --output json 2>"$err") || { echo "cannot list s3://$bkt/$pfx: the remote copy was not inventoried"; return 1; }
  printf '%s' "$listing" | $PY -I -c "
import json, sys
mode, prefix = sys.argv[1], sys.argv[2]
want = set(sys.argv[3:])
try:
    doc = json.loads(sys.stdin.read() or '{}') or {}
    keys = [c['Key'] for c in (doc.get('Contents') or [])]
except (ValueError, KeyError, TypeError, AttributeError):
    print('the listing of ' + prefix + ' is not the JSON of s3api list-objects-v2')
    sys.exit(1)
# a listing is the whole prefix only when it says so: a truncated page (IsTruncated true, or a continuation token) or a KeyCount that is not the number of keys listed
# would hide a stale key beyond the page (Data A's re-review of #2386); a NextToken (the CLI's own paging token) or a non-empty CommonPrefixes (keys grouped under a sub-prefix) says the same
if not isinstance(doc, dict) or doc.get('IsTruncated') not in (None, False) or doc.get('NextContinuationToken') or doc.get('NextToken') or doc.get('CommonPrefixes') or (doc.get('KeyCount') is not None and doc.get('KeyCount') != len(keys)):
    print('the listing of ' + prefix + ' is incomplete or inconsistent (IsTruncated, NextContinuationToken, NextToken, CommonPrefixes or KeyCount say it is not the whole prefix)')
    sys.exit(1)
if any(not k.startswith(prefix) for k in keys):
    print('the listing of ' + prefix + ' holds a key outside the prefix')
    sys.exit(1)
have = {k[len(prefix):] for k in keys}
extra, missing = sorted(have - want), sorted(want - have)
if mode == 'before':
    missing = []
    if not extra and len(sys.argv) > 3 and sys.argv[-1] in have:
        sys.exit(3)                      # the artifact of this cut is already there: the shell compares it with the local one
if extra or missing:
    print(('remote inventory before the upload of ' if mode == 'before' else 'remote inventory of ') + prefix + ' is not the artifact: ' + (f'{len(extra)} file(s) it does not list, e.g. {extra[:3]}' if extra else '') + ('; ' if extra and missing else '') + (f'{len(missing)} listed file(s) absent, e.g. {missing[:3]}' if missing else '') + ' (move or delete them, or publish under another S3_OUT; nothing was deleted' + ('' if mode != 'before' else ' and nothing was uploaded') + ')')
    sys.exit(1)
" "$mode" "$pfx/" "$@"
}
bad=0
while IFS= read -r set || [ -n "$set" ]; do
  [ -n "$set" ] || continue
  stage=$($PY -I -c "import json,sys;print(next(s['stage'] for s in json.load(open(sys.argv[1]))['sets'] if s['id']==sys.argv[2]))" "$PLAN" "$set")
  if [ "$stage" != sft ]; then
    # other stages have their own builders; their declared output must exist, and (production) it is published and read back like an SFT set
    prc=n/a
    if [ -n "${S3_OUT:-}" ] && [ "${POST_LOCAL_ONLY:-0}" != 1 ] && [ "$stage" != d3 ]; then
      outp=$($PY -I -c "import json,sys;print(next(s.get('output','') for s in json.load(open(sys.argv[1]))['sets'] if s['id']==sys.argv[2]))" "$PLAN" "$set"); prc=1
      # the artifact is validated BEFORE anything is published; its referenced payloads are published FIRST and the artifact itself LAST; the whole set is then re-opened from the remote alone
      if [ -n "$outp" ] && [ -s "$OUT/$outp" ] && $PY -I "$TEAM/post_plan.py" reconcile ${DICT_DIR:+--dictionary-dir "$DICT_DIR"} --plan "$PLAN" --out-dir "$OUT/parts" --rl-dir "$OUT" --only "$set" --mode production > "$OUT/$set.validate.log" 2>&1; then
        names=$($PY -I "$TEAM/post_plan.py" files --plan "$PLAN" --rl-dir "$OUT" --set "$set") && prc=0 || prc=1
        adir=$(dirname "$OUT/$outp"); rdst=$S3_OUT/$stage/$set; rb=$(mktemp -d)
        # POST_UPLOAD_JOBS files at a time (default 1); the artifact is the last name of the list and goes up only after every other file of the set has finished
        # (a loop and the ${a[@]+"${a[@]}"} form, not mapfile or a slice: they run on bash 3.2 too; the list is read by line)
        others=(); last=
        while IFS= read -r f; do [ -z "$f" ] && continue; [ -z "$last" ] || others+=("$last"); last=$f; done <<< "$names"
        up_one() { $AWSB s3 cp "$adir/$1" "$rdst/$1" --only-show-errors; }
        rb_one() { mkdir -p "$rb/$(dirname "$outp")"; $AWSB s3 cp "$rdst/$1" "$rb/$(dirname "$outp")/$1" --only-show-errors && cmp -s "$adir/$1" "$rb/$(dirname "$outp")/$1" || { echo "readback differs for $rdst/$1"; return 1; }; }
        # exact membership (POST_REMOTE_INVENTORY=all, the default and the only value a production run accepts; there is no way to turn it off). List the remote prefix as structured output (s3api, JSON: the keys are
        # exact, a trailing space is a different key). BEFORE the first upload: no key outside the names of this cut, so a stale shard of an earlier run (one the trainer would read)
        # is refused while the remote is still as it was (a file of this cut left by an earlier failed run is fine, it is uploaded again). AFTER the read-back: exactly the names.
        rpath=${rdst#s3://}; bkt=${rpath%%/*}; pfx=${rpath#*/}; inv_on=0
        { [ "$INV" = all ] || [ "$INV" = "$stage" ]; } && inv_on=1
        inv_check() {   # inv_check before|after
          inventory_check "$1" "$bkt" "$pfx" "$OUT/$set.inventory.err" ${others[@]+"${others[@]}"} ${last:+"$last"}
        }
        # a release already published at this destination: the same bytes (a rerun) is fine, other bytes would overwrite files a reader may be using
        live_same() {
          local lc; lc=$(mktemp -d) || return 1
          if ! $AWSB s3 cp "$rdst/$last" "$lc/artifact" --only-show-errors; then
            echo "the release $rdst/$last is already published and could not be read to compare it with this one (nothing was deleted and nothing was uploaded)"; rm -rf "$lc"; return 1
          fi
          if cmp -s "$adir/$last" "$lc/artifact"; then rm -rf "$lc"; return 0; fi
          rm -rf "$lc"
          echo "the release $rdst/$last is already published with other content; publishing over it would overwrite files a reader may be using (publish under another S3_OUT; nothing was deleted and nothing was uploaded)"; return 1
        }
        if [ "$prc" = 0 ] && [ "$inv_on" = 1 ]; then
          inv_check before; irc=$?
          case "$irc" in 0) ;; 3) live_same || prc=1;; *) prc=1;; esac
        fi
        [ "$prc" != 0 ] || { pmap up_one ${others[@]+"${others[@]}"} && { [ -z "$last" ] || up_one "$last"; }; } || prc=1
        # clean-directory read-back: every file by CONTENT, into a folder that holds nothing else
        [ "$prc" != 0 ] || pmap rb_one ${others[@]+"${others[@]}"} ${last:+"$last"} || prc=1
        [ "$prc" != 0 ] || [ "$inv_on" = 0 ] || inv_check after || prc=1
        # the same validator, run on the REMOTE copy alone: the dataset must be reconstructable from where it was published.
        # --alone: the other sets are not in this folder, so a shard set is not tied to its SFT sets here; every file was compared with the local one that was (above),
        # and the final reconcile that writes the receipt binds every set to the others.
        if [ "$prc" = 0 ]; then
          $PY -I "$TEAM/post_plan.py" reconcile ${DICT_DIR:+--dictionary-dir "$DICT_DIR"} --plan "$PLAN" --out-dir "$rb/parts" --rl-dir "$rb" --only "$set" --alone --mode production > "$OUT/$set.remote.log" 2>&1 || { echo "the published copy of $set does not validate on its own"; prc=1; }
        fi
        # the ledger names the bytes that were read back: the sha256 of the DOWNLOADED copy in the clean read-back folder, not of the local artifact (a local file replaced after the
        # comparison above would otherwise be what the receipt binds; Data A's re-review of #2354)
        if [ "$prc" = 0 ]; then
          asha=$($PY -I -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$rb/$(dirname "$outp")/$(basename "$outp")") || prc=1
          [ "$prc" = 0 ] && printf '%s\t%s\t1\t%s\n' "$set" "$rdst" "$asha" >> "$PUB"
        fi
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
    # the pointer is read ONCE and what is published is that copy: the generation uploaded and the pointer published are the same, whatever the local CURRENT becomes meanwhile (Data A's
    # re-review of #2354 at 6aee5716: a pointer switched after the upload used to publish a pointer to a generation that was never uploaded)
    ptr=$(mktemp) && cp "$OUT/parts/$set/CURRENT" "$ptr" && folder=$($PY -I -c "import json,sys;print(json.load(open(sys.argv[1]))['folder'])" "$ptr") && prc=0
    if [ "$prc" = 0 ]; then
      src=$OUT/parts/$set/$folder; dst=$S3_OUT/sft/$set/$folder
      dpath=${dst#s3://}; dbkt=${dpath%%/*}; dpfx=${dpath#*/}; sinv=0
      { [ "$INV" = all ] || [ "$INV" = sft ]; } && sinv=1
      names=$($PY -I -c "import json,sys;print(' '.join(p['name'] for p in json.load(open(sys.argv[1]))['parts']))" "$src/$set.PARTS.json") || prc=1
      # the exact remote inventory of the generation (POST_REMOTE_INVENTORY=all, the default): no key in its folder outside the files of this generation, before anything is uploaded (a file of this
      # generation left by an earlier failed run is fine, it is uploaded again), and exactly those files after the read-back (Data A's re-review of #2354: an extra key inside the generation was accepted)
      if [ "$prc" = 0 ] && [ "$sinv" = 1 ]; then
        inventory_check before "$dbkt" "$dpfx" "$OUT/$set.inventory.err" $names RUN_STATUS.json $set.PARTS.json; irc=$?
        case "$irc" in 0|3) ;; *) prc=1;; esac
      fi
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
      if [ "$prc" = 0 ] && ! cmp -s "$ptr" "$OUT/parts/$set/CURRENT"; then
        echo "the local pointer of $set changed while its generation $folder was uploaded: no pointer is published"; prc=1
      fi
      # THE POINTER MOVES LAST (Data A's re-review of #2354 at 536cd123: CURRENT used to be published before the final inventory and the remote-only validation, so a failed check left a
      # pointer to an unvalidated generation). Everything a reader of the generation needs is checked first, from the REMOTE copy alone: the folder holds exactly the files of this generation, every file
      # is the one uploaded, and the same validator that reconciles the local generation is run on a clean folder built from them with the pointer that is about to be published (--alone: the
      # other sets are not there). Only then is CURRENT written, and a failure after that puts the previous pointer back.
      rb=$(mktemp -d); vb=$(mktemp -d)
      [ "$prc" != 0 ] || [ "$sinv" = 0 ] || inventory_check after "$dbkt" "$dpfx" "$OUT/$set.inventory.err" $names RUN_STATUS.json $set.PARTS.json || prc=1
      if [ "$prc" = 0 ]; then
        mkdir -p "$vb/parts/$set/$folder" && cp "$ptr" "$vb/parts/$set/CURRENT" || prc=1
        for f in $names RUN_STATUS.json $set.PARTS.json; do
          [ "$prc" = 0 ] || break
          $AWSB s3 cp "$dst/$f" "$vb/parts/$set/$folder/$f" --only-show-errors && cmp -s "$src/$f" "$vb/parts/$set/$folder/$f" || { echo "the remote copy of $f differs from the generation that was uploaded"; prc=1; }
        done
      fi
      if [ "$prc" = 0 ]; then
        $PY -I "$TEAM/post_plan.py" reconcile ${DICT_DIR:+--dictionary-dir "$DICT_DIR"} --plan "$PLAN" --out-dir "$vb/parts" --rl-dir "$vb" --only "$set" --alone --mode production > "$OUT/$set.remote.log" 2>&1 || { echo "the published generation of $set does not validate on its own: the pointer is not moved"; prc=1; }
      fi
      if [ "$prc" = 0 ]; then
        # the previous pointer, kept to be put back: fetched, or CONFIRMED absent by a complete listing; when neither is known (the fetch and the listing both failed, or the key is listed but cannot be
        # fetched) the state of the pointer is unknown and nothing is published over it
        ppath=${S3_OUT#s3://}/sft/$set/CURRENT; pbkt=${ppath%%/*}; pkey=${ppath#*/}
        had=0
        pointer_state "$pbkt" "$pkey" "$rb/previous.CURRENT" "$rb/pointer.err"; pst=$?
        case $pst in
          0) had=1;;
          2) had=0;;
          *) echo "the state of the previous pointer of $set is unknown (it cannot be read: it is not overwritten, and its absence is not confirmed by a complete listing)"; prc=1;;
        esac
      fi
      if [ "$prc" = 0 ]; then
        $AWSB s3 cp "$ptr" "$S3_OUT/sft/$set/CURRENT" --only-show-errors || prc=1
        # read back by CONTENT: the remote pointer is the one that was validated and names the generation uploaded
        { [ "$prc" = 0 ] && $AWSB s3 cp "$S3_OUT/sft/$set/CURRENT" "$rb/published.CURRENT" --only-show-errors && cmp -s "$ptr" "$rb/published.CURRENT"; } || { echo "readback differs for $S3_OUT/sft/$set/CURRENT"; prc=1; }
        if [ "$prc" != 0 ]; then
          # the recovery is verified, not assumed: the previous pointer is read back and compared by content, or the removal of a pointer that did not exist before is confirmed by a complete listing; what
          # cannot be verified is flagged by name, since the remote pointer may then not be the one readers should follow (Data A's re-review of #2354 at 0668667d)
          back=1
          if [ "$had" = 1 ]; then
            { $AWSB s3 cp "$rb/previous.CURRENT" "$S3_OUT/sft/$set/CURRENT" --only-show-errors && $AWSB s3 cp "$S3_OUT/sft/$set/CURRENT" "$rb/restored.CURRENT" --only-show-errors && cmp -s "$rb/previous.CURRENT" "$rb/restored.CURRENT"; } || back=0
          else
            $AWSB s3 rm "$S3_OUT/sft/$set/CURRENT" --only-show-errors || true
            pointer_state "$pbkt" "$pkey" "$rb/gone.CURRENT" "$rb/pointer.err"; [ $? = 2 ] || back=0
          fi
          [ "$back" = 1 ] || echo "POST_TRAINING_POINTER_UNRESOLVED $set: the remote pointer $S3_OUT/sft/$set/CURRENT could not be verified as $([ "$had" = 1 ] && echo "the previous pointer again" || echo "absent again, as it was before"): check it by hand before anything reads it"
        fi
      fi
      # the receipt binds the pointer, the parts manifest and the status of the generation by the sha256 of the REMOTE copies (fields 4 to 6 of PUBLISHED.tsv)
      if [ "$prc" = 0 ]; then
        dig=$($PY -I -c "import hashlib,sys;print('\t'.join(hashlib.sha256(open(f,'rb').read()).hexdigest() for f in sys.argv[1:]))" "$vb/parts/$set/$folder/$set.PARTS.json" "$vb/parts/$set/$folder/RUN_STATUS.json" "$rb/published.CURRENT") || prc=1
      fi
      rm -rf "$rb" "$vb"
      [ "$prc" = 0 ] && printf '%s\t%s\t1\t%s\n' "$set" "$dst" "$dig" >> "$PUB"
    else prc=1; fi
  fi
  rm -f "${ptr:-}"; ptr=
  printf '%s\tsft\t%s\t%s\n' "$set" "$crc" "$prc" >> "$LEDGER"
  [ $crc -eq 0 ] && { [ "$prc" = n/a ] || [ "$prc" = 0 ]; } || { bad=$((bad+1)); echo "FAILED $set (convert exit $crc, publish $prc): $(tail -c 300 "$OUT/$set.log" | tr '\n' ' ')"; }
done <<< "$SETS"
MODE=production; [ -n "${S3_OUT:-}" ] && [ "${POST_LOCAL_ONLY:-0}" != 1 ] || MODE=rehearsal
$PY -I "$TEAM/post_plan.py" reconcile ${DICT_DIR:+--dictionary-dir "$DICT_DIR"} --plan "$PLAN" --out-dir "$OUT/parts" --rl-dir "$OUT" --out "$OUT/POST_RESULT.json" --receipt "$OUT/POST_RECEIPT.provisional.json" --mode "$MODE" --publication "$PUB"; rrc=$?
# the provisional file becomes THE receipt only when every set converted, every SFT set was published and read back, and the plan reconciled; a rehearsal never becomes one
if ! same_plan; then
  rm -f "$OUT/POST_RECEIPT.provisional.json"
  echo "POST_TRAINING_INCOMPLETE: the plan or the pins were replaced during the run (the receipt would not be bound to the plan that was checked); nothing is kept as a receipt"; exit 1
fi
if [ $bad -eq 0 ] && [ $rrc -eq 0 ] && [ -s "$OUT/POST_RECEIPT.provisional.json" ]; then
  if [ "$MODE" = production ]; then mv "$OUT/POST_RECEIPT.provisional.json" "$OUT/POST_RECEIPT.json"; else mv "$OUT/POST_RECEIPT.provisional.json" "$OUT/POST_RECEIPT.rehearsal.json"; fi || exit 1
  echo "POST_TRAINING_DONE ($MODE)"; exit 0
fi
echo "POST_TRAINING_INCOMPLETE failed=$bad reconcile=$rrc (see $LEDGER and $OUT/POST_RESULT.json)"; exit 1
