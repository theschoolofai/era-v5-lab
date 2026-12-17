#!/bin/bash
# POST-TRAINING LANE (SFT conversion). One command per set: stream the pinned Hub files, convert with the native route (final dictionary + encoder), write rolling gzipped
# parts and a record (counts and hashes, no text). Run from the repository root of the pinned code, on a node that can reach the Hub (HF_TOKEN set for gated sets).
# env: PY, DICT_DIR, ENCODER, REVISIONS (revisions json), SETS (file: one set id per line), OUT (local folder), S3_OUT (optional s3://.../posttrain-v1), MAX_ROWS (optional test limit)
set -uo pipefail
: "${PY:?}" "${DICT_DIR:?}" "${ENCODER:?}" "${REVISIONS:?}" "${SETS:?}" "${OUT:?}"
DSHA=12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584; ESHA=f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44
mkdir -p "$OUT/parts" "$OUT/records"
while read -r set; do
  [ -n "$set" ] || continue
  echo "SET $set start $(date +%H:%M:%S)"
  $PY -I teams/10-post-training/sft/sft_v1_records.py full --set "$set" --revisions-json "$REVISIONS" --dictionary-dir "$DICT_DIR" --encoder "$ENCODER" \
      --expect-dictionary-sha $DSHA --expect-encoder-sha $ESHA --out-dir "$OUT/parts/$set" --record-dir "$OUT/records" ${MAX_ROWS:+--max-rows $MAX_ROWS --rerun-rows $MAX_ROWS} > "$OUT/$set.log" 2>&1
  rc=$?; echo "SET $set rc=$rc $(tail -n 2 "$OUT/$set.log" | tr '\n' ' ' | cut -c1-200)"
  if [ $rc = 0 ] && [ -n "${S3_OUT:-}" ]; then aws s3 sync "$OUT/parts/$set" "$S3_OUT/sft/$set" --only-show-errors && aws s3 cp "$OUT/records/" "$S3_OUT/records/" --recursive --only-show-errors; fi
done < "$SETS"
echo "POST_TRAINING_DONE"
