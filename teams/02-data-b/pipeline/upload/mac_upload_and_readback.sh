#!/bin/bash
# mac_upload_and_readback.sh - runs on the Mac. Moves the box's artifacts and a run's store to the lab bucket with the lab-agent
# profile and reads them back.   usage:  mac_upload_and_readback.sh check | artifacts | readback <RUN_ID>
#   check      aws sts get-caller-identity and a listing of the prefix (read only)
#   artifacts  step 1: the indic3 dictionary archive, the encoder and the byte table, from the box to s3://BUCKET/PREFIX/artifacts/<sha256>/<name>
#              (+ <name>.sha256), sha256 checked before and after
#   readback   step 2: the run's store from the box (rsync) to s3://BUCKET/PREFIX/first-pack/<RUN_ID>/..., then every object is
#              downloaded again, its sha256 compared with RESULT.json, and the lab loader reads the shards (readback_check.py)
# Never overwrites a key (conditional create, If-None-Match). An existing key is skipped only when its stored SHA-256 equals the local file's. AccessDenied exits 3 and
# is never success. The pulled store is kept in $RECOVERY_DIR (default ~/runfirst_recovery) until the read-back has passed; UPLOAD_COMPLETE.json is the receipt.
# Config: runfirst.env next to this file (or $RUNFIRST_ENV); see runfirst.env.example.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1090
source "${RUNFIRST_ENV:-$HERE/runfirst.env}"
: "${BOX_HOST:?}" "${BOX_REPO:?}" "${S3_BUCKET:?}" "${S3_PREFIX:?}" "${AWS_PROFILE_NAME:?}"
LOG_DIR=${LOG_DIR:-/tmp/runfirst_logs}
mkdir -p "$LOG_DIR"
AWS=(aws --profile "$AWS_PROFILE_NAME")
SSH=(ssh -o ConnectTimeout=15 -o BatchMode=yes "$BOX_HOST")
TMP=${TMPDIR:-/tmp}/runfirst_$$
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP"
ARCHIVE_NAME=top1m-v5p-top1m-indic3-forced6-2026-12-06.tar.gz
ARCHIVE_SHA=6a97af187e332ba5f6a24a97c372bf62fc88524001cac106c6ee3d6a0de00714
ENC_SHA=f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44
DICT_SHA=12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584
P1536_SHA=e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b
BT_PIN=5e8ba0108010c3c75944ad357e0763da610daf3d7240885ed3a0f08db58b1edb   # byte_table_pins.json: the plain byte table of the dictionary 12940dda
log() { echo "[$(TZ=Asia/Kolkata date '+%d %b %H:%M:%S IST')] $*"; }
die() { log "ERROR: $*"; exit 1; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }

check() {
  "${AWS[@]}" sts get-caller-identity >/dev/null || die "the $AWS_PROFILE_NAME profile does not work (aws sts get-caller-identity)"
  log "profile $AWS_PROFILE_NAME works; listing s3://$S3_BUCKET/$S3_PREFIX/ (read only)"
  "${AWS[@]}" s3 ls "s3://$S3_BUCKET/$S3_PREFIX/" || log "(nothing under the prefix yet, or no list permission)"
}

die_denied() { log "ERROR: $*"; exit 3; }
# shellcheck disable=SC1091
source "$HERE/s3_put.sh"

remote_find() {  # remote_find NAME: first match under BOX_SEARCH_DIRS on the box
  "${SSH[@]}" "for d in $BOX_SEARCH_DIRS; do find \"\$d\" -maxdepth 6 -name '$1' -type f 2>/dev/null; done | head -5"
}

artifacts() {
  check
  local dest="$TMP/artifacts"; mkdir -p "$dest"
  local archive=${BOX_DICT_ARCHIVE:-} enc=${BOX_ENCODER:-} bt=${BOX_BYTE_TABLE:-}
  [ -n "$archive" ] || archive=$(remote_find "$ARCHIVE_NAME" | head -1)
  [ -n "$bt" ] || bt=$(remote_find raw_table_indic3.npz | head -1)
  if [ -z "$enc" ]; then  # the encoder: the candidate whose sha256 is the final one
    for c in $(remote_find supertok_enc); do
      s=$("${SSH[@]}" "sha256sum '$c' | cut -d' ' -f1")
      [ "$s" = "$ENC_SHA" ] && { enc=$c; break; }
    done
  fi
  [ -n "$archive" ] && [ -n "$enc" ] && [ -n "$bt" ] || die "not found on the box: archive='$archive' encoder='$enc' byte table='$bt' (set BOX_DICT_ARCHIVE, BOX_ENCODER, BOX_BYTE_TABLE)"
  log "box files: $archive | $enc | $bt"
  # the unpacked dictionary folder on the box, for run_first_pack.sh; the paths are written for watch_box.sh
  local ddir=${BOX_DICT_DIR:-}
  if [ -z "$ddir" ]; then
    ddir=$(remote_find MANIFEST.json | grep "top1m-v5p-top1m-indic3-forced6-2026-12-06" | head -1 || true)
    ddir=${ddir%/MANIFEST.json}
  fi
  [ -n "$ddir" ] || die "no unpacked dictionary folder (top1m-v5p-top1m-indic3-forced6-2026-12-06) on the box: set BOX_DICT_DIR"
  printf "BOX_ENCODER='%s'\nBOX_DICT_DIR='%s'\n" "$enc" "$ddir" > "$LOG_DIR/box_paths.env"
  local n
  for pair in "archive:$archive:$ARCHIVE_SHA" "supertok_enc:$enc:$ENC_SHA" "byte_table:$bt:"; do
    IFS=: read -r kind remote want <<< "$pair"
    n=$(basename "$remote")
    scp -q -o ConnectTimeout=15 -o BatchMode=yes "$BOX_HOST:$remote" "$dest/$n"
    got=$(sha "$dest/$n")
    if [ -n "$want" ] && [ "$got" != "$want" ]; then die "$n: sha256 $got, expected $want"; fi
    [ "$kind" = byte_table ] && log "byte table sha256 $got (no frozen value to compare; recorded)"
    echo "$got  $n" > "$dest/$n.sha256"
    key="$S3_PREFIX/artifacts/$got/$n"
    put "$dest/$n" "$key"; put "$dest/$n.sha256" "$key.sha256"
    # read back and compare
    "${AWS[@]}" s3 cp --only-show-errors "s3://$S3_BUCKET/$key" "$TMP/rb_$n"
    [ "$(sha "$TMP/rb_$n")" = "$got" ] || die "$n: read back from S3 differs"
    log "read back ok: $n $got"
  done
  # the plain byte table folder (TSAI, 7 Dec): three table files and byte_table.sha256, whose own sha256 must be the pin pair BT_PIN.
  # Not found or not matching: a warning only (the first run uses its bundle and does not need it); BYTE_TABLE_URI is written when it is uploaded.
  local btdir=${BOX_PLAIN_BYTE_TABLE_DIR:-} c
  if [ -z "$btdir" ]; then
    for c in $(remote_find byte_table.sha256); do
      [ "$("${SSH[@]}" "sha256sum '$c' | cut -d' ' -f1")" = "$BT_PIN" ] && { btdir=$(dirname "$c"); break; }
    done
  fi
  if [ -z "$btdir" ]; then
    log "WARNING: no plain byte table folder with byte_table.sha256 $BT_PIN on the box: BYTE_TABLE_URI not set"
  else
    local btn=byte_table_indic3.tar.gz btf="$dest/byte_table_indic3.tar.gz" btsha btkey
    "${SSH[@]}" "cd '$btdir' && tar --sort=name --mtime='2026-12-03 00:00:00Z' --owner=0 --group=0 --numeric-owner -cf - byte_table_bytes.bin byte_table_lengths.u8 byte_table_offsets.u32 byte_table.sha256 | gzip -9 -n" > "$btf" || die "tar of $btdir failed"
    btsha=$(sha "$btf"); echo "$btsha  $btn" > "$btf.sha256"
    btkey="$S3_PREFIX/artifacts/$btsha/$btn"
    put "$btf" "$btkey"; put "$btf.sha256" "$btkey.sha256"
    "${AWS[@]}" s3 cp --only-show-errors "s3://$S3_BUCKET/$btkey" "$TMP/rb_$btn"
    [ "$(sha "$TMP/rb_$btn")" = "$btsha" ] || die "$btn: read back from S3 differs"
    printf "BYTE_TABLE_URI='s3://%s/%s'\nBYTE_TABLE_ARCHIVE_SHA256='%s'\nBYTE_TABLE_SHA256='%s'\n" "$S3_BUCKET" "$btkey" "$btsha" "$BT_PIN" > "$LOG_DIR/byte_table.env"
    log "plain byte table: s3://$S3_BUCKET/$btkey (archive sha256 $btsha; byte_table.sha256 pin $BT_PIN)"
  fi
  printf '{"dictionary_sha256": "%s", "p1536_tokenizer_sha256": "%s", "encoder_sha256": "%s", "archive_sha256": "%s"}\n' "$DICT_SHA" "$P1536_SHA" "$ENC_SHA" "$ARCHIVE_SHA" > "$dest/PINS.json"
  s=$(sha "$dest/PINS.json"); put "$dest/PINS.json" "$S3_PREFIX/artifacts/$s/PINS.json"
  log "artifacts done"
}

readback() {
  local run=${1:?usage: readback RUN_ID}
  check
  local recovery=${RECOVERY_DIR:-$HOME/runfirst_recovery}
  local local_store="$recovery/$run" down="$TMP/down/$run"
  mkdir -p "$local_store" "$down"
  rsync -a --partial -e "ssh -o ConnectTimeout=15 -o BatchMode=yes" "$BOX_HOST:${REMOTE_REPO:-$BOX_REPO}/out/${RUN_KIND:-first_pack}/$run/" "$local_store/" --exclude work --exclude logs
  [ -f "$local_store/RESULT.json" ] || die "no RESULT.json in the pulled store"
  python3 -I - "$local_store" <<'PYEOF' || die "RESULT.json lists problems or a file differs from its sha256"
import hashlib, json, os, sys
root = sys.argv[1]
res = json.load(open(os.path.join(root, "RESULT.json")))
if res["problems"]:
    sys.exit(res["problems"])
for f in res["files"]:
    h = hashlib.sha256(open(os.path.join(root, f["path"]), "rb").read()).hexdigest()
    if h != f["sha256"]:
        sys.exit(f"{f['path']}: {h} != {f['sha256']}")
print("pulled store matches RESULT.json:", len(res["files"]), "files")
PYEOF
  local rel
  (cd "$local_store" && find . -type f ! -name '.writable' | sed 's#^\./##' | sort) > "$TMP/files.txt"
  while read -r rel; do put "$local_store/$rel" "$S3_PREFIX/${RUN_KIND:-first_pack}/$run/$rel"; done < "$TMP/files.txt"
  log "read back from S3"
  while read -r rel; do
    mkdir -p "$down/$(dirname "$rel")"
    "${AWS[@]}" s3 cp --only-show-errors "s3://$S3_BUCKET/$S3_PREFIX/${RUN_KIND:-first_pack}/$run/$rel" "$down/$rel"
  done < "$TMP/files.txt"
  python3 -I "$HERE/readback_check.py" --root "$down" --lab-repo "${LAB_REPO:?set LAB_REPO}" --dictionary-sha256 "$DICT_SHA" --tokenizer-sha256 "$P1536_SHA" --eos-id 130822
  # the receipt: only now is the upload complete (a worker-local done marker is not this)
  local nfiles nbytes
  nfiles=$(wc -l < "$TMP/files.txt" | tr -d ' ')
  nbytes=$(cd "$local_store" && xargs -I{} wc -c < {} < "$TMP/files.txt" | paste -sd+ - | bc)
  printf '{"run_id": "%s", "files": %s, "bytes": %s, "dictionary_sha256": "%s", "verified_by": "readback_check.py", "result_json_sha256": "%s"}\n' \
    "$run" "$nfiles" "$nbytes" "$DICT_SHA" "$(sha "$local_store/RESULT.json")" > "$TMP/UPLOAD_COMPLETE.json"
  put "$TMP/UPLOAD_COMPLETE.json" "$S3_PREFIX/${RUN_KIND:-first_pack}/$run/UPLOAD_COMPLETE.json"
  log "readback done: s3://$S3_BUCKET/$S3_PREFIX/${RUN_KIND:-first_pack}/$run/ (receipt written; recovery copy kept in $local_store, delete it by hand when you no longer need it)"
}

case "${1:-}" in
  check) check ;;
  artifacts) artifacts ;;
  readback) readback "${2:-}" ;;
  *) echo "usage: $0 check | artifacts | readback <RUN_ID>" >&2; exit 2 ;;
esac
