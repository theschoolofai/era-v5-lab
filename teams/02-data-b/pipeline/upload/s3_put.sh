# s3_put.sh: put LOCAL KEY. Sourced by mac_upload_and_readback.sh. Needs: AWS (array), S3_BUCKET, log, and die (exit 1) / die_denied (exit 3).
#  - absence is told from other HEAD errors: only "not found" lets the upload go on; a 403 or a network error stops the script
#  - an existing key is skipped only when its stored SHA-256 equals the local file's (same size is not enough); an object stored without a
#    checksum is downloaded and compared
#  - the write is conditional (If-None-Match: *): two writers cannot both create the key, and nothing is ever overwritten
#  - AccessDenied is a failure with its own exit code (3): it never counts as success
sha_b64() { openssl dgst -sha256 -binary "$1" | base64; }
json_field() { python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get(sys.argv[1], ""))' "$1"; }

same_content() {  # same_content LOCAL KEY HEAD_JSON -> 0 when the stored object equals the local file
  local file=$1 key=$2 head=$3 size have_size have_sum tmp
  size=$(wc -c < "$file" | tr -d ' ')
  have_size=$(printf '%s' "$head" | json_field ContentLength)
  have_sum=$(printf '%s' "$head" | json_field ChecksumSHA256)
  [ "$have_size" = "$size" ] || return 1
  if [ -n "$have_sum" ]; then [ "$have_sum" = "$(sha_b64 "$file")" ]; return; fi
  tmp=$(mktemp); "${AWS[@]}" s3 cp --only-show-errors "s3://$S3_BUCKET/$key" "$tmp" || { rm -f "$tmp"; return 1; }
  cmp -s "$tmp" "$file"; local rc=$?; rm -f "$tmp"; return $rc
}

put() {
  local file=$1 key=$2 size head out rc
  size=$(wc -c < "$file" | tr -d ' ')
  head=$("${AWS[@]}" s3api head-object --bucket "$S3_BUCKET" --key "$key" --checksum-mode ENABLED --output json 2>&1); rc=$?
  if [ $rc -eq 0 ]; then
    same_content "$file" "$key" "$head" && { log "exists, same content, skipped: $key"; return 0; }
    die "s3://$S3_BUCKET/$key exists with other content: not overwriting"
  fi
  case "$head" in
    *"Not Found"*|*"(404)"*|*NoSuchKey*) ;;                                  # the key is absent: go on
    *) die "head-object of $key failed and is not an absent key (access or network): $head" ;;
  esac
  out=$("${AWS[@]}" s3api put-object --bucket "$S3_BUCKET" --key "$key" --body "$file" --checksum-algorithm SHA256 --if-none-match '*' 2>&1); rc=$?
  if [ $rc -ne 0 ]; then
    case "$out" in
      *AccessDenied*) die_denied "S3 write denied for $key. Nothing is marked done; keep the recovery copy and rerun when the write is granted." ;;
      *PreconditionFailed*|*"(412)"*)                                         # someone created it first: it must be the same content
        head=$("${AWS[@]}" s3api head-object --bucket "$S3_BUCKET" --key "$key" --checksum-mode ENABLED --output json 2>&1) \
          && same_content "$file" "$key" "$head" && { log "created by another writer with the same content: $key"; return 0; }
        die "s3://$S3_BUCKET/$key was created by another writer with other content" ;;
      *) die "upload of $key failed: $out" ;;
    esac
  fi
  log "uploaded: $key ($size bytes)"
}
