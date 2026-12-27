#!/usr/bin/env bash
# read_shards_strict.py before (OLD, the reader at c0a02563) and after (this commit) on real shards, and on copies of them
# with one shard's .bin lost. Run from the repo root:
#   SAMPLE_1PCT_SHARDS=... LOCAL_5PACK_SHARDS=... STREAMED_OUTS="... ..." OLD=... WORK=<an empty scratch folder> bash .../scripts/real_shards.sh
# A copy is a folder of links to every file of the shard folder; the files of the case are then removed or replaced.
set -euo pipefail
NEW=teams/01-data-a/shards/read_shards_strict.py
ARGS=(--dictionary-sha256 e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b --vocab 131072)

run() {   # label folder: both readers on the folder, their summaries, times and the lines only one of them prints
  for v in old new; do
    s=$NEW; [ "$v" = old ] && s=$OLD
    { /usr/bin/time -p python3 -I -B "$s" "$2" "${ARGS[@]}" > "$WORK/$1.$v.out"; } 2> "$WORK/$1.$v.time" || true
  done
  echo "== $1"
  echo "before: $(tail -n 1 "$WORK/$1.old.out")  real $(awk '/^real/ {print $2}' "$WORK/$1.old.time") s"
  echo "after:  $(tail -n 1 "$WORK/$1.new.out")  real $(awk '/^real/ {print $2}' "$WORK/$1.new.time") s"
  if cmp -s "$WORK/$1.old.out" "$WORK/$1.new.out"; then
    echo "output byte for byte the same: yes"
  else
    echo "lines only before:"; comm -23 <(sort "$WORK/$1.old.out") <(sort "$WORK/$1.new.out") | sed 's/^/  /'
    echo "lines only after:";  comm -13 <(sort "$WORK/$1.old.out") <(sort "$WORK/$1.new.out") | sed 's/^/  /'
  fi
  echo
}

copy() {  # name folder: links to every file of the folder
  mkdir "$WORK/$1"
  for f in "$2"/*; do ln -s "$f" "$WORK/$1/"; done
}

run sample_1pct "$SAMPLE_1PCT_SHARDS"
run local_5pack "$LOCAL_5PACK_SHARDS"
for o in ${STREAMED_OUTS:-}; do   # out folders of streamed runs: one folder a part, with minhash/ and parts/ JSON beside the shards
  run "streamed_$(basename "$(dirname "$o")")" "$o"
done

S=cadj-commits-train-000000
copy manifest_without_payload_sha256 "$SAMPLE_1PCT_SHARDS"   # review case 1: .bin and .idx.npy lost, the manifest kept without payload_sha256
d=$WORK/manifest_without_payload_sha256
rm "$d/$S.bin" "$d/$S.idx.npy" "$d/$S.json"
python3 -I -c 'import json, sys; m = json.load(open(sys.argv[1])); m.pop("payload_sha256"); print("kept schema_version", m["schema_version"], "without payload_sha256"); json.dump(m, open(sys.argv[2], "w"), indent=2)' \
  "$SAMPLE_1PCT_SHARDS/$S.json" "$d/$S.json"
run manifest_without_payload_sha256 "$d"

copy corrupt_manifest_with_idx "$SAMPLE_1PCT_SHARDS"         # review case 2: .bin lost, the manifest cut in half, the .idx.npy kept
d=$WORK/corrupt_manifest_with_idx
rm "$d/$S.bin" "$d/$S.json"
head -c $(( $(wc -c < "$SAMPLE_1PCT_SHARDS/$S.json") / 2 )) "$SAMPLE_1PCT_SHARDS/$S.json" > "$d/$S.json"
run corrupt_manifest_with_idx "$d"

bins=("$LOCAL_5PACK_SHARDS"/*.bin)
L=$(basename "${bins[0]}" .bin)
copy bin_and_manifest_lost "$LOCAL_5PACK_SHARDS"             # the writer's other four files of one shard left, its .bin and manifest lost
d=$WORK/bin_and_manifest_lost
rm "$d/$L.bin" "$d/$L.json"
run bin_and_manifest_lost "$d"
