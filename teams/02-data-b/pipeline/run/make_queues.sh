#!/bin/bash
# STEP 1 (free; from the repository root of the pinned code). One sealed queue per queued pack, 8 at a time.
# env: PY, CAPS (abs path of the caps file), PILOT_LEDGER (abs path), JOBS (default 8), HERE (folder of make_queue_one.sh),
#      EXCLUDE_FILE (optional: lines "pack<TAB>reason", the DELIBERATE exclusions; a queued pack that is neither built nor listed there fails the build)
# Output: out/control/<pack>/..., out/control/PACKS.txt, out/control/RESULT.txt, out/control/PILOT_PACKS.txt, out/control.tgz (only when nothing is missing)
# Exit 0 only when every queued pack is built or deliberately excluded. A refused helper makes this script fail and leaves no control.tgz (FL-002).
set -uo pipefail
: "${PY:?}" "${CAPS:?}" "${PILOT_LEDGER:?}"; HERE=${HERE:-$(dirname "$0")}; MATERIALIZE=${MATERIALIZE-1}; [ "$MATERIALIZE" = 0 ] && MATERIALIZE=; export PY CAPS PILOT_LEDGER MATERIALIZE   # ROOT-001: every pack is bounded by its cap unless MATERIALIZE=0 (tests only)
mkdir -p out/control; Q=$(mktemp); trap 'rm -f "$Q"' EXIT
"$PY" -I -c "
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    if r['queued'] == 'yes': print(r['pack_id'])" "$CAPS" > "$Q" || { echo "QUEUES_INCOMPLETE: the caps file cannot be read"; exit 1; }
[ -s "$Q" ] || { echo "QUEUES_INCOMPLETE: the caps file queues no pack"; exit 1; }
rm -f out/control.tgz
xargs -P ${JOBS:-8} -I{} bash "$HERE/make_queue_one.sh" {} < "$Q" | tee out/control/RESULT.txt
: > out/control/PILOT_PACKS.txt
excluded=$(mktemp); [ -n "${EXCLUDE_FILE:-}" ] && cut -f1 "$EXCLUDE_FILE" > "$excluded" || : > "$excluded"
: > out/control/PACKS.txt; missing=0
while read -r p; do
  if [ -s "out/control/$p/queue.jsonl" ] && [ -s "out/control/$p/queue.jsonl.admission.json" ] && [ -s "out/control/$p/verify_sample.json" ] && ! grep -q "^REFUSED $p:" out/control/RESULT.txt; then echo "$p" >> out/control/PACKS.txt
  elif grep -qxF "$p" "$excluded"; then echo "excluded on purpose: $p"
  else echo "MISSING $p" ; missing=$((missing + 1)); fi
done < "$Q"
rm -f "$excluded"
echo "queues built: $(wc -l < out/control/PACKS.txt | tr -d ' ') of $(wc -l < "$Q" | tr -d ' ')"
if [ "$missing" -ne 0 ]; then echo "QUEUES_INCOMPLETE: $missing queued pack(s) neither built nor deliberately excluded"; exit 1; fi
tar -czf out/control.tgz -C out control && ls -l out/control.tgz && echo QUEUES_COMPLETE
