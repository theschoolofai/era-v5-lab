#!/bin/bash
# STEP 1 (free; from the repository root of the pinned code). One sealed queue per queued pack, 8 at a time.
# env: PY, CAPS (abs path of the caps file), PILOT_LEDGER (abs path), JOBS (default 8), HERE (folder of make_queue_one.sh),
#      EXCLUDE_FILE (optional: lines "pack<TAB>reason", the DELIBERATE exclusions; a queued pack that is neither built nor listed there fails the build)
# Output: out/control/<pack>/..., out/control/PACKS.txt, out/control/RESULT.txt, out/control/PILOT_PACKS.txt, out/control.tgz (only when nothing is missing)
# A pack counts as built only when THIS run printed its own success line (`<pack> N parts`); old files never count and each queued pack's folder is removed first. Exit 0 only when every queued pack is built or deliberately excluded. A refused helper makes this script fail and leaves no control.tgz (FL-002).
set -uo pipefail
: "${PY:?}" "${CAPS:?}" "${PILOT_LEDGER:?}"; HERE=${HERE:-$(dirname "$0")}; MATERIALIZE=${MATERIALIZE-1}; case "${MATERIALIZE:-}" in 1|yes|true) MATERIALIZE=1;; ""|0|no|false) MATERIALIZE=;; *) echo "refused: MATERIALIZE must be 1, yes, true, 0, no, false or empty (got '${MATERIALIZE}')" >&2; exit 2;; esac; export PY CAPS PILOT_LEDGER MATERIALIZE   # one convention in every script (Data A review). ROOT-001: every pack is bounded by its cap unless MATERIALIZE=0 (tests only)
mkdir -p out/control; Q=$(mktemp); trap 'rm -f "$Q"' EXIT
"$PY" -I -c "
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    if r['queued'] == 'yes':
        if not (r['pack_id'] or '').strip(): sys.exit('a queued row has no pack_id')
        print(r['pack_id'].strip())" "$CAPS" > "$Q" || { echo "QUEUES_INCOMPLETE: the caps file cannot be read"; exit 1; }
[ -s "$Q" ] || { echo "QUEUES_INCOMPLETE: the caps file queues no pack"; exit 1; }
rm -f out/control.tgz out/control/RESULT.txt
while read -r p; do rm -rf "out/control/$p"; done < "$Q"   # Data A review: an old valid bundle never stands in for this request; every queued pack is rebuilt from nothing
xargs -P ${JOBS:-8} -I{} bash "$HERE/make_queue_one.sh" {} < "$Q" | tee out/control/RESULT.txt
pstat=("${PIPESTATUS[@]}")   # a killed helper or a tee failure is seen here; the per-pack success line below decides which packs are built
[ "${pstat[1]:-0}" -eq 0 ] || { echo "QUEUES_INCOMPLETE: the result log could not be written"; exit 1; }
: > out/control/PILOT_PACKS.txt
excluded=$(mktemp); [ -n "${EXCLUDE_FILE:-}" ] && cut -f1 "$EXCLUDE_FILE" > "$excluded" || : > "$excluded"
unknown=$(grep -v '^[[:space:]]*$' "$excluded" | grep -vxFf "$Q" || true)    # a typo in an exclusion must not ship the pack it meant to hold back
if [ -n "$unknown" ]; then echo "QUEUES_INCOMPLETE: the exclusion file names pack(s) that are not queued rows of the caps file: $(echo $unknown)"; rm -f "$excluded"; exit 1; fi
: > out/control/PACKS.txt; missing=0
while read -r p; do
  if grep -qxF "$p" "$excluded"; then echo "excluded on purpose: $p"; rm -rf "out/control/$p"   # an exclusion wins even when the pack could be built: it is neither listed nor shipped
  elif awk -v p="$p" '$1==p && $2 ~ /^[0-9]+$/ && $3=="parts"{f=1} END{exit !f}' out/control/RESULT.txt && [ -s "out/control/$p/queue.jsonl" ] && [ -s "out/control/$p/queue.jsonl.admission.json" ] && [ -s "out/control/$p/verify_sample.json" ] && ! grep -q "^REFUSED $p:" out/control/RESULT.txt; then echo "$p" >> out/control/PACKS.txt
  else echo "MISSING $p" ; missing=$((missing + 1)); fi
done < "$Q"
rm -f "$excluded"
echo "queues built: $(wc -l < out/control/PACKS.txt | tr -d ' ') of $(wc -l < "$Q" | tr -d ' ')"
if [ "$missing" -ne 0 ]; then echo "QUEUES_INCOMPLETE: $missing queued pack(s) neither built nor deliberately excluded"; exit 1; fi
tar -czf out/control.tgz -C out control && ls -l out/control.tgz && echo QUEUES_COMPLETE
