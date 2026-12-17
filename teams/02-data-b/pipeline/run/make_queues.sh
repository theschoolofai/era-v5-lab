#!/bin/bash
# STEP 1 (free; from the repository root of the pinned code). One sealed queue per queued pack, 8 at a time.
# env: PY, CAPS (abs path of the caps file), PILOT_LEDGER (abs path), JOBS (default 8), HERE (folder of make_queue_one.sh)
# Output: out/control/<pack>/..., out/control/PACKS.txt, out/control/PILOT_PACKS.txt (empty: no PILOT rows), out/control.tgz
set -uo pipefail
: "${PY:?}" "${CAPS:?}" "${PILOT_LEDGER:?}"; HERE=${HERE:-$(dirname "$0")}; export PY CAPS PILOT_LEDGER
mkdir -p out/control
"$PY" -I -c "
import csv, sys
for r in csv.DictReader(open(sys.argv[1])):
    if r['queued'] == 'yes': print(r['pack_id'])" "$CAPS" > /tmp/queued_packs.txt
xargs -P ${JOBS:-8} -I{} bash "$HERE/make_queue_one.sh" {} < /tmp/queued_packs.txt | tee out/control/RESULT.txt
: > out/control/PILOT_PACKS.txt
while read -r p; do [ -s out/control/$p/queue.jsonl ] && echo $p; done < /tmp/queued_packs.txt > out/control/PACKS.txt
echo "queues built: $(wc -l < out/control/PACKS.txt) of $(wc -l < /tmp/queued_packs.txt)"
tar -czf out/control.tgz -C out control; ls -l out/control.tgz
