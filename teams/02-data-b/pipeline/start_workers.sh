#!/bin/bash
# Start N stream_v1 workers on one node, each with its own --work folder and a distinct --worker-id (part claims keep them off each other's parts). KE2, 4 Dec 2026.
# usage:  start_workers.sh start N | stop | status       (run from the repository root)
# env (required for start): QUEUE STORE WORK_ROOT STAGES_TEMPLATE  DICT_DIR  ENCODER  DATASET_VERSION  BYTE_TABLE_DIR  BYTE_TABLE_SHA256 (the plain byte table folder of the dictionary and the sha256 of its byte_table.sha256, the pair in teams/06-performance/configs/mixture/byte_table_pins.json: no defaults)   (RUN and DICTIONARY_SHA256 default to the run of record and the final indic3 dictionary sha (12940dda); an env value overrides)
# STORE must hold /corpus/shared/ (public sources, WORKER_CLASS=shared, the default) or /corpus/private/ (tsai-only, WORKER_CLASS=tsai-only) in its path: the R9 store guard refuses a queue part of the other class. make-queue --source-list takes each pack's class from source_list_v1.csv.
# env (optional):  WORKER_CLASS (shared|tsai-only, default shared)  VCPU (default: nproc)  PREFIX (worker id prefix, default the host name)  LOG_DIR (default $WORK_ROOT/logs)  CLAIM_TTL  IDLE_SHUTDOWN  DRY=1 (pass --dry-run --show-commands: nothing runs)
# The encoder threads per worker are VCPU / N (at least 1). The stages file is written once per node from STAGES_TEMPLATE with the <...> values filled.
set -euo pipefail
cmd=${1:?usage: start_workers.sh start N | stop | status}
WORK_ROOT=${WORK_ROOT:?}
# clean_job.py writes only under ./out/ of the repository (it stops with 'output must be a named subfolder of ./out/'), so every worker folder must be below <repo>/out: WORK_ROOT=out/stream-work (repo relative) or an absolute path under <repo>/out
case "$WORK_ROOT" in out/*|"$(pwd)"/out/*) ;; *) echo "WORK_ROOT $WORK_ROOT must be below ./out of the repository (run from the repository root): clean_job.py refuses any other output folder" >&2; exit 2;; esac
LOG_DIR=${LOG_DIR:-$WORK_ROOT/logs}; mkdir -p "$LOG_DIR"
case $cmd in
  start)
    N=${2:?usage: start_workers.sh start N}
    : "${RUN:=teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record}" "${DICTIONARY_SHA256:=12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584}"   # defaults: the v1.4 run of record (7 Dec 2026; the v1.3 one is Team 1, #1382: cfg/clean.json v1.3 with minhash, next to pipeline_manifest.json) and the final indic3 dictionary sha (12940dda)
: "${QUEUE:?}" "${STORE:?}" "${STAGES_TEMPLATE:?}" "${RUN:?}" "${DICT_DIR:?}" "${ENCODER:?}" "${DICTIONARY_SHA256:?}" "${DATASET_VERSION:?}" "${BYTE_TABLE_DIR:?set BYTE_TABLE_DIR (the plain byte table folder)}" "${BYTE_TABLE_SHA256:?set BYTE_TABLE_SHA256 (the pin of its byte_table.sha256)}"
    WORKER_CLASS=${WORKER_CLASS:-shared}
    # the done markers pin the commit of the code that runs; a bundle has no .git, so teams/BUNDLE_COMMIT (written by the bundle build) is used, or SCRIPT_COMMIT (40 hex) from the environment
    [ -z "${SCRIPT_COMMIT:-}" ] && [ -f teams/BUNDLE_COMMIT ] && SCRIPT_COMMIT=$(cat teams/BUNDLE_COMMIT)
    VCPU=${VCPU:-$(nproc)}; T=$(( VCPU / N )); [ "$T" -ge 1 ] || T=1
    PREFIX=${PREFIX:-$(hostname -s)}
    STAGES=$WORK_ROOT/stages_$PREFIX.json
    sed -e "s#<RUN>#$RUN#g; s#<DICT_DIR>#$DICT_DIR#g; s#<ENCODER_BINARY>#$ENCODER#g; s#<THREADS>#$T#g; s#<BYTE_TABLE_DIR>#$BYTE_TABLE_DIR#g; s#<BYTE_TABLE_SHA256>#$BYTE_TABLE_SHA256#g; s#<DICTIONARY_SHA256>#$DICTIONARY_SHA256#g; s#<corpus version, e.g. corpus-v1>#$DATASET_VERSION#g" "$STAGES_TEMPLATE" > "$STAGES"
    if grep -q '<[A-Za-z_]*>' <(python3 -c "import json,sys;print(' '.join(a for s in json.load(open(sys.argv[1]))['stages'] for a in s['cmd']))" "$STAGES"); then echo "unfilled <...> value left in $STAGES" >&2; exit 1; fi
    for i in $(seq 1 "$N"); do
      id=$PREFIX-w$i; work=$WORK_ROOT/$id; mkdir -p "$work"
      # one live process per worker id and work folder: a second one would share the claims and the folder (LD-001); stream_v1 also refuses it
      if [ -f "$LOG_DIR/$id.pid" ] && kill -0 "$(cat "$LOG_DIR/$id.pid")" 2>/dev/null; then echo "worker $id is already running (pid $(cat "$LOG_DIR/$id.pid")): not starting a second one; run '$0 stop' first" >&2; exit 2; fi
      extra=(); [ -n "${CLAIM_TTL:-}" ] && extra+=(--claim-ttl "$CLAIM_TTL"); [ -n "${IDLE_SHUTDOWN:-}" ] && extra+=(--idle-shutdown "$IDLE_SHUTDOWN"); [ "${DRY:-0}" = 1 ] && extra+=(--dry-run --show-commands)
      nohup python3 -I teams/02-data-b/pipeline/stream_v1.py run --queue "$QUEUE" --stages "$STAGES" --store "$STORE" --worker-class "$WORKER_CLASS" ${SCRIPT_COMMIT:+--script-commit "$SCRIPT_COMMIT"} --work "$work" --worker-id "$id" "${extra[@]}" > "$LOG_DIR/$id.log" 2>&1 &
      echo $! > "$LOG_DIR/$id.pid"; echo "started $id pid $! (encoder threads $T)"
    done ;;
  stop)   for f in "$LOG_DIR"/*.pid; do [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null && echo "stopped $(basename "$f" .pid)" || true; done ;;
  status) for f in "$LOG_DIR"/*.pid; do [ -f "$f" ] && { p=$(cat "$f"); if kill -0 "$p" 2>/dev/null; then echo "$(basename "$f" .pid) pid $p RSS_MB $(( $(awk '/VmRSS/{print $2}' /proc/$p/status) / 1024 ))"; else echo "$(basename "$f" .pid) not running"; fi; } || true; done ;;
  *) echo "usage: start_workers.sh start N | stop | status" >&2; exit 2 ;;
esac
