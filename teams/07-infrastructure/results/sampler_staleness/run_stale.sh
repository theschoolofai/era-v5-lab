#!/bin/bash
# H-25 live check (run: W=<folder holding teams/> PY=<python with torch, psutil, pyyaml, nvidia-ml-py> bash run_stale.sh): sampler + watch.py + supervised trainer on one GPU. The sampler is killed twice, the trainer once.
W=${W:?folder that holds teams/}; PY=${PY:-python3}; DISK=${DISK:-/}; RUN=stale1
R=$W/run_stale; rm -rf $R; mkdir -p $R/events $R/sys $R/logs
export V5_EVENTS_DIR=$R/events RUN_ID=$RUN
T7=$W/teams/07-infrastructure
log(){ echo "$(date -u +%T.%N | cut -c1-12) $*" | tee -a $R/logs/driver.log; }
alerts(){ grep -c "\"id\": \"H-25\"" $R/logs/watch.log; }
start_sampler(){ $PY $T7/metrics/sysmon.py --run-id $RUN --out $R/sys/$RUN-sys.jsonl --events $V5_EVENTS_DIR --disk-path $DISK --interval-s 10 >> $R/logs/sysmon.log 2>&1 & SYS=$!; log "sampler started pid=$SYS"; }
wait_alerts(){ for i in $(seq 1 90); do [ "$(alerts)" -ge "$1" ] && return 0; sleep 1; done; return 1; }
$PY $T7/metrics/watch.py --events $V5_EVENTS_DIR --run $RUN --nodes 1 --interval-s 20 --every 5 > $R/logs/watch.log 2>&1 & WATCH=$!
log "watch.py pid=$WATCH (every 5 s)"
start_sampler
$PY $T7/ckpt/supervisor.py --backoff 3 --log $R/logs/supervisor.jsonl --run-url $R/shared/$RUN -- \
    $PY $T7/support/simulation/trainer/train.py --device cuda --steps 7000 --step-sleep 0.04 --interval-s 20 \
    --local-root $R/nvme --remote-root $R/shared --run-id $RUN > $R/logs/trainer.log 2>&1 & SUP=$!
sleep 45; log "alerts so far: $(alerts) (expect 0: the sampler is alive)"
log "KILL -9 sampler (1st)"; T1=$(date +%s); kill -9 $SYS
if wait_alerts 1; then log "ALERT 1 seen $(( $(date +%s) - T1 )) s after the kill"; else log "FAIL: no alert 1"; fi
start_sampler; sleep 30; log "after the sampler came back, alerts: $(alerts) (expect 1)"
P=$(pgrep -P $SUP | head -1); log "KILL -9 trainer pid=$P (a restart gap, sampler alive)"; kill -9 $P; sleep 25
log "after the trainer restart, alerts: $(alerts) (expect 1)"
log "KILL -9 sampler (2nd)"; T2=$(date +%s); kill -9 $SYS
if wait_alerts 2; then log "ALERT 2 seen $(( $(date +%s) - T2 )) s after the kill"; else log "FAIL: no alert 2"; fi
wait $SUP; log "supervisor exit=$? (job finished, sampler still dead)"
sleep 45; log "45 s after the job finished, alerts: $(alerts) (expect 2)"
kill $WATCH; wait $WATCH 2>/dev/null
log done
