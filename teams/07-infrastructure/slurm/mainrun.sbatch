#!/bin/bash
# The V5 main run (ADR 0002 §5). The same script chooses fresh start or committed resume on every attempt.
#
# V5_TRAINER modes:
#   week2 (default) Team 05's single-GPU harness/train_week2.py. Required settings:
#       V5_TRAIN_SCRIPT=/path/to/train_week2.py
#       V5_TRAIN_ARGS_FILE=/path/to/mainrun.args   # one --option=value argument per line
#   sim             Team 07's test trainer. Requires V5_SIMULATION=1; run_sim.py sets both test values explicitly.
#
# System sampler (metrics/sysmon.py): started with the job, on by default, ended with the job. It writes
# CPU, GPU, disk and network samples every 10 s (the dashboard feed, Team 08) and the heartbeat the H-25 alert reads.
# It is best effort: a failure to start or run it is logged and never changes this job's exit code. Settings:
#   V5_SYSMON=0           turn it off (default 1)
#   V5_SYSMON_OUT_DIR     where the samples and its log go (default /var/log/v5/sys); one file <run>-node<N>.jsonl
#   V5_SYSMON_INTERVAL_S  seconds between samples (default 10; H-25 judges a node silent after 3 x this)
#   V5_SYSMON_DISK        the disk to report, the checkpoint NVMe (default /nvme)
# The same start also loads the sample file into ClickHouse with Team 08's clickhouse/watch_jsonl.py (the dashboard feed),
# under the same V5_SYSMON switch. It has no default: it starts only when both settings below are set, normally in
# /etc/v5/node.env; with either one missing the job log says so and only the sampler runs. The node needs network access
# to the ClickHouse HTTP port of the controller (runbook 13A). The watcher stops on any ClickHouse error and is not restarted.
#   V5_CLICKHOUSE_URL     the ClickHouse HTTP URL, e.g. http://<controller>:8123 (no default)
#   V5_TEAM08_DIR         Team 08's folder on the node (the one that holds clickhouse/watch_jsonl.py; no default)
# Team 08's monitors of the trainer itself (#2061), week2 path only (the simulation trainer writes no metrics.jsonl). Started with
# the job, on the node, after the checks pass, and ended with the job. Best effort like the sampler: they never change the exit code.
#   alarms/r1_rules.py   --run-dir <V5_OUT_ROOT>/<run>: the loss-spike, NaN-stop, throughput and no_new_step (stall) pages; its
#                        alarm memory is <V5_OUT_ROOT>/<run>/r1_state.json, so a restart on this node does not page again. The
#                        senders (ALARM_*, alarms/notify.py) are read from the environment: export them in /etc/v5/node.env.
#                        Without them it reports each sender as not configured and pages nobody.
#   clickhouse/watch_jsonl.py --run-id <run>: loads this attempt's train/metrics.jsonl into ClickHouse under the run's own id (not
#                        "train"), which alarms/eval_lag.py reads. Also needs V5_CLICKHOUSE_URL (below).
#   V5_TEAM08_DIR         Team 08's folder on the node (holds alarms/ and clickhouse/; no default). Unset: neither starts, said in the job log
#   V5_RUN_MONITORS=0     turn both off (default 1)
# Needs psutil and nvidia-ml-py in the venv (on the cloud nodes: in the job's container image). Without one of them it warns
# in the job log and writes fewer rows; H-25 does not alert on that, the job-log line is the only sign.
# It runs on the node that runs this script, which is the whole main run today (one node). A job on several nodes would
# need one sampler per node (srun --ntasks-per-node=1).
#
# train_week2.py does not support the documented rollback flags (--from-step, --skip, --branch) yet. The
# main-run command therefore refuses them rather than entering a crash loop; see the main-run checklist (PR #819).
#
# Team 05's current trainer is one process using one GPU. The gpu partition is node-exclusive, so this job
# reserves all 8 GPUs on one node and binds its one task to one GPU. Team 5 must accept that temporary cost or
# provide a distributed plan; see the main-run checklist (PR #819) D2.
# Time cap: this script sets no --time, and the gpu partition and the mainrun QOS set no limit, so the --signal line
# below does nothing on our own cluster. When a site or provider caps the job (sbatch --time), Slurm sends SIGUSR1 to
# this batch shell 300 s before the end. The exec at the bottom makes the wrapper (queue/job_queue.py run) this
# process; it passes SIGUSR1 to the trainer, which saves, waits for the commit and exits 75, and Slurm requeues the
# job. Without the line the cap sends SIGTERM and then SIGKILL after KillWait=30 s, too short for an evaluation plus a
# save and a commit; the job then ends TIMEOUT, which Slurm does not requeue, and the run stops until a person acts.
# 300 s = step 6.1 s + evaluation 45.4 s + save 1.4 s + commit + up to 60 s of Slurm timing (restart_cost_lab5.md §3).
# A --signal on the sbatch command line replaces this one. Give a capped job a --time of more than 300 s, or the
# warning arrives while the startup checks run.
#SBATCH --job-name=v5-mainrun
#SBATCH --account=mainrun
#SBATCH --qos=mainrun
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --open-mode=append
#SBATCH --output=/var/log/v5/logs/%x-%j.out
set -u
source /etc/v5/node.env 2>/dev/null || true
export RUN_ID="${RUN_ID:-v5main}"
export V5_EVENTS_DIR="${V5_EVENTS_DIR:-/var/log/v5/events}"
export V5_RUNS_DIR="${V5_RUNS_DIR:-/var/log/v5/runs}"
export V5_REMOTE_ROOT="${V5_REMOTE_ROOT:-/shared/ckpt}"
# Team 6 loader's index cache (#1927): node-local, kept across requeues like /nvme/ckpt. The stage config names
# it as runtime.index_cache_dir, so each node hashes each shard once, not at every start on every rank.
export G6_INDEX_CACHE_DIR="${G6_INDEX_CACHE_DIR:-/nvme/index-cache}"
export OMP_NUM_THREADS=1                       # part of the bit-equal environment (ADR 0001 §1)
export V5_DEVICE="${V5_DEVICE:-cuda}"          # node.env sets cpu in the Docker test
export MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)"
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1
V5_TRAINER="${V5_TRAINER:-week2}"
PY=/opt/venv/bin/python
QUEUE=/opt/v5/queue/job_queue.py

# Exit 78 maps to a held Slurm job. Record the reason in the log, the job comment and a job.held event (the Q-02
# monitoring counter). The event is best effort: it must never change the exit code.
hold() {
  local msg="V5 HELD (78): $*"
  echo "$msg" >&2
  scontrol update JobId="${SLURM_JOB_ID:-}" Comment="${msg//\"/\'}" >/dev/null 2>&1 || true
  "$PY" "$QUEUE" hold-event --reason "$*" >/dev/null 2>&1 || true
  exit 78
}

# The watcher (Team 08's watch_jsonl.py) follows the sampler's file and loads it into ClickHouse. It is started the same
# way (ignores USR1, own log file, ends with the wrapper) and is just as best effort. It needs no --run-id: every row
# carries the sampler's run id (<run>-sys), and a restarted watcher resumes from the last byte it loaded.
start_sysmon_watcher() {
  local file=$1 dir=$2 url="${V5_CLICKHOUSE_URL:-}" team8="${V5_TEAM08_DIR:-}"
  local script="$team8/clickhouse/watch_jsonl.py" log="$dir/watch-jsonl-$RUN_ID-job${SLURM_JOB_ID:-0}.log" ok=1
  if [[ -z "$url" ]]; then
    echo "V5 sysmon: V5_CLICKHOUSE_URL is not set: the samples are not loaded into ClickHouse (no dashboard feed)" >&2; ok=0
  fi
  if [[ -z "$team8" ]]; then
    echo "V5 sysmon: V5_TEAM08_DIR is not set: the samples are not loaded into ClickHouse (no dashboard feed)" >&2; ok=0
  elif [[ ! -f "$script" ]]; then
    echo "V5 sysmon: $script not found: the samples are not loaded into ClickHouse (no dashboard feed)" >&2; ok=0
  fi
  [[ $ok == 1 ]] || return 0
  local guard=()
  command -v setpriv >/dev/null 2>&1 && guard=(setpriv --pdeathsig TERM --)
  ( trap '' USR1
    exec ${guard[@]+"${guard[@]}"} "$PY" -I "$script" "$file" --url "$url" --poll 2 ) >>"$log" 2>&1 </dev/null &
  echo "V5 sysmon: ClickHouse watcher started (pid $!), log $log" >&2
  return 0
}

# Start the system sampler in the background (see the header). Called just before the exec of the wrapper, so a job that
# holds on a bad setting never gets one. Nothing here may fail the job: every step has a fallback and the function
# always returns 0. The sampler ignores SIGUSR1 (the "save and stop" signal is for the trainer, not for it) and keeps
# its own stdout and stderr in a log file, so it holds neither the job log nor the exit. It ends with the job: Slurm's
# process tracking does that with cgroups (the cloud nodes), but not with `linuxproc` (the Docker test cluster, where a
# requeued job left its sampler running next to the next attempt's). So it also asks the kernel for a SIGTERM when this
# process, the wrapper after the exec, ends (`setpriv --pdeathsig`; skipped where setpriv does not exist).
start_sysmon() {
  [[ "${V5_SYSMON:-1}" == 0 ]] && return 0
  local idx="${SLURM_NODEID:-0}" dir="${V5_SYSMON_OUT_DIR:-/var/log/v5/sys}"
  local log="$dir/sysmon-$RUN_ID-job${SLURM_JOB_ID:-0}.log"
  mkdir -p "$dir" 2>/dev/null || { echo "V5 sysmon: cannot create $dir; no system metrics in this attempt" >&2; return 0; }
  "$PY" -c 'import psutil' 2>/dev/null \
    || echo "V5 sysmon: psutil is not installed: no CPU, disk or network samples. H-25 does NOT alert on this (GPU rows still keep the heartbeat alive)" >&2
  "$PY" -c 'import pynvml' 2>/dev/null \
    || echo "V5 sysmon: nvidia-ml-py is not installed: no GPU samples. H-25 does NOT alert on this (CPU rows still keep the heartbeat alive)" >&2
  local guard=()
  command -v setpriv >/dev/null 2>&1 && guard=(setpriv --pdeathsig TERM --)
  ( trap '' USR1
    exec ${guard[@]+"${guard[@]}"} "$PY" /opt/v5/metrics/sysmon.py --run-id "$RUN_ID" --events "$V5_EVENTS_DIR" \
      --out "$dir/$RUN_ID-node$idx.jsonl" --node-index "$idx" --disk-path "${V5_SYSMON_DISK:-/nvme}" \
      --interval-s "${V5_SYSMON_INTERVAL_S:-10}" ) >>"$log" 2>&1 </dev/null &
  echo "V5 sysmon: started (pid $!), samples in $dir/$RUN_ID-node$idx.jsonl, log $log" >&2
  start_sysmon_watcher "$dir/$RUN_ID-node$idx.jsonl" "$dir"
  return 0
}

# Start one background helper the way the sampler is started: it ignores SIGUSR1 (that is the trainer's save-and-stop signal),
# keeps its output in its own log (first argument) and ends with the wrapper. Always returns 0.
start_best_effort() {
  local log=$1; shift
  local guard=()
  command -v setpriv >/dev/null 2>&1 && guard=(setpriv --pdeathsig TERM --)
  ( trap '' USR1
    exec ${guard[@]+"${guard[@]}"} "$@" ) >>"$log" 2>&1 </dev/null &
  return 0
}

# Team 08's monitors of the trainer (#2061; see the header). $1 is the output root, $2 this attempt's folder (its train/ is
# the trainer's --out). Called after start_sysmon, just before the exec of the wrapper. Always returns 0.
start_run_monitors() {
  [[ "${V5_RUN_MONITORS:-1}" == 0 ]] && return 0
  local out_root=$1 attempt=$2 team8="${V5_TEAM08_DIR:-}" url="${V5_CLICKHOUSE_URL:-}"
  if [[ -z "$team8" ]]; then
    echo "V5 monitors: V5_TEAM08_DIR is not set: Team 08's alarms (loss spike, NaN stop, throughput, stall) are NOT running" >&2
    return 0
  fi
  if [[ -f "$team8/alarms/r1_rules.py" ]]; then
    start_best_effort "$attempt/r1_rules.log" "$PY" -I "$team8/alarms/r1_rules.py" --run-dir "$out_root/$RUN_ID" \
      --events "$V5_EVENTS_DIR" --run-id "$RUN_ID" --state "$out_root/$RUN_ID/r1_state.json"
    echo "V5 monitors: r1_rules.py started (pid $!), log $attempt/r1_rules.log" >&2
  else
    echo "V5 monitors: $team8/alarms/r1_rules.py not found: Team 08's alarms are NOT running" >&2
  fi
  if [[ -z "$url" ]]; then
    echo "V5 monitors: V5_CLICKHOUSE_URL is not set: the trainer's metrics.jsonl is not loaded into ClickHouse" >&2
  elif [[ -f "$team8/clickhouse/watch_jsonl.py" ]]; then
    start_best_effort "$attempt/watch_jsonl.log" "$PY" -I "$team8/clickhouse/watch_jsonl.py" "$attempt/train/metrics.jsonl" \
      --run-id "$RUN_ID" --url "$url" --poll 2
    echo "V5 monitors: watch_jsonl.py started (pid $!), log $attempt/watch_jsonl.log" >&2
  else
    echo "V5 monitors: $team8/clickhouse/watch_jsonl.py not found: the trainer's metrics.jsonl is not loaded into ClickHouse" >&2
  fi
  return 0
}

[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] \
  || hold "RUN_ID must begin with a letter or digit and contain only letters, digits, dots, dashes and underscores"

if [[ "$V5_TRAINER" == sim ]]; then
  [[ "${V5_SIMULATION:-}" == 1 ]] \
    || hold "V5_TRAINER=sim is test-only and also requires V5_SIMULATION=1"
  # Never let an inherited production trainer receive simulation-only flags.
  unset V5_TRAIN_SCRIPT
  export V5_DRILL_DIR="${V5_DRILL_DIR:-/s3/drills/$RUN_ID}"
  start_sysmon
  exec "$PY" "$QUEUE" run -- --ntasks-per-node="$SLURM_NTASKS_PER_NODE" -- \
    --run-id "$RUN_ID" --remote-root "$V5_REMOTE_ROOT" --local-root /nvme/ckpt \
    --steps "${STEPS:-100000}" --interval-s "${INTERVAL_S:-1800}" \
    --watchdog-s "${WATCHDOG_S:-600}" --step-sleep "${STEP_SLEEP:-0}" --drill-dir "$V5_DRILL_DIR" \
    ${TRAIN_EXTRA:-}
fi

[[ "$V5_TRAINER" == week2 ]] || hold "V5_TRAINER must be week2 or sim, not '$V5_TRAINER'"
unset V5_DRILL_DIR V5_TEST_CRASH_BEFORE_SEAL
export V5_DEVICE=cuda
# The main run is a production run: ckpt.check_pins (ckpt.py) refuses a save or a restore whose tokenizer or dictionary
# hash is unset, but only with V5_PRODUCTION=1, and the environment manifest copies the two hashes from these variables
# (TSAI, 6 Dec). Hold before any work when a pin is missing or not a full sha256. launch.sh exports them from
# cluster.env (#1995), the one place to set them; /etc/v5/node.env is sourced above and must not set them.
export V5_PRODUCTION=1
for pin in TOKENIZER_SHA DICTIONARY_SHA; do
  [[ "${!pin:-}" =~ ^[0-9a-f]{64}$ ]] \
    || hold "$pin must be the full sha256 (64 lowercase hex characters) of the pinned tokenizer or dictionary, set in cluster.env and exported by launch.sh (now '${!pin:-unset}')"
done
export TOKENIZER_SHA DICTIONARY_SHA
[[ -z "${TRAIN_EXTRA:-}" ]] \
  || hold "TRAIN_EXTRA is simulation-only; put every reviewed Team 05 option in V5_TRAIN_ARGS_FILE"
[[ "${SLURM_NTASKS:-}" == 1 ]] \
  || hold "train_week2.py requires exactly one task (this job has ${SLURM_NTASKS:-unset})"
[[ "${SLURM_JOB_NUM_NODES:-}" == 1 ]] \
  || hold "train_week2.py requires exactly one node (this job has ${SLURM_JOB_NUM_NODES:-unset})"
[[ "${SLURM_GPUS_ON_NODE:-}" == 8 ]] \
  || hold "the exclusive gpu partition must allocate all 8 GPUs (this job has ${SLURM_GPUS_ON_NODE:-unset})"
[[ "$(basename -- "${V5_TRAIN_SCRIPT:-}")" == train_week2.py && -f "${V5_TRAIN_SCRIPT:-}" ]] \
  || hold "V5_TRAIN_SCRIPT must name Team 05's train_week2.py (now '${V5_TRAIN_SCRIPT:-}')"
[[ -r "${V5_TRAIN_ARGS_FILE:-}" ]] \
  || hold "V5_TRAIN_ARGS_FILE must name Team 05's readable main-run argument file (now '${V5_TRAIN_ARGS_FILE:-}')"

out_root="${V5_OUT_ROOT:-/var/log/v5/out}"
[[ "$out_root" == /* ]] || hold "V5_OUT_ROOT must be absolute, not '$out_root'"

# One argument per non-comment line. Keeping each line as one array element supports spaces without eval.
inputs=()
while IFS= read -r line || [[ -n "$line" ]]; do
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%"${line##*[![:space:]]}"}"
  [[ -z "$line" || "$line" == \#* ]] && continue
  [[ "$line" == --* ]] || hold "V5_TRAIN_ARGS_FILE line is not a --option argument: '$line'"
  inputs+=("$line")
done < "$V5_TRAIN_ARGS_FILE"

# These are Team 05's decisions and inputs. Requiring explicit values makes an incomplete command hold before
# allocating training work instead of crashing three times in argparse. Team 05 reviews this list in the checklist.
required=(--config --runtime --resolution --tokenizer-release --tokenizer --byte-table --heldout-data
          --heldout-sources --heldout-sha256 --heldout-report --eval-batch-tokens --seed)
missing=()
for flag in "${required[@]}"; do
  occurrences=0
  valued=0
  for arg in "${inputs[@]}"; do
    if [[ "${arg%%=*}" == "$flag" ]]; then
      occurrences=$((occurrences + 1))
      [[ "$arg" == *=?* ]] && valued=$((valued + 1))
    fi
  done
  (( occurrences == 0 || valued == 0 )) && missing+=("$flag")
  (( occurrences <= 1 )) || hold "V5_TRAIN_ARGS_FILE sets $flag more than once"
done
(( ${#missing[@]} == 0 )) || hold "V5_TRAIN_ARGS_FILE needs explicit values for: ${missing[*]}"

# mainrun.sbatch owns these invariants. The argument file is a reviewed allowlist: every accepted Team 05 option
# must use its full argparse name, so unique-prefix abbreviations cannot silently change the command.
owned=(--out --run-id --checkpoint-store --checkpoint-interval-s --checkpoint-at-start --resume --resume-committed
       --watchdog-s --device --smoke --no-checkpoint)
unsupported=(--from-step --skip --branch --allow-env-change --stop-after --smoke-steps --smoke-seq-len
             --smoke-batch-size)
# The data source is one of --train-data (a JSONL file) or --mixture-config (Team 06's MixtureLoader stage config,
# the production path; it needs --leak-check, Data A's leak_summary.json covering the loader's shards). Checked below.
# --duplicate-rows: the final dictionary's duplicate_rows.tsv, when --byte-table is its plain byte table folder.
value_optional=(--lr --logger-factory --expert-load-every --train-data --mixture-config --leak-check --duplicate-rows)
boolean_optional=(--consolidate-step-checks --no-consolidate-step-checks)
optional=("${value_optional[@]}" "${boolean_optional[@]}")
allowed=("${required[@]}" "${optional[@]}")
for flag in "${optional[@]}"; do
  occurrences=0
  for arg in "${inputs[@]}"; do
    [[ "${arg%%=*}" == "$flag" ]] && occurrences=$((occurrences + 1))
  done
  (( occurrences <= 1 )) || hold "V5_TRAIN_ARGS_FILE sets $flag more than once"
done
boolean_count=0
for arg in "${inputs[@]}"; do
  for flag in "${boolean_optional[@]}"; do
    [[ "${arg%%=*}" == "$flag" ]] && boolean_count=$((boolean_count + 1))
  done
done
(( boolean_count <= 1 )) || hold "choose only one of --consolidate-step-checks and --no-consolidate-step-checks"
for arg in "${inputs[@]}"; do
  name="${arg%%=*}"
  for flag in "${owned[@]}"; do
    [[ "$flag" == "$name"* ]] && hold "'$arg' may not override mainrun.sbatch's $flag"
  done
  for flag in "${unsupported[@]}"; do
    [[ "$flag" == "$name"* ]] && hold "train_week2.py main runs do not support $flag"
  done
  exact=0
  for flag in "${allowed[@]}"; do
    [[ "$name" == "$flag" ]] && exact=1
  done
  if (( exact == 0 )); then
    for flag in "${allowed[@]}"; do
      [[ "$flag" == "$name"* ]] && hold "'$arg' abbreviates reviewed option $flag; spell every option in full"
    done
    hold "'$arg' is not an approved train_week2.py main-run option; Team 05 must review the allowlist"
  fi
  for flag in "${value_optional[@]}"; do
    [[ "$name" == "$flag" && "$arg" != *=?* ]] && hold "$flag requires a non-empty --option=value argument"
  done
  for flag in "${boolean_optional[@]}"; do
    [[ "$name" == "$flag" && "$arg" != "$flag" ]] && hold "$flag is a bare switch and does not take a value"
  done
done
has_train=0; has_mixture=0; has_leak=0
for arg in "${inputs[@]}"; do
  case "${arg%%=*}" in
    --train-data) has_train=1 ;;
    --mixture-config) has_mixture=1 ;;
    --leak-check) has_leak=1 ;;
  esac
done
(( has_train + has_mixture == 1 )) \
  || hold "V5_TRAIN_ARGS_FILE must set exactly one of --train-data and --mixture-config (Team 06's loader)"
(( has_mixture == 0 || has_leak == 1 )) \
  || hold "--mixture-config needs --leak-check (Data A's leak_summary.json covering the loader's shards; train_week2.py refuses to start without it)"
(( has_leak == 0 || has_mixture == 1 )) \
  || hold "--leak-check goes with --mixture-config; a --train-data run uses the trainer's own held-out overlap check"

export V5_TRAIN_SCRIPT                         # job_queue.py reads this when its process starts
export PYTHONPATH="/opt/v5${PYTHONPATH:+:$PYTHONPATH}"

# Read the shared store before choosing a start mode. Any read error holds; it never guesses "fresh".
mode="$("$PY" "$QUEUE" start-mode --remote-root "$V5_REMOTE_ROOT" --run-id "$RUN_ID")" \
  || hold "cannot determine the start mode from $V5_REMOTE_ROOT; check the store, then release the job"
case "$mode" in
  fresh) start=(--checkpoint-at-start) ;;
  resume) start=(--resume-committed) ;;
  claimed_only)
    # A claim with no commit: the earlier attempt stopped before its first commit (D3). Ask Slurm whether the job
    # that made the claim has ended (job_queue.py claim-owner). Ended (including this job's own earlier restart):
    # start over with --checkpoint-at-start. Since #826 train_week2.py reads candidates(), claims, reads candidates()
    # again, and exits 78 ("use --resume-committed") if a commit appeared meanwhile. Running, pending, no record,
    # an sacct error or a claim that names no job is "not confirmed": hold (78), and never start over a live claim.
    owner="$("$PY" "$QUEUE" claim-owner --remote-root "$V5_REMOTE_ROOT" --run-id "$RUN_ID" \
      --current-job "${SLURM_JOB_ID:-}")" \
      || hold "$V5_REMOTE_ROOT/$RUN_ID has a claim but no committed checkpoint, and the earlier job is not" \
        "confirmed ended (${owner:-no answer from claim-owner}); confirm in sacct that it has ended, then release" \
        "the job; nothing was committed"
    echo "V5 claim without a commit in $V5_REMOTE_ROOT/$RUN_ID: $owner; starting over with --checkpoint-at-start" >&2
    start=(--checkpoint-at-start) ;;
  *) hold "job_queue.py start-mode returned '$mode'" ;;
esac

# Keep the trainer's fresh --out separate from the per-attempt NCCL trace directory.
attempt="$out_root/$RUN_ID/$SLURM_JOB_ID.${SLURM_RESTART_COUNT:-0}"
mkdir -p "$attempt/nccl_trace" || hold "cannot create $attempt/nccl_trace"
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE="$attempt/nccl_trace/rank_"
echo "V5 main run: Team 05 trainer, start mode $mode, out $attempt/train" >&2

start_sysmon
start_run_monitors "$out_root" "$attempt"
# 600 s is pinned for the interval and the watchdog. Retention (--keep 9) is sized for it, so changing it means
# editing docs/checkpoint_interval.md §5 (still provisional) and the retention step (C15 in the PR #819 checklist) as well.
exec "$PY" "$QUEUE" run -- --ntasks-per-node="$SLURM_NTASKS_PER_NODE" --gpus-per-task=1 -- \
  "${inputs[@]}" \
  --device cuda --run-id "$RUN_ID" --checkpoint-store "$V5_REMOTE_ROOT" \
  --checkpoint-interval-s 600 --watchdog-s 600 \
  --out "$attempt/train" "${start[@]}"
