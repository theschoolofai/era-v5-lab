#!/bin/bash
# The V5 main run (ADR 0002 §5). The same script chooses fresh start or committed resume on every attempt.
#
# V5_TRAINER modes:
#   week2 (default) Team 05's single-GPU harness/train_week2.py. Required settings:
#       V5_TRAIN_SCRIPT=/path/to/train_week2.py
#       V5_TRAIN_ARGS_FILE=/path/to/mainrun.args   # one --option=value argument per line
#   sim             Team 07's test trainer. Requires V5_SIMULATION=1; run_sim.py sets both test values explicitly.
#
# A held run continues only with a reviewed record (#1943, common/approval.py), never with flags in the argument file:
#   V5_CHANGE_APPROVAL=/path/record.json  continue from the checkpoint across exactly the changes the record lists
#   V5_ROLLBACK=/path/record.json         restore the committed step the record names (--from-step, once)
# The argument file may not set --from-step, --skip, --branch or --allow-env-change: train_week2.py takes only
# --from-step (D4), and only this script passes it. See the runbook, sections 5 and 6.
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

[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] \
  || hold "RUN_ID must begin with a letter or digit and contain only letters, digits, dots, dashes and underscores"

if [[ "$V5_TRAINER" == sim ]]; then
  [[ "${V5_SIMULATION:-}" == 1 ]] \
    || hold "V5_TRAINER=sim is test-only and also requires V5_SIMULATION=1"
  # Never let an inherited production trainer receive simulation-only flags.
  unset V5_TRAIN_SCRIPT
  export V5_DRILL_DIR="${V5_DRILL_DIR:-/s3/drills/$RUN_ID}"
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
       --watchdog-s --device --smoke --no-checkpoint --from-step --resume-approved-change)
unsupported=(--skip --branch --allow-env-change --resume-allow-change --stop-after --smoke-steps --smoke-seq-len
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

# A reviewed record continues a held run (#1943). The launcher checks it here (job_queue.py approval); the trainer
# checks a change record again against the checkpoint it restores. Every requeue reads the record again, so it
# stays where the job can read it until the job ends.
if [[ -n "${V5_CHANGE_APPROVAL:-}" && -n "${V5_ROLLBACK:-}" ]]; then
  hold "set V5_CHANGE_APPROVAL or V5_ROLLBACK, not both: a rollback restores with strict identity (D4)"
fi
if [[ -n "${V5_CHANGE_APPROVAL:-}" ]]; then
  [[ "$mode" == resume ]] || hold "V5_CHANGE_APPROVAL continues a committed checkpoint, but the start mode is $mode"
  note="$("$PY" "$QUEUE" approval --kind change --record "$V5_CHANGE_APPROVAL" --remote-root "$V5_REMOTE_ROOT" \
    --run-id "$RUN_ID" --current-job "${SLURM_JOB_ID:-}")" || hold "V5_CHANGE_APPROVAL: ${note:-no answer}"
  echo "V5 $note" >&2
  start+=(--resume-approved-change "$V5_CHANGE_APPROVAL")
fi
unset V5_ROLLBACK_ID
if [[ -n "${V5_ROLLBACK:-}" ]]; then
  [[ "$mode" == resume ]] || hold "V5_ROLLBACK restores a committed step, but the start mode is $mode"
  for arg in "${inputs[@]}"; do
    # train_week2.py refuses --from-step with --logger-factory, and every later resume of a rollback with it (D4)
    [[ "${arg%%=*}" == --logger-factory ]] && hold "V5_ROLLBACK: the argument file sets --logger-factory, and" \
      "train_week2.py refuses a rollback with it until Teams 08 and 09 agree the attempt history (D4)"
  done
  note="$("$PY" "$QUEUE" approval --kind rollback --record "$V5_ROLLBACK" --remote-root "$V5_REMOTE_ROOT" \
    --run-id "$RUN_ID" --current-job "${SLURM_JOB_ID:-}")" || hold "V5_ROLLBACK: ${note:-no answer}"
  read -r word step request _ <<< "$note"
  if [[ "$word" == from-step ]]; then
    export V5_ROLLBACK_ID="$request"           # ckpt.py keeps it in latest.json, so a requeue does not roll back again
    start+=(--from-step "$step")
    echo "V5 rollback to committed step $step (record $request)" >&2
  else
    echo "V5 $note" >&2
  fi
fi

# Keep the trainer's fresh --out separate from the per-attempt NCCL trace directory.
attempt="$out_root/$RUN_ID/$SLURM_JOB_ID.${SLURM_RESTART_COUNT:-0}"
mkdir -p "$attempt/nccl_trace" || hold "cannot create $attempt/nccl_trace"
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE="$attempt/nccl_trace/rank_"
echo "V5 main run: Team 05 trainer, start mode $mode, out $attempt/train" >&2

# 600 s is pinned for the interval and the watchdog. Retention (--keep 9) is sized for it, so changing it means
# editing docs/checkpoint_interval.md §5 (still provisional) and the retention step (C15 in the PR #819 checklist) as well.
exec "$PY" "$QUEUE" run -- --ntasks-per-node="$SLURM_NTASKS_PER_NODE" --gpus-per-task=1 -- \
  "${inputs[@]}" \
  --device cuda --run-id "$RUN_ID" --checkpoint-store "$V5_REMOTE_ROOT" \
  --checkpoint-interval-s 600 --watchdog-s 600 \
  --out "$attempt/train" "${start[@]}"
