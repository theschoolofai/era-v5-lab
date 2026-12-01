# B5: shared by b5_run.sh and b5_sweep.sh (sourced, not run). Each timed run gets its own folder, OUT/<name>/:
#   shards/          the --out of run_shards.py (only shard files: this is what is hashed and compared)
#   settings.txt     workers, rayon threads, cores, commit, start time
#   run.log          run_shards.py stdout
#   time.txt         run_shards.py stderr, ending with /usr/bin/time's report (wall time, peak RSS)
#   mem.txt          peak total RSS of run_shards.py and all its writers (b5_tools.py memwatch)
#   swap_before.txt, swap_after.txt   sysctl vm.swapusage: a run that swapped has no clean rate
#   shards.sha256    sha256 of every file in shards/, sorted
#   verify.txt       verify_shards.py on shards/
# Run from the era-v5-lab repository root, with the venv active.

: "${RUN_DIR:?set RUN_DIR to the pipeline run folder (with final/ and pipeline_manifest.json)}"
: "${TOKENIZER:?set TOKENIZER to the p1536 tokenizer.json}"
B5_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CORES=${CORES:-$( [ "$(uname)" = Darwin ] && sysctl -n hw.physicalcpu || nproc )}

[ -f teams/01-data-a/shards/run_shards.py ] || { echo "run from the era-v5-lab repository root"; exit 1; }
[ -f "$RUN_DIR/pipeline_manifest.json" ] && [ -d "$RUN_DIR/final" ] || { echo "$RUN_DIR has no final/ or pipeline_manifest.json"; exit 1; }
got=$(shasum -a 256 "$TOKENIZER" | cut -d' ' -f1)
[ "$got" = e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b ] || { echo "tokenizer sha256 is $got, not p1536"; exit 1; }
if [ "$(uname)" = Darwin ]; then TIME_FLAG=-l; else TIME_FLAG=-v; fi
# SPLIT=all adds --split all --validation-fraction 1.0 --validation-seed 20261101 (corpus-v1's policy: approved_inputs.json
# split_policy, written by prepare_run.py); unset, run_shards.py's default --split train.
SPLIT_ARGS=()
[ -z "${SPLIT:-}" ] || SPLIT_ARGS=(--split "$SPLIT" --validation-fraction "${VALIDATION_FRACTION:-1.0}" --validation-seed "${VALIDATION_SEED:-20261101}")

write_env() {  # write_env <file>
  {
    echo "commit: $(git rev-parse HEAD)"
    echo "git_status_porcelain (code files changed against that commit; empty = none):"
    git status --porcelain --untracked-files=no | sed 's/^/  /'
    echo "split_args: ${SPLIT_ARGS[*]:-(none: --split train)}"
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "machine: $(uname -a)"
    if [ "$(uname)" = Darwin ]; then
      echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
      echo "cores: $(sysctl -n hw.physicalcpu) ($(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null) performance + $(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null) efficiency)"
      echo "ram_bytes: $(sysctl -n hw.memsize)"
    else
      lscpu | head -20; free -b
    fi
    python -c "import sys, tokenizers, pyarrow, numpy, scipy, torch; print('python', sys.version.split()[0], 'tokenizers', tokenizers.__version__, 'pyarrow', pyarrow.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)"
    echo "run_dir: $RUN_DIR"
    echo "final_sha_of_manifest: $(shasum -a 256 "$RUN_DIR/pipeline_manifest.json" | cut -d' ' -f1)"
  } > "$1"
}

swap_now() { if [ "$(uname)" = Darwin ]; then sysctl vm.swapusage; else free -m | grep -i swap; fi; }

timed_run() {  # timed_run <name> <workers>: run_shards.py with W workers and cores/W tokenizer threads each
  local name=$1 workers=$2 d="$OUT/$1"
  local rayon=$(( CORES / workers ))
  [ "$rayon" -ge 1 ] || rayon=1
  [ ! -e "$d" ] || { echo "$d already exists: each run needs a new folder (use a new OUT)"; exit 1; }
  mkdir -p "$d"
  printf 'workers=%s\nrayon=%s\ncores=%s\nsplit=%s\ncommit=%s\nstarted=%s\n' "$workers" "$rayon" "$CORES" "${SPLIT_ARGS[*]:-train (default)}" \
    "$(git rev-parse --short HEAD)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$d/settings.txt"
  echo "== $name: --workers $workers, RAYON_NUM_THREADS=$rayon ($workers x $rayon on $CORES cores)"
  swap_now > "$d/swap_before.txt"
  RAYON_NUM_THREADS=$rayon /usr/bin/time $TIME_FLAG python -I teams/01-data-a/shards/run_shards.py \
      --input "$RUN_DIR/final" --manifest "$RUN_DIR/pipeline_manifest.json" \
      --tokenizer "$TOKENIZER" --dataset-version sample --workers "$workers" ${SPLIT_ARGS[@]+"${SPLIT_ARGS[@]}"} --out "$d/shards" \
      > "$d/run.log" 2> "$d/time.txt" &
  local pid=$!
  python3 -I "$B5_HERE/b5_tools.py" memwatch "$pid" "$d/mem.txt" &
  local watch=$!
  local rc=0
  wait "$pid" || rc=$?
  wait "$watch" || true
  swap_now > "$d/swap_after.txt"
  if [ "$rc" -ne 0 ]; then echo "$name: run_shards.py exited $rc; see $d/time.txt and $d/run.log"; exit "$rc"; fi
  echo "   $(grep -E ' real' "$d/time.txt" | tail -1 | xargs)   $(grep peak_total_rss_gib "$d/mem.txt") GiB total"
  (cd "$d/shards" && find . -type f | LC_ALL=C sort | xargs shasum -a 256) > "$d/shards.sha256"
  python -I teams/01-data-a/shards/verify_shards.py --out "$d/shards" \
      --manifest "$RUN_DIR/pipeline_manifest.json" --tokenizer "$TOKENIZER" > "$d/verify.txt" 2>&1 \
      && echo "   verify: passed" || echo "   verify: PROBLEMS, see $d/verify.txt"
}

config_run() {  # config_run <name> <workers or "" for no --workers flag>: RAYON_NUM_THREADS left unset, --no-verify, as the
  # 19 Nov pipeline called run_shards.py; verify_shards.py runs afterwards, outside the timed run (as the pipeline does)
  local name=$1 workers=$2 d="$OUT/$1"
  [ ! -e "$d" ] || { echo "$d already exists: use a new OUT"; exit 1; }
  mkdir -p "$d"
  local flag=()
  [ -z "$workers" ] || flag=(--workers "$workers")
  printf 'workers=%s\nrayon=%s\ncores=%s\nverify=after the timed run\ncommit=%s\nstarted=%s\n' "${workers:-1 (no flag)}" \
    "$( [ -z "$workers" ] && echo "$CORES (unset: tokenizers uses every core)" || echo "$(( CORES / workers > 0 ? CORES / workers : 1 )) (unset: run_shards.py sets cores // $workers)" )" "$CORES" \
    "$(git rev-parse --short HEAD)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$d/settings.txt"
  echo "== $name: ${flag[*]:-(no --workers)}, RAYON_NUM_THREADS unset, --no-verify"
  swap_now > "$d/swap_before.txt"
  env -u RAYON_NUM_THREADS /usr/bin/time $TIME_FLAG python -I teams/01-data-a/shards/run_shards.py \
      --input "$RUN_DIR/final" --manifest "$RUN_DIR/pipeline_manifest.json" \
      --tokenizer "$TOKENIZER" --dataset-version sample ${flag[@]+"${flag[@]}"} --no-verify --out "$d/shards" \
      > "$d/run.log" 2> "$d/time.txt" &
  local pid=$!
  python3 -I "$B5_HERE/b5_tools.py" memwatch "$pid" "$d/mem.txt" &
  local watch=$!
  local rc=0
  wait "$pid" || rc=$?
  wait "$watch" || true
  swap_now > "$d/swap_after.txt"
  if [ "$rc" -ne 0 ]; then echo "$name: run_shards.py exited $rc; see $d/time.txt and $d/run.log"; exit "$rc"; fi
  echo "   $(grep -E ' real' "$d/time.txt" | tail -1 | xargs)   $(grep peak_total_rss_gib "$d/mem.txt") GiB total"
  (cd "$d/shards" && find . -type f | LC_ALL=C sort | xargs shasum -a 256) > "$d/shards.sha256"
  python -I teams/01-data-a/shards/verify_shards.py --out "$d/shards" \
      --manifest "$RUN_DIR/pipeline_manifest.json" --tokenizer "$TOKENIZER" > "$d/verify.txt" 2>&1 \
      && echo "   verify (untimed): passed" || echo "   verify (untimed): PROBLEMS, see $d/verify.txt"
}

sha_diff() {  # sha_diff <a> <b> <file>: which files differ by sha256, appended to <file>
  echo "# sha256: $1 vs $2" >> "$3"
  if diff "$OUT/$1/shards.sha256" "$OUT/$2/shards.sha256" >> "$3"; then
    echo "$1 = $2: every file byte-identical" | tee -a "$3"
  else
    echo "$1 vs $2: differing files listed in $3 (shards_summary.json is expected: it records per-part seconds and peak_rss_mb)" | tee -a "$3"
  fi
  echo >> "$3"
}
