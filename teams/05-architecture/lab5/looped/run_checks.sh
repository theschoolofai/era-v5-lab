#!/usr/bin/env bash
# Runs the looped-arm checks in a scratch copy of the base commit with harness_loop.patch applied.
# Nothing in this repository is edited and nothing is written next to it, except that --planted rewrites
# lab5/looped/planted_bugs_results.txt (see below).
#
#   bash teams/05-architecture/lab5/looped/run_checks.sh [--planted] [--keep]
#
# --planted  after the checks, run planted_bugs.py (29 planted bugs, one at a time) on the scratch tree and write
#            lab5/looped/planted_bugs_results.txt
# --keep     keep the scratch folder and print its path
# PYTHON     the interpreter (default: python); it needs torch, numpy, pyyaml and pytest.
#
# Steps: git archive of BASE (teams/05-architecture and the three teams its tests read) -> an untouched copy (base/) and
# a patched copy (patched/) -> git apply harness_loop.patch to patched/ -> arms/*.yaml to configs/arms/looped/ ->
# the looped checks to tests/ -> pytest on those four files, with LOOPED_BASE_TREE pointing at base/ so the
# switches-off check compares live against the base commit, in fresh interpreters.
set -euo pipefail

BASE=1712677c401dbc0f0700a33c95fc368abb72626b
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
PY=${PYTHON:-python}
PLANTED=0
KEEP=0
for arg in "$@"; do
  case "$arg" in
    --planted) PLANTED=1 ;;
    --keep) KEEP=1 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

git -C "$REPO" cat-file -e "$BASE^{commit}" 2>/dev/null || {
  echo "commit $BASE is not in this clone: fetch upstream main first (git fetch upstream)" >&2
  exit 2
}

SCR=$(mktemp -d "${TMPDIR:-/tmp}/looped-checks.XXXXXX")
cleanup() { if [ "$KEEP" = 1 ]; then echo "scratch tree kept at $SCR"; else rm -rf "$SCR"; fi; }
trap cleanup EXIT

mkdir "$SCR/base"
git -C "$REPO" archive "$BASE" teams/05-architecture teams/04-ke2 teams/07-infrastructure teams/08-monitoring | tar -x -C "$SCR/base"
cp -R "$SCR/base" "$SCR/patched"
T="$SCR/patched/teams/05-architecture"
(cd "$SCR/patched" && git apply --check "$HERE/harness_loop.patch" && git apply "$HERE/harness_loop.patch")
mkdir -p "$T/configs/arms/looped"
cp "$HERE"/arms/*.yaml "$T/configs/arms/looped/"
cp "$HERE"/tests/*.py "$T/tests/"

export LOOPED_BASE_TREE="$SCR/base/teams/05-architecture"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=
cd "$SCR/patched"
"$PY" -m pytest -p no:cacheprovider -q -rfEs \
  teams/05-architecture/tests/looped_arms_check.py \
  teams/05-architecture/tests/looped_switches_off_check.py \
  teams/05-architecture/tests/looped_resume_check.py

if [ "$PLANTED" = 1 ]; then
  "$PY" "$HERE/planted_bugs.py" "$SCR/patched"
fi
