#!/usr/bin/env bash
# Team 6 PR #996: independent loader checks against pinned Team 6 PR #991.
# Run from within your local era-v5-lab Git checkout on macOS.
set -u

PIN=adb14dc784f8de05f7181963b434072807d22b1d
OUT="${HOME}/Downloads/g6-w5-review-results"
mkdir -p "$OUT"

if ! git rev-parse --show-toplevel >/dev/null 2>&1; then
  echo 'ERROR: run inside your local git checkout' >&2
  exit 2
fi

# Use a separate worktree so your current branch and uncommitted changes stay untouched.
git fetch https://github.com/vaibh27/era-v5-lab.git "$PIN" || exit 2
WORKTREE=$(mktemp -d "${TMPDIR:-/tmp/}g6-w5-review.XXXXXX") || exit 2
rmdir "$WORKTREE"
git worktree add --detach "$WORKTREE" "$PIN" || exit 2
printf 'Worktree: %s\n' "$WORKTREE"

cd "$WORKTREE/teams/06-performance" || exit 2
export PYTHONPATH="$PWD"
{
  printf 'commit: '; git rev-parse HEAD
  printf 'date: '; date -u '+%Y-%m-%dT%H:%M:%SZ'
  python -V
  python - <<'PY'
for name in ('torch', 'pytest', 'numpy', 'yaml'):
    try:
        module = __import__(name)
        print(f'{name}: {getattr(module, "__version__", "available")}')
    except Exception as exc:
        print(f'{name}: UNAVAILABLE ({exc})')
PY
} > "$OUT/environment.txt" 2>&1

set +e
python -m pytest correctness/test_mixture_*.py -q -rs > "$OUT/pytest.log" 2>&1
TEST_EXIT=$?
python jobs/mixture_proofs.py \
  --synthetic "$OUT/synthetic-shards" \
  --out "$OUT/proof-output" > "$OUT/proof-command.log" 2>&1
PROOF_EXIT=$?
set -e

{
  printf 'pinned_loader_commit=%s\n' "$PIN"
  printf 'pytest_exit=%s\n' "$TEST_EXIT"
  printf 'proof_exit=%s\n' "$PROOF_EXIT"
  for file in "$OUT/environment.txt" "$OUT/pytest.log" "$OUT/proof-command.log" "$OUT/proof-output/proofs.json"; do
    if [ -f "$file" ]; then
      shasum -a 256 "$file"
    else
      printf 'NOT CREATED: %s\n' "$file"
    fi
  done
} | tee "$OUT/results.txt"

printf '\nRecent pytest output:\n'; tail -n 12 "$OUT/pytest.log"
printf '\nRecent proof output:\n'; tail -n 12 "$OUT/proof-command.log"
printf '\nResults folder: %s\n' "$OUT"
printf 'Your original Git branch was not changed.\n'
