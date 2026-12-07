#!/usr/bin/env bash
# T01 preflight on cleaner v1.4 (pin 5589d8f4, #1558), run once after the pin move. The v1.3 preflight (jobs/logs/2026-12-05-r6-preflight)
# is kept as it was. From the repository root:
#   PY=<python with tree-sitter 0.26.0 and tree-sitter-language-pack 1.22.1> PACKS=<folder with the 38 sample pack Parquets> \
#     bash teams/01-data-a/jobs/logs/2026-12-07-v14-preflight/run_preflight.sh
# Writes into this folder. Local paths in the outputs are replaced by <repo>, <packs>, <python> and <tmp>.
# ONLY=config reruns only the configuration checks (pin_and_config.txt) and check_harm.py on the stored harm_v1_3_v1_4.json
# (harm_check.txt), for a configuration change that needs no harm rerun (#1582); PACKS is not needed then, and the other outputs stay.
# Exits non-zero when any check fails: pipefail makes a pipe through scrub carry the exit status of the check, not of sed.
set -u -o pipefail
: "${PY:?set PY}"
ONLY=${ONLY:-}
[ "$ONLY" = config ] || : "${PACKS:?set PACKS}"
PACKS=${PACKS:-/nonexistent-packs}
REPO=$(git rev-parse --show-toplevel)
REL=teams/01-data-a/jobs/logs/2026-12-07-v14-preflight
OUT="$REPO/$REL"
TMP=$(mktemp -d)
PYDIR=$(cd "$(dirname "$PY")/.." && pwd)
cd "$REPO"
scrub() { sed -e "s|$REPO|<repo>|g" -e "s|$PACKS|<packs>|g" -e "s|$PYDIR|<python>|g" -e "s|$TMP|<tmp>|g"; }
status=0

if [ "$ONLY" != config ]; then
{
  echo "commit:   $(git rev-parse HEAD) (the checked-out commit; the README names the upstream main commit it is based on)"
  echo "tree:     $(git status --porcelain -- . ":!$REL" | wc -l | tr -d ' ') changed files outside this folder"
  git status --porcelain -- . ":!$REL" | sed 's/^/          /'
  echo "python:   $("$PY" -c 'import sys; print(sys.version.split()[0])')"
  "$PY" - <<'EOF' || status=1
import importlib.metadata as m
for name in ("tree-sitter", "tree-sitter-language-pack", "pyarrow", "ftfy", "pytest", "numpy", "pandas", "regex", "tokenizers", "torch"):
    print(f"{name + ':':27s}{m.version(name)}")
from tree_sitter_language_pack import get_parser
langs = ["python", "javascript", "go", "java", "c", "cpp", "rust", "ruby", "php", "bash"]
[get_parser(lang) for lang in langs]
print("tree-sitter parsers load for:", ", ".join(langs))
EOF
  echo "platform: $(uname -sm)"
} > "$OUT/environment.txt" 2>&1

# the inputs: the 38 sample packs, the same bytes as the R6 and v1.3 preflight inputs
(cd "$PACKS" && shasum -a 256 *.parquet) > "$OUT/input_packs.sha256" || status=1
if cmp -s <(sort "$OUT/input_packs.sha256") <(sort teams/01-data-a/jobs/logs/2026-12-05-r6-preflight/input_packs.sha256); then
  echo "packs: $(wc -l < "$OUT/input_packs.sha256" | tr -d ' '), the same as the v1.3 preflight's input_packs.sha256"
else
  echo "packs: DIFFER from the v1.3 preflight's input_packs.sha256"; status=1
fi
fi

{
  echo "################ python -I $REL/config_check.py"
  "$PY" -I "$REL/config_check.py"; rc=$?; echo "exit: $rc"; [ "$rc" = 0 ] || exit 1
  echo
  for n in 1 2; do
    echo "################ python -I -B teams/01-data-a/spec_v1_4/build/build_clean.py --out <tmp>/clean$n.py  (build $n from specv1_3.md and specv1_4_cards.md)"
    "$PY" -I -B teams/01-data-a/spec_v1_4/build/build_clean.py --out "$TMP/clean$n.py" > /dev/null; rc=$?; echo "exit: $rc"; [ "$rc" = 0 ] || exit 1
    echo "sha256 build $n:   $(shasum -a 256 "$TMP/clean$n.py" | cut -d' ' -f1)"
  done
  echo "sha256 committed: $(shasum -a 256 teams/01-data-a/spec_v1_4/clean.py | cut -d' ' -f1)"
  cmp -s "$TMP/clean1.py" teams/01-data-a/spec_v1_4/clean.py && cmp -s "$TMP/clean2.py" teams/01-data-a/spec_v1_4/clean.py \
    && echo "rebuild: byte-identical (two builds)" || { echo "rebuild: DIFFERS"; exit 1; }
} 2>&1 | scrub > "$OUT/pin_and_config.txt" || status=1
grep -E "checks pass|^rebuild:" "$OUT/pin_and_config.txt"

if [ "$ONLY" = config ]; then
  "$PY" -I "$REL/check_harm.py" "$OUT/harm_v1_3_v1_4.json" 2>&1 | scrub > "$OUT/harm_check.txt" || status=1
  grep -E "^v1\.[34] against|^failing rules|^clean\(\) on gold|^harm against" "$OUT/harm_check.txt"
  echo "config-only rerun on commit $(git rev-parse HEAD), python $("$PY" -c 'import sys; print(sys.version.split()[0])'), $(uname -sm); exit $status" \
    | tee "$OUT/config_rerun.txt"
  rm -rf "$TMP"
  exit $status
fi

"$PY" -I "$REL/harm_v1_3_v1_4.py" --packs "$PACKS" --records "$TMP/harm" --out "$OUT" 2>&1 | scrub > "$OUT/harm.txt" || status=1
"$PY" -I "$REL/check_harm.py" "$OUT/harm_v1_3_v1_4.json" 2>&1 | scrub > "$OUT/harm_check.txt" || status=1
sed -i '' -e "s|$PACKS|<packs>|g" "$OUT/harm_v1_3_v1_4.json"
grep -E "^v1\.[34] against|^harm against" "$OUT/harm_check.txt"

"$PY" -I "$REL/compare_v1_3_v1_4.py" --packs "$PACKS" 2>&1 | scrub > "$OUT/compare_v1_3_v1_4.txt" || status=1
tail -1 "$OUT/compare_v1_3_v1_4.txt"

: > "$OUT/tests.txt"
for suite in teams/01-data-a/spec_v1_4/tests teams/01-data-a/spec_v1_3/tests teams/01-data-a/spec_v1_1/tests teams/01-data-a/pipeline/tests \
             teams/01-data-a/ke2/tests "teams/02-data-b/pipeline/test_stream_v1.py teams/02-data-b/pipeline/test_pack_stages.py"; do
  # shellcheck disable=SC2206
  cmd=(-m pytest $suite -v -rs -p no:cacheprovider)
  echo "################ python ${cmd[*]}" >> "$OUT/tests.txt"
  "$PY" "${cmd[@]}" 2>&1 | scrub >> "$OUT/tests.txt"; rc=${PIPESTATUS[0]}
  echo "exit: $rc" >> "$OUT/tests.txt"; echo >> "$OUT/tests.txt"
  [ "$rc" = 0 ] || status=1
  echo "$suite: $(grep -E '^=+ .*(passed|failed|error).* =+$' "$OUT/tests.txt" | tail -1)"
done

rm -rf "$TMP"
echo "preflight exit: $status"
exit $status
