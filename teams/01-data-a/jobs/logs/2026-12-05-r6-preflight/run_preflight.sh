#!/usr/bin/env bash
# T01 R6 preflight: re-run every check on cleaner v1.3 before the data run. From the repository root:
#   PY=<python with tree-sitter 0.26.0 and tree-sitter-language-pack 1.22.1> PACKS=<folder with the 38 sample pack Parquets> \
#     bash teams/01-data-a/jobs/logs/2026-12-05-r6-preflight/run_preflight.sh
# Writes into this folder. Local paths in the outputs are replaced by <repo>, <packs> and <python>.
# Exits non-zero when any check fails: pipefail makes a pipe through scrub carry the exit status of the check, not of sed.
set -u -o pipefail
: "${PY:?set PY}" "${PACKS:?set PACKS}"
REPO=$(git rev-parse --show-toplevel)
OUT="$REPO/teams/01-data-a/jobs/logs/2026-12-05-r6-preflight"
TMP=$(mktemp -d)
PYDIR=$(cd "$(dirname "$PY")/.." && pwd)
cd "$REPO"
scrub() { sed -e "s|$REPO|<repo>|g" -e "s|$PACKS|<packs>|g" -e "s|$PYDIR|<python>|g" -e "s|$TMP|<tmp>|g"; }
status=0

{
  echo "commit:   $(git rev-parse HEAD) (the checked-out commit; the README names the upstream main commit it is based on)"
  echo "tree:     $(git status --porcelain -- . ':!teams/01-data-a/jobs/logs/2026-12-05-r6-preflight' | wc -l | tr -d ' ') changed files outside this folder"
  git status --porcelain -- . ':!teams/01-data-a/jobs/logs/2026-12-05-r6-preflight' | sed 's/^/          /'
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

(cd "$PACKS" && shasum -a 256 *.parquet) > "$OUT/input_packs.sha256" || status=1
echo "packs: $(wc -l < "$OUT/input_packs.sha256" | tr -d ' ')"

{
  echo "################ python -I teams/01-data-a/jobs/logs/2026-12-05-r6-preflight/config_check.py"
  "$PY" -I teams/01-data-a/jobs/logs/2026-12-05-r6-preflight/config_check.py; rc=$?; echo "exit: $rc"; [ "$rc" = 0 ] || exit 1
  echo
  echo "################ python -I teams/01-data-a/spec_v1_3/build/build_clean.py --out <tmp>/clean.py  (rebuild from specv1_3.md)"
  "$PY" -I teams/01-data-a/spec_v1_3/build/build_clean.py --out "$TMP/clean.py"; rc=$?; echo "exit: $rc"; [ "$rc" = 0 ] || exit 1
  echo "sha256 rebuilt:   $(shasum -a 256 "$TMP/clean.py" | cut -d' ' -f1)"
  echo "sha256 committed: $(shasum -a 256 teams/01-data-a/spec_v1_3/clean.py | cut -d' ' -f1)"
  cmp -s "$TMP/clean.py" teams/01-data-a/spec_v1_3/clean.py && echo "rebuild: byte-identical" || { echo "rebuild: DIFFERS"; exit 1; }
} 2>&1 | scrub > "$OUT/pin_and_config.txt" || status=1
tail -3 "$OUT/pin_and_config.txt"

"$PY" -I teams/01-data-a/spec_v1_3/scripts/run_current_harm.py --packs "$PACKS" --out "$TMP/harm" 2>&1 | scrub > "$OUT/harm.txt"
rc=${PIPESTATUS[0]}
echo "harm exit $rc (1 when any pack is not PASS, as with v1.2; anything else is a failure)"
[ "$rc" -le 1 ] || status=1
cp "$TMP/harm/summary.csv" "$OUT/harm_summary.csv" || status=1
"$PY" - "$TMP/harm" >> "$OUT/harm.txt" <<'EOF' || status=1
import json, sys
from pathlib import Path
rules = {"DA-E3-005": [0, 0, 0, 0, []], "DA-F1-007": [0, 0, 0, 0, []]}
for f in sorted(Path(sys.argv[1]).glob("*.json")):
    if f.stem in ("summary", "reports"):
        continue
    for r in json.loads(f.read_text()).get("rules_alone") or []:
        if r["rule"] in rules:
            t = rules[r["rule"]]
            t[0] += 1; t[1] += r["changed"]; t[2] += r["dropped"]; t[3] += r["errors"]
            if r["changed"] or r["dropped"]:
                t[4].append(f"{f.stem}: {', '.join(r['changed_ids'] + r['dropped_ids'])}")
print("\nThe two new cards alone on the gold sets")
for rid, (packs, ch, dr, er, ids) in rules.items():
    print(f"- {rid}: tested on {packs} packs, changed {ch}, dropped {dr}, errors {er}" + (f" | {'; '.join(ids)}" if ids else ""))
EOF
tail -3 "$OUT/harm.txt"

"$PY" -I teams/01-data-a/spec_v1_3/scripts/compare_v1_2_v1_3.py --packs "$PACKS" 2>&1 | scrub > "$OUT/compare_v1_2_v1_3.txt" || status=1
tail -1 "$OUT/compare_v1_2_v1_3.txt"

: > "$OUT/tests.txt"
for suite in spec_v1_3 spec_v1_1 pipeline ke2; do
  cmd=(-m pytest "teams/01-data-a/$suite/tests" -v -rs -p no:cacheprovider)
  echo "################ python ${cmd[*]}" >> "$OUT/tests.txt"
  "$PY" "${cmd[@]}" 2>&1 | scrub >> "$OUT/tests.txt"; rc=${PIPESTATUS[0]}
  echo "exit: $rc" >> "$OUT/tests.txt"; echo >> "$OUT/tests.txt"
  [ "$rc" = 0 ] || status=1
  echo "$suite: $(grep -E '^=+ .*(passed|failed|error).* =+$' "$OUT/tests.txt" | tail -1)"
done

rm -rf "$TMP"
exit $status
