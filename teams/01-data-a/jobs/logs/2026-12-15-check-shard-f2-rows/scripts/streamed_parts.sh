#!/bin/zsh
# This checkout's check_shard.py, from a cold start (a new process each), on real streamed part folders, folder mode: each
# run's exit code, times and counts, then per part the F2 row, the empty-values row, the clean.py row and every FAIL row.
# Run from the repo root: streamed_parts.sh <out folder> <name>=<part folder> ...
O=$1; shift; mkdir -p $O; TOK=teams/03-tokenizer/release/tokenizer.json
for pair in "$@"; do
  name=${pair%%=*}; folder=${pair#*=}
  rm -f $O/$name.json
  /usr/bin/time -p python3 -I teams/01-data-a/audit/check_shard.py $folder --expect-tokenizer p1536 --specials-from $TOK \
    --allow-no-header-sha --json $O/$name.json > $O/$name.stdout 2> $O/$name.stderr
  code=$?
  print -r -- "$name: exit $code | $(grep -E '^(real|user|sys)' $O/$name.stderr | tr '\n' ' ')| $(tail -1 $O/$name.stdout)"
  python3 -I - $O/$name.json <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
for sid, s in r["shards"].items():
    rows = s["checks"]
    pick = [x for x in rows if x["check"].startswith("decontam_set_sha256")
            or x["check"] in ("no empty or placeholder values", "cleaning_pipeline clean.py is a clean.py in this checkout")]
    for x in pick:
        print(f"    {sid}: {x['status']:<11} {x['check']} | expected {str(x['expected'])[:40]!r} observed {str(x['observed'])[:40]!r}")
    print(f"    {sid}: FAIL rows {[x['check'] for x in rows if x['status'] == 'FAIL']}")
PY
done
