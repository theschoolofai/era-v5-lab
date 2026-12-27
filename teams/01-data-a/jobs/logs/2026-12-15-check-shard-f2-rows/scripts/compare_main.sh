#!/bin/zsh
# check_shard.py as on main (in <main checkout>) and as changed (this checkout), alternating, twice each, on shard folders:
# each run's exit code, times and last line; then, per folder, how the rows of the two --json reports differ (diff_rows.py).
# Run from the repo root: compare_main.sh <main checkout> <out folder> <name>=<shard folder> ...
MAIN=$1; O=$2; shift 2; mkdir -p $O; TOK=teams/03-tokenizer/release/tokenizer.json
HERE=${0:A:h}
for pair in "$@"; do
  name=${pair%%=*}; folder=${pair#*=}
  for run in 1 2; do
    for tool in main changed; do
      out=$O/$name.$tool.$run; script=teams/01-data-a/audit/check_shard.py
      [[ $tool == main ]] && script=$MAIN/$script
      rm -f $out.json
      /usr/bin/time -p python3 -I $script $folder --expect-tokenizer p1536 --specials-from $TOK --allow-no-header-sha \
        --json $out.json > $out.stdout 2> $out.stderr
      code=$?
      print -r -- "$name $tool run $run: exit $code | $(grep -E '^(real|user|sys)' $out.stderr | tr '\n' ' ')| $(tail -1 $out.stdout)"
      grep -E '^[A-Za-z]+Error' $out.stderr | sed "s|^|    raised: |"
    done
  done
  cmp -s $O/$name.main.1.json $O/$name.main.2.json && cmp -s $O/$name.changed.1.json $O/$name.changed.2.json \
    && echo "$name: each script gives the same JSON on both runs" || echo "$name: a script's two runs DIFFER"
  python3 -I $HERE/diff_rows.py $O/$name.main.1.json $O/$name.changed.1.json | sed "s|^|$name: |"
done
