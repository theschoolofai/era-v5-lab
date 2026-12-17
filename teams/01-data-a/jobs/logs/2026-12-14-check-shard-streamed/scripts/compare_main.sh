#!/bin/zsh
# check_shard.py as on main (in <main checkout>) and as fixed (this checkout), alternating, twice each, on shard folders:
# prints each run's exit code, times and last line, and whether the --json results and stdout are identical.
# Run from the repo root: compare_main.sh <main checkout> <out folder> <name>=<shard folder> ...
MAIN=$1; O=$2; shift 2; mkdir -p $O; TOK=teams/03-tokenizer/release/tokenizer.json
for pair in "$@"; do
  name=${pair%%=*}; folder=${pair#*=}
  for run in 1 2; do
    for tool in main fixed; do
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
  for run in 1 2; do
    if [[ -f $O/$name.main.$run.json && -f $O/$name.fixed.$run.json ]]; then
      cmp -s $O/$name.main.$run.json $O/$name.fixed.$run.json && echo "$name run $run: JSON identical" || echo "$name run $run: JSON DIFFERS"
    else
      echo "$name run $run: JSON from $([[ -f $O/$name.main.$run.json ]] && echo main || echo 'not main')," \
           "$([[ -f $O/$name.fixed.$run.json ]] && echo fixed || echo 'not fixed')"
    fi
    cmp -s $O/$name.main.$run.stdout $O/$name.fixed.$run.stdout && echo "$name run $run: stdout identical" || echo "$name run $run: stdout DIFFERS"
  done
done
