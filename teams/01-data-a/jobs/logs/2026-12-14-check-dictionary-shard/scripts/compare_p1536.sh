#!/bin/zsh
# check_shard.py and check_dictionary_shard.py, alternating, twice each, on p1536 shard folders: the --json results and
# stdout must be identical. Run from the repo root: compare_p1536.sh <out folder> <name>=<shard folder> ...
O=$1; shift; mkdir -p $O; TOK=teams/03-tokenizer/release/tokenizer.json
for pair in "$@"; do
  name=${pair%%=*}; folder=${pair#*=}
  for run in 1 2; do
    for tool in check_shard check_dictionary_shard; do
      out=$O/$name.$tool.$run
      rm -f $out.json
      /usr/bin/time -p python3 -I teams/01-data-a/audit/$tool.py $folder --expect-tokenizer p1536 \
        --specials-from $TOK --allow-no-header-sha --json $out.json > $out.stdout 2> $out.stderr
      code=$?
      echo "$name $tool run $run: exit $code | $(grep -E '^(real|user|sys)' $out.stderr | tr '\n' ' ')| $(tail -1 $out.stdout)"
      grep -E '^[A-Za-z]+Error' $out.stderr | sed "s|^|    raised: |"
    done
  done
  for run in 1 2; do
    if [[ -f $O/$name.check_shard.$run.json ]]; then
      cmp -s $O/$name.check_shard.$run.json $O/$name.check_dictionary_shard.$run.json && echo "$name run $run: JSON identical" || echo "$name run $run: JSON DIFFERS"
    else
      [[ ! -f $O/$name.check_dictionary_shard.$run.json ]] && echo "$name run $run: no JSON from either (both stopped)" || echo "$name run $run: JSON from one only"
    fi
    cmp -s $O/$name.check_shard.$run.stdout $O/$name.check_dictionary_shard.$run.stdout && echo "$name run $run: stdout identical" || echo "$name run $run: stdout DIFFERS"
  done
done
