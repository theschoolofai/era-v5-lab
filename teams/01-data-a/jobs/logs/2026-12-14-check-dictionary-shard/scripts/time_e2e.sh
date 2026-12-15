#!/bin/zsh
# Time check_dictionary_shard.py and check_shard.py, alternating, a new process per run, on the made-up indic3 dictionary
# shard from make_dictionary_shard.py; each run's output is printed whole. Run from the repo root:
#     time_e2e.sh <shard folder> <out folder>
D=$1; O=$2; mkdir -p $O; SID=ind-hi-test-train-000000; TOK=teams/03-tokenizer/release/tokenizer.json
for run in 1 2; do
  for tool in check_dictionary_shard check_shard; do
    print -r -- "== $tool, one shard, run $run"
    print -r -- "\$ python3 -I teams/01-data-a/audit/$tool.py <shard folder> $SID --specials-from $TOK --expect-dataset-version test --json <out folder>/$tool.$run.json"
    /usr/bin/time -p python3 -I teams/01-data-a/audit/$tool.py $D $SID --specials-from $TOK --expect-dataset-version test \
      --json $O/$tool.$run.json 2>&1
    print -r -- "exit $?"
  done
done
print -r -- "== check_dictionary_shard, folder mode"
print -r -- "\$ python3 -I teams/01-data-a/audit/check_dictionary_shard.py <shard folder> --specials-from $TOK --expect-dataset-version test --json <out folder>/folder.json"
/usr/bin/time -p python3 -I teams/01-data-a/audit/check_dictionary_shard.py $D --specials-from $TOK --expect-dataset-version test \
  --json $O/folder.json 2>&1
print -r -- "exit $?"
