#!/bin/zsh
# heldout_shards.py on a held-out set with the stand-in dictionary and encoder (stand_in.py), from a cold start, twice, each into a
# new folder. Prints every command exactly as it is run, its exit code and times, the script's stage times and output,
# stand_in.py's checks, and whether the two runs wrote the same files. Run from the repo root, through tee:
#   e2e.sh <work folder> <set .jsonl> <its sha256> 2>&1 | tee <log>
W=$1; SET=$2; SHA=$3; S=${0:h}
print -r -- "\$ $0 $*"
for run in 1 2; do
  F=$W/run$run; rm -rf $F; mkdir -p $F
  print -r -- "\$ python3 -I $S/stand_in.py make $F"
  ARGS=(${(z)$(python3 -I $S/stand_in.py make $F)})
  print -r -- "\$ /usr/bin/time -p python3 -I teams/01-data-a/shards/heldout_shards.py --input $SET --input-sha256 $SHA ${ARGS[*]} --out $F/out"
  /usr/bin/time -p python3 -I teams/01-data-a/shards/heldout_shards.py --input $SET --input-sha256 $SHA $ARGS --out $F/out > $F/stdout 2> $F/stderr
  code=$?
  print -r -- "run $run: exit $code | $(grep -E '^(real|user|sys) ' $F/stderr | tr '\n' ' ')"
  grep '^stages: ' $F/stderr | sed 's/^/    /'
  grep -vE '^(real|user|sys) |^stages: ' $F/stderr | sed 's/^/    stderr: /'
  sed 's/^/    /' $F/stdout
  print -r -- "\$ python3 -I $S/stand_in.py check $F $SET"
  python3 -I $S/stand_in.py check $F $SET | sed 's/^/    /'
done
for f in $W/run1/out/*(.); do
  cmp -s $f $W/run2/out/${f:t} || echo "differ: ${f:t}"
done
echo "run 1 and run 2: $(ls $W/run1/out | wc -l | tr -d ' ') files each, $(for f in $W/run1/out/*(.); do cmp -s $f $W/run2/out/${f:t} && echo same; done | wc -l | tr -d ' ') identical"
