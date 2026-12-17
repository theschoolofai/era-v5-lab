#!/bin/zsh
# This change on #2002's head: export 71b69c12 into <out folder> (a new, absolute path), apply this branch's change to
# check_shard.py and test_check_shard.py there (git apply --check first), and run test_check_shard.py in it.
# Run from the repo root: on_2002.sh <out folder>
O=$1; F=(teams/01-data-a/audit/check_shard.py teams/01-data-a/tests/audit/test_check_shard.py)
rm -rf $O; mkdir -p $O; git archive 71b69c12 | tar -x -C $O
git diff 83af1b61 -- $F > $O.patch
print -r -- "\$ git apply --check -v <the change> (in an export of 71b69c12)"
(cd $O && git apply --check -v $O.patch 2>&1 && git apply $O.patch) || { echo "does not apply"; exit 1; }
echo
print -r -- "\$ python3 -m pytest teams/01-data-a/tests/audit/test_check_shard.py -q -rfs -p no:cacheprovider"
(cd $O && python3 -m pytest teams/01-data-a/tests/audit/test_check_shard.py -q -rfs -p no:cacheprovider 2>&1)
