#!/bin/zsh
# Data A's pipeline and shards tests, each folder in its own pytest process, without the tests that pertain to #1990
# (test_finish_data_a.py, test_leak_check.py, and the leak-stage tests in test_run_pipeline.py).
#   zsh suite.sh <checkout>   (the repository root; "." from there)
cd $1 || exit 2
for part in pipeline shards; do
  ignore=(); [ $part = pipeline ] && ignore=(--ignore=teams/01-data-a/pipeline/tests/test_finish_data_a.py)
  [ $part = shards ] && ignore=(--ignore=teams/01-data-a/shards/tests/test_leak_check.py)
  echo "\$ python3 -m pytest -q -p no:cacheprovider teams/01-data-a/$part/tests $ignore -k \"not leak\""
  /usr/bin/time -p python3 -m pytest -q -p no:cacheprovider teams/01-data-a/$part/tests $ignore -k "not leak" 2>&1
  echo "exit $?"
done
