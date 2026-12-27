#!/bin/zsh
# The licence-map check, real data: #2143's runner (<pre>, a12f1712) and with this change (<branch>), up to dedup on the
# 1% sample run, from a cold start.
#   e2e.sh <pre tree> <branch tree> <1% sample run folder> <scratch folder> <pack to leave out>
# dedup.py is the same in both trees; it runs in <pre>, reading the run through <pre>/out/followup-src (it takes paths
# relative to the repository root).
set -u
PRE=$1 BRANCH=$2 RUN=$3 OUT=$4 PACK=$5
HERE=${0:A:h}
show() { sed "s|$PRE|<pre>|g;s|$BRANCH|<branch>|g;s|$RUN|<run>|g;s|$OUT|<scratch>|g" }
rm -rf $OUT/runs $OUT/cfg $OUT/left_out_dedup.json $PRE/out/followup-left-out-dedup
mkdir -p $OUT $PRE/out && ln -sfn $RUN $PRE/out/followup-src
echo "== 1. the left-out case: dedup.py (unchanged) on the 1% sample, $PACK left out of licence_usable"
python3 -I $HERE/make_left_out.py $RUN $PACK $OUT | show
(cd $PRE && /usr/bin/time -p python3 -I teams/01-data-a/dedup/dedup.py --config $OUT/left_out_dedup.json; echo "exit $?") 2>&1 | show
python3 -I -c "import json,sys; s=json.load(open(sys.argv[1])); p=sys.argv[2]; print('licence_default_used_for:', s['licence_default_used_for'], '| removed:', s['removed'], '| harm_check:', s['harm_check']['status'], '| by_pack', p, s['by_pack'].get(p))" $PRE/out/followup-left-out-dedup/dedup_summary.json $PACK
python3 -I $HERE/make_configs.py $RUN $PRE/out/followup-left-out-dedup $OUT/runs $OUT/cfg | show
for case in asrun leftout; do
  for code in pre branch; do
    tree=$PRE; [ $code = branch ] && tree=$BRANCH
    echo "\n== 2. $code's run_pipeline.py, $case: python3 -I teams/01-data-a/pipeline/run_pipeline.py --config <scratch>/cfg/${code}_$case.json"
    (cd $tree && /usr/bin/time -p python3 -I teams/01-data-a/pipeline/run_pipeline.py --config $OUT/cfg/${code}_$case.json; echo "exit $?") 2>&1 | show
  done
done
echo "\n== 3. what each manifest recorded"
for case in asrun leftout; do
  for code in pre branch; do
    python3 -I $HERE/show_dedup.py "$code $case" $OUT/runs/$code/followup-1pct-$case/pipeline_manifest.json | show
  done
done
