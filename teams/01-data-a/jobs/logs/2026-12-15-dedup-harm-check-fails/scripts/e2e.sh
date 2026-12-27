#!/bin/zsh
# Gap 7, real data: main's and this branch's run_pipeline.py up to dedup on the 1% sample run, from a cold start.
#   e2e.sh <main tree> <branch tree> <1% sample run folder> <scratch folder>
# <main tree> is main 33f1b039's teams/01-data-a (git archive); <branch tree> is this branch's checkout.
# Every path printed is shown as <main>, <branch>, <run> or <scratch>.
set -u
MAIN=$1 BRANCH=$2 RUN=$3 OUT=$4
HERE=${0:A:h}
show() { sed "s|$MAIN|<main>|g;s|$BRANCH|<branch>|g;s|$RUN|<run>|g;s|$OUT|<scratch>|g" }
rm -rf $OUT/runs $OUT/cfg $MAIN/out/gap7-fail $MAIN/out/gap7gold $MAIN/out/gap7-fail-dedup.json
mkdir -p $MAIN/out && ln -sfn $RUN $MAIN/out/src
echo "== 1. the gold fail case: main's dedup.py (unchanged on this branch) on the 1% sample, sci-finepdfs unusable, one planted gold row"
(cd $MAIN && python3 -I $HERE/plant_gold_case.py $RUN $MAIN)
(cd $MAIN && /usr/bin/time -p python3 -I teams/01-data-a/dedup/dedup.py --config out/gap7-fail-dedup.json; echo "exit $?") 2>&1 | show
python3 -I -c "import json,sys; h=json.load(open(sys.argv[1]))['harm_check']; print('harm_check:', {k: h[k] for k in ('status', 'gold_ids_in_input', 'gold_removed', 'gold_removed_ids')})" $MAIN/out/gap7-fail/dedup/dedup_summary.json
python3 -I $HERE/make_configs.py $RUN $MAIN/out/gap7-fail/dedup $OUT/runs $OUT/cfg | show
for case in asrun fail; do
  for code in main branch; do
    tree=$MAIN; [ $code = branch ] && tree=$BRANCH
    echo "\n== 2. $code's run_pipeline.py, $case: python3 -I teams/01-data-a/pipeline/run_pipeline.py --config <scratch>/cfg/${code}_$case.json"
    (cd $tree && /usr/bin/time -p python3 -I teams/01-data-a/pipeline/run_pipeline.py --config $OUT/cfg/${code}_$case.json; echo "exit $?") 2>&1 | show
  done
done
echo "\n== 3. main's and the branch's manifests, as run"
python3 -I $HERE/compare_manifests.py $OUT/runs/main/gap7-1pct-asrun/pipeline_manifest.json $OUT/runs/branch/gap7-1pct-asrun/pipeline_manifest.json
echo "\n== 4. the fail case: what each manifest recorded"
for code in main branch; do
  python3 -I -c "import json,sys; m=json.load(open(sys.argv[1])); print(sys.argv[2], 'stages recorded:', [s['stage'] for s in m['stages']], '| dedup counts:', next((s['counts'] for s in m['stages'] if s['stage'] == 'dedup'), None))" $OUT/runs/$code/gap7-1pct-fail/pipeline_manifest.json $code
done
