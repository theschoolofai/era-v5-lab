#!/bin/zsh
# Three real resumes of one recorded 1% sample run (f2-v3-1pct, 2 Dec), each in its own copy of a repository root:
#   new      this commit, counts.shards as recorded (48)
#   new_bad  this commit, the shard record's counts.shards set to 3
#   old_bad  ec64f11b, the shard record's counts.shards set to 3
# Each root holds `teams/` (git archive of the commit), inputs/sample_1pct (the run's inputs, linked) and a copy of the run
# folder under out/pipeline/. The config is the run's own, with "from": "reconcile" and the three tokenizer values today's
# runner requires (vocab_size and tokenizer_sha256 from the run's tokenizer.json, eos_id from its shard manifests). The
# stages before reconcile are only checked against their recorded digests, so no shard is written: the shard folder's
# fingerprint (every file's path, size and modification time) is compared before and after.
#   zsh real_resume_runs.zsh <folder holding new/, new_bad/ and old_bad/>
S=$1
fp() { (cd $1/out/pipeline/f2-v3-1pct/shards && find . -type f -exec stat -f '%N %z %m' {} + | sort | shasum -a 256 | cut -c1-16) }
for d in new new_bad old_bad; do
  echo "=== $d ($(cd $S/$d && grep -q check_resumed_shard_count teams/01-data-a/pipeline/run_pipeline.py && echo 'this commit, dab89a9b' || echo 'ec64f11b'))"
  before=$(fp $S/$d)
  (cd $S/$d && /usr/bin/time -p python3 -I teams/01-data-a/pipeline/run_pipeline.py --config cfg_resume.json > out.txt 2> err.txt; echo "exit $?" > rc.txt)
  after=$(fp $S/$d)
  cat $S/$d/rc.txt; echo "stdout (totals): $(tail -1 $S/$d/out.txt)"; echo "last lines of stderr:"; grep -v '^real\|^user\|^sys' $S/$d/err.txt | tail -4 | cut -c1-240; grep '^real' $S/$d/err.txt
  echo "shards folder fingerprint before $before after $after: $([ $before = $after ] && echo 'unchanged, no shard written' || echo CHANGED)"
  python3 -c "import json;m=json.load(open('$S/$d/out/pipeline/f2-v3-1pct/pipeline_manifest.json'));print('manifest now: totals.shards_written', m.get('totals',{}).get('shards_written'), '| stages', [s['stage'] for s in m['stages']])"
  echo
done
