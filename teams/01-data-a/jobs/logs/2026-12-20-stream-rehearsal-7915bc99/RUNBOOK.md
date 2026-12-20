<!-- The runbook of this rehearsal, as run on 20 Dec 2026. Results: README.md. -->

# Stream-piece rehearsal on main `7915bc99` (20 Dec 2026)

**Why:** the instructor, 20 Dec: "Data A: please run the stream-piece rehearsal again, as Smita did on 19 Dec, but on main 7915bc99 (it has the merged #2343 and the small RL fix #2353). Use one IndicCorp stream pack and the two packs that passed before, rehearsal profile, local stores. Post the three results on #2343 or in this channel: FINISH_OK or FINISH_FAILED for each pack, and the commit you ran."

On 19 Dec at `9e6c2f54`, `ind-sa-fw2` and `math-finemath` finished, and `ind-brx-indiccorp` failed the finish at Team 1's store check (`0 files queued`). The fix (#2351) is in `main` with #2343.

**What changed since 19 Dec:** in the pipeline code (`teams/01-data-a`, `02-data-b`, `04-ke2`), `9e6c2f54` → `7915bc99` changes only the fix: `part_invariants.py` and its tests. #2353 changes three Team 10 `rl-data` files only. The lock file is unchanged. So the 19 Dec checks around the normal path are not repeated here:
- the fence (partial setup, superseded attempt, supervisor restarts);
- the queue negatives (bad `MATERIALIZE`, killed helper, missing pack);
- the reproducible archive built twice, and the locked venv;
- finish retries and refusals, and the requeue.

The normal path itself is repeated (queues → archive → manifest → node checks → workers → finish), on the new commit.

**Packs:** the same three as 19 Dec, with the same caps.

| Pack | Read | Parts | Region (19 Dec split) |
|---|---|---|---|
| `ind-sa-fw2` | whole | 1 | west |
| `math-finemath` | 3% cap (2 of 64 files) | 6 | east |
| `ind-brx-indiccorp` | whole (45 MB, the IndicCorp stream path) | 1 | west |

**Pass (what the post needs):** `FINISH_OK` for each of the three packs, on `7915bc99`. Also recorded: the store check gives `raw_link: "stream piece claim"` for the brx part; every finish step passes for each pack (on 19 Dec brx never got past the first step); a second finish skips all three packs; and the release gives `RELEASE_COMPLETE accepted 3 of 3`.

**VM:** the same VM (8 vCPU, 16 GB RAM, 70 GB disk). About 1 hour, under 10 GB of disk. Use a screen session with logging on (`Ctrl-a H`).

**Names:** `~/rs` is the git checkout of `7915bc99` (release builder); `~/rsnode` is its unpacked code archive (the node). `~/r2343` and `~/node` from 19 Dec stay as they are.

## 0. Disk

```bash
df -h ~
```
**ok:** at least 15 GB available.

## 1. The commit

```bash
. ~/env.sh; unset RUN
git clone -q --filter=blob:none https://github.com/theschoolofai/era-v5-lab.git ~/rs && cd ~/rs && git checkout -q 7915bc992226757df8aeb199f3546704b5ce546f && git log --oneline -1
export CHECKS=~/v5bench/rs-7915bc99; mkdir -p $CHECKS; git rev-parse HEAD > $CHECKS/00-head.txt
export SCRIPT_COMMIT=$(git rev-parse HEAD) PILOT_LEDGER=$HOME/v5bench/rs-pilot.json
echo "export CHECKS=$CHECKS SCRIPT_COMMIT=$SCRIPT_COMMIT PILOT_LEDGER=$PILOT_LEDGER; unset RUN" > ~/rs.env
grep -n "stream piece claim" teams/01-data-a/pipeline/part_invariants.py | head -2
```
**ok:** `7915bc99 T10 rl-data: a restart reuses a journalled verdict, and a connect timeout is a timeout (#2353)`, and the `grep` finds the new link (the fix is in this checkout).

From here on, every export also goes into `~/rs.env`. A new window needs `. ~/env.sh; . ~/rs.env`, then `cd ~/rs` or `cd ~/rsnode`.

## 2. Tests on the VM (optional: Vijay's footer-cache recheck, and the fix's tests)

Not part of the instructor's three results; a few minutes, and it answers Vijay's request on the final commit.
```bash
cd ~/rs; $PY -m pytest --version 2>/dev/null || $PY -m pip install -q pytest
for i in 1 2 3 4 5; do $PY -m pytest -q -p no:cacheprovider teams/02-data-b/pipeline/test_footer_plans_v5.py 2>&1 | tail -1; done | tee $CHECKS/01-footer-cache-x5.txt
$PY -m pytest -q -p no:cacheprovider teams/01-data-a/shards/tests/test_store_invariants.py 2>&1 | tail -1 | tee $CHECKS/01b-store-invariants.txt
```
**ok:** `17 passed` five times; `59 passed, 2 skipped` for the store tests. A missing module is an env note: install it into `$PY`'s env and note it.

## 3. Caps file: the three packs of 19 Dec

```bash
mkdir -p out
$PY -I - <<'PY'
import csv
src = "teams/02-data-b/supply/source_list_v1_caps_10t.csv"
rows = list(csv.DictReader(open(src, encoding="utf-8"))); cols = list(rows[0])
for r in rows:
    if r["pack_id"] == "math-finemath":
        r["cap_tokens_b"] = f"{float(r['supply_tokens_b']) * 0.03:.6f}"   # keeps about 3% of the files, as on 19 Dec
    elif r["pack_id"] not in ("ind-sa-fw2", "ind-brx-indiccorp"):
        r["queued"] = "no"
w = csv.DictWriter(open("out/caps_rehearsal.csv", "w", newline="", encoding="utf-8"), fieldnames=cols); w.writeheader(); w.writerows(rows)
print([(r["pack_id"], r["cap_tokens_b"], r["supply_tokens_b"]) for r in rows if r["queued"] == "yes"])
PY
export CAPS=$PWD/out/caps_rehearsal.csv; echo "export CAPS=$CAPS" >> ~/rs.env
```
**ok:** `[('ind-sa-fw2', '0.059000', '0.059000'), ('ind-brx-indiccorp', '0.016570', '0.016570'), ('math-finemath', '0.300000', '10.000000')]`, as on 19 Dec.

## 4. Queues

```bash
( time env PY=$PY CAPS=$CAPS PILOT_LEDGER=$PILOT_LEDGER bash teams/02-data-b/pipeline/run/make_queues.sh ) 2>&1 | tee $CHECKS/02-make-queues.txt
for p in $(cat out/control/PACKS.txt); do echo "$p $(wc -l < out/control/$p/queue.jsonl) parts"; done | tee $CHECKS/02b-queue-parts.txt
head -c 300 out/control/ind-brx-indiccorp/queue.jsonl | tee -a $CHECKS/02b-queue-parts.txt; echo
```
**ok:**
- `QUEUES_COMPLETE`, `queues built: 3 of 3`.
- `ind-sa-fw2 1 parts`, `math-finemath 6 parts`, `ind-brx-indiccorp 1 parts`.
- The brx line has `"files": []` and a `"stream"` record.

## 5. Code archive, split, manifest, control check, worker plan

```bash
bash teams/02-data-b/pipeline/run/build_code_archive.sh $PWD $SCRIPT_COMMIT ~/rs-code.tgz 2>&1 | tee $CHECKS/03-code-archive.txt
export CODE_SHA256=$(sha256sum ~/rs-code.tgz | cut -d' ' -f1); echo "export CODE_SHA256=$CODE_SHA256" >> ~/rs.env
$PY -I teams/02-data-b/pipeline/run/split_control.py out/control $CAPS out/split | tee $CHECKS/04-split.txt
sha(){ sha256sum "$1" | cut -d' ' -f1; }
$PY -I teams/02-data-b/pipeline/run/run_manifest.py compile --run-id rs-7915bc99 --caps $CAPS \
  --east out/split/control-east.tgz --west out/split/control-west.tgz --code-commit $SCRIPT_COMMIT \
  --code-sha256 $CODE_SHA256 --dictionary-sha256 $DICTIONARY_SHA256 --dictionary-archive-sha256 $(sha ~/v5art/indic3.tar.gz) \
  --encoder-sha256 $(sha $ENCODER) --byte-table-sha256 $BYTE_TABLE_SHA256 \
  --cleaner-sha256 $($PY -I -c 'import json;print(json.load(open("teams/02-data-b/pipeline/pins_v1.json"))["pins"]["cleaner_sha256"])') \
  --requirements-sha256 $(sha teams/01-data-a/pipeline/requirements_worker_top1m.lock.txt) \
  --envelope-json '{"threads_per_worker": 4, "mem_gb_per_worker": 6, "disk_gb_per_worker": 20, "max_workers": 2}' \
  --out out/run_manifest.json 2>&1 | tee $CHECKS/05-manifest.txt
export MANIFEST=$PWD/out/run_manifest.json MANIFEST_SHA256=$(sha out/run_manifest.json); echo "export MANIFEST=$MANIFEST MANIFEST_SHA256=$MANIFEST_SHA256" >> ~/rs.env
$PY -I teams/02-data-b/pipeline/run/check_control.py --manifest $MANIFEST --trusted-sha256 $MANIFEST_SHA256 out/split/control-east.tgz out/split/control-west.tgz | tee -a $CHECKS/05-manifest.txt
$PY -I teams/02-data-b/pipeline/run/run_manifest.py workers --manifest $MANIFEST --trusted-sha256 $MANIFEST_SHA256 --vcpus $(nproc) --mem-gb $(free -g | awk '/Mem:/{print $2}') \
  --disk-gb $(df -BG --output=avail ~ | tail -1 | tr -dc 0-9) --receipt $CHECKS/05b-worker-plan.json | tee $CHECKS/05b-workers.txt
export $(head -1 $CHECKS/05b-workers.txt | cut -d' ' -f1,2) WORKER_PLAN_REQUIRED=1; echo "export WORKERS=$WORKERS THREADS=$THREADS WORKER_PLAN_REQUIRED=1" >> ~/rs.env
```
**ok:**
- `BUNDLE_COMMIT 7915bc992226…` and a `CODE_SHA256` line.
- Split: `east 1 packs 0.3 B tokens (79.9%)` and `west 2 packs 0.076 B tokens (20.1%)`, as on 19 Dec.
- Manifest: `3 packs, 8 parts, digest …`; `CONTROL_CHECK PASS`.
- `WORKERS=2 THREADS=4 LIMITED_BY=cpu`.

## 6. The node: unpack, release checks, environment

```bash
rm -rf ~/rsnode && mkdir -p ~/rsnode && tar -xzf ~/rs-code.tgz -C ~/rsnode && cd ~/rsnode
V=teams/02-data-b/pipeline/run/verify_release.py
for r in east west; do
  $PY -I $V manifest --file $MANIFEST --trusted-sha256 $MANIFEST_SHA256 --region $r
  $PY -I $V archives --file $MANIFEST --trusted-sha256 $MANIFEST_SHA256 --code ~/rs-code.tgz --control ~/rs/out/split/control-$r.tgz --dictionary ~/v5art/indic3.tar.gz --region $r
  $PY -I $V stages --file $MANIFEST --trusted-sha256 $MANIFEST_SHA256 --root . --region $r
done 2>&1 | tee $CHECKS/06-release.txt
for c in config imports; do $PY -I $V $c --file $MANIFEST --trusted-sha256 $MANIFEST_SHA256 --root . $([ $c = imports ] && echo --python $PY) 2>&1 | tee -a $CHECKS/06-release.txt; done
$PY -I $V env --file $MANIFEST --trusted-sha256 $MANIFEST_SHA256 --region east | tee $CHECKS/06b-env.txt >> ~/rs.env
. ~/rs.env; cd ~/rsnode; echo "RUN_ID=$RUN_ID"
[ "$SCRIPT_COMMIT" = "$(cat teams/BUNDLE_COMMIT)" ] && echo "commit ok: $SCRIPT_COMMIT" | tee -a $CHECKS/06b-env.txt
for r in east west; do mkdir -p out/stage_$r && tar -xzf ~/rs/out/split/control-$r.tgz -C out/stage_$r; echo "$r: $(cat out/stage_$r/control/PACKS.txt | tr '\n' ' ')"; done | tee $CHECKS/06c-regions.txt
```
**ok:** every line `ok` for both regions, then `ok config` and `ok imports`; `RUN_ID=rs-7915bc99`; `commit ok: 7915bc99…`; `east: math-finemath` and `west: ind-brx-indiccorp ind-sa-fw2`.

## 7. Workers (unmanaged, one pack after another)

A copy of 19 Dec's `~/sup.sh` with a 60 s idle shutdown (not 300 s), and no managed option:
```bash
cat > ~/rsup.sh <<'EOF'
# usage: bash ~/rsup.sh <region> <pack> [stop]    (from ~/rsnode, after . ~/env.sh; . ~/rs.env)
r=$1; p=$2; C=out/stage_$r/control/$p
export QUEUE=$C/queue.jsonl VERIFY_SAMPLE=$C/verify_sample.json STORE=$PWD/out/$RUN_ID/store_$r/corpus/shared WORK_ROOT=out/work_${r}_$p LOG_DIR=$CHECKS/sup_$p
export STAGES_TEMPLATE=teams/02-data-b/pipeline/stages_packs/stages_top1m_$p.json DATASET_VERSION=corpus-v1 PREFIX=$r IDLE_SHUTDOWN=60 V5_EVENTS_DIR=$HOME/v5bench/events
unset ERA_FENCE_SLOT ERA_ATTEMPT ERA_FLEET_MANAGED
mkdir -p $STORE $LOG_DIR $CHECKS/status $V5_EVENTS_DIR
if [ "${3:-}" = stop ]; then bash teams/02-data-b/pipeline/start_workers.sh stop; exit; fi
echo "region $r pack $p workers $WORKERS threads $THREADS store $STORE"
$PY -I teams/02-data-b/pipeline/run/node_supervisor.py pack --pack $p --queue $QUEUE --store $STORE --commit $SCRIPT_COMMIT \
  --status-file $CHECKS/status/$p.json --log-dir $LOG_DIR --poll 10
EOF
for r in east west; do for p in $(cat out/stage_$r/control/PACKS.txt); do ( time bash ~/rsup.sh $r $p ) 2>&1 | tee $CHECKS/07-workers-$p.txt; done; done
grep -h "COMPLETE\|FAILED\|INCOMPLETE" $CHECKS/07-workers-*.txt | tee $CHECKS/07b-workers-summary.txt
grep -h "times {" $CHECKS/sup_*/round-*/*.log | cut -c1-230 | tee $CHECKS/07c-part-times.txt
```
**ok:**
- Three lines `COMPLETE: every expected part has a done marker`: `math-finemath` 6 of 6, `ind-brx-indiccorp` 1 of 1, `ind-sa-fw2` 1 of 1.
- Eight `times` lines with `"status": "done"`; the brx one has a `part` stage (`txt_to_part.py`).
- On 19 Dec the work took about 3 minutes for `ind-sa-fw2`, under a minute for brx, and a few minutes per two `math-finemath` parts; each pack now adds about a minute of idle wait (not five).

## 8. Finish and release

A copy of 19 Dec's `~/fin.sh` with its own scratch folder:
```bash
cat > ~/rfin.sh <<'EOF'
# usage: bash ~/rfin.sh <region> <receipts folder name>    (from ~/rsnode, after . ~/env.sh; . ~/rs.env)
r=$1
env REGION=$r S3_STORE=$PWD/out/$RUN_ID/store_$r/corpus/shared CONTROL=out/stage_$r/control WORK=$HOME/v5bench/rs_fwork_$r RECEIPTS=$CHECKS/$2 \
    FINISH_PROFILE=rehearsal NO_S3_READBACK=1 bash teams/02-data-b/pipeline/run/finish_all.sh
EOF
for r in east west; do ( time bash ~/rfin.sh $r finish_$r ) 2>&1 | tee $CHECKS/08-finish-$r.txt; done
grep -h "FINISH_" $CHECKS/08-finish-*.txt | tee $CHECKS/08b-finish-summary.txt
for f in $CHECKS/finish_*/*/finish/store_check/part_invariants.json; do $PY -I -c 'import json,sys; d=json.load(open(sys.argv[1])); [print(k, v.get("status"), v.get("raw_link"), v.get("problems") or "") for k, v in d["parts"].items()]' $f; done | tee $CHECKS/08c-raw-links.txt
$PY -I teams/02-data-b/pipeline/run/finish_fetch.py release --rehearsal --scope pretraining --manifest $MANIFEST \
  --result $CHECKS/finish_east/FINISH_RESULT_east_shared.json --result $CHECKS/finish_west/FINISH_RESULT_west_shared.json --out $CHECKS/08d-release.json 2>&1 | tee $CHECKS/08d-release.txt
```
**ok:**
- `FINISH_OK math-finemath (local_only)` (east), `FINISH_OK ind-brx-indiccorp (local_only)` and `FINISH_OK ind-sa-fw2 (local_only)` (west); `FINISH_SUMMARY … failed=0` for both regions. **These three lines are the instructor's results.**
- `08c-raw-links.txt`: eight parts. The brx part, `train/ind-brx-indiccorp/part-bd-p00000.parquet`, shows `stream piece claim`. The `ind-sa-fw2` part and the six `math-finemath` parts show their own links (most likely `converter claim`, as their part stages convert the downloaded file). None has a problem.
- `RELEASE_COMPLETE accepted 3 of 3`.

**Two cheap extras (seconds each):**

1. Every finish step of each pack, from its finish receipt. On 19 Dec brx stopped at the first step (`store_check`), so `r2b`, `reconcile_check`, `reconcile_stamp`, `stamped_check` and `verify_shards` run on a stream part for the first time here:
```bash
for f in $CHECKS/finish_*/*/finish/finish_receipt.json; do $PY -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1].split("/")[-3], r.get("status"), {k: v.get("status") for k, v in r["steps"].items()})' $f; done | tee $CHECKS/08e-finish-steps.txt
```
**ok:** each pack `complete`, every step `ok` (or the receipt's word for passed), and `s3_readback` `skipped` (no S3 in a rehearsal).

2. A second finish into the same folders, which must skip all three packs (the retry fix from our 19 Dec comment, now also for a stream pack):
```bash
for r in east west; do bash ~/rfin.sh $r finish_$r 2>&1 | grep FINISH_; done | tee $CHECKS/08f-finish-again.txt
```
**ok:** `FINISH_OK <pack> (already accepted: local_only)` for all three, in a few seconds.

**If a pack fails:** paste `tail -15 $CHECKS/finish_<region>/<pack>.log` and, for a store-check failure, `grep FAIL $CHECKS/finish_<region>/<pack>/finish/logs/store_check.log`. Do not re-run before we have read it.

## 9. Extra, after the post: an S3 store and the S3 read-back (west region)

**Why:** the instructor's three results use local stores, so the finish skips its last step, the S3 read-back, and the workers never use the S3 store code. Your own bucket (made for the checkpoint tests) closes that gap for a stream pack: the west packs (`ind-brx-indiccorp` and `ind-sa-fw2`) run into an S3 store, then finish with the read-back, first in the rehearsal profile and then in the **production** profile (`UNMANAGED_RUN=1`, as no fleet controller runs here). Do this only after the three results are posted; it is not part of them. About 30 minutes; a few hundred MB in the bucket, removed at the end.

**Credentials:** from the VM's instance role, or from your usual AWS config. Never on a command line (`pidstat` showed an `HF_TOKEN` from a command line on 13 Dec). Everything goes under one new prefix, so nothing else in the bucket is touched.

**No `aws` CLI needed:** Ubuntu 24.04 has no `awscli` package in apt, and the pipeline itself only uses `boto3`. Every S3 command below is a `boto3` line.

```bash
. ~/env.sh; . ~/rs.env; cd ~/rsnode
export BUCKET=<your bucket name> AWS_DEFAULT_REGION=<its region>
export S3ROOT=s3://$BUCKET/era-v5-rehearsal/$RUN_ID/store_west_s3/corpus/shared
echo "export BUCKET=$BUCKET AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION S3ROOT=$S3ROOT" >> ~/rs.env
echo $S3ROOT
$PY -I -c 'import boto3; print("boto3", boto3.__version__); print(boto3.client("sts").get_caller_identity()["Arn"])'
$PY -I -c 'import boto3,os; r=boto3.client("s3").list_objects_v2(Bucket=os.environ["BUCKET"], Prefix="era-v5-rehearsal/", MaxKeys=5); print(r.get("KeyCount", 0), "objects under era-v5-rehearsal/")'
```
**ok:** `S3ROOT` ends in `/era-v5-rehearsal/rs-7915bc99/store_west_s3/corpus/shared` (the finish requires `/<RUN_ID>/` and `/corpus/shared`); a `boto3` version and an ARN; `0 objects under era-v5-rehearsal/`. More than 0: stop, the prefix is in use.

**Workers into the S3 store** (the same script with the store swapped):
```bash
sed 's#STORE=$PWD/out/$RUN_ID/store_$r/corpus/shared#STORE=$S3ROOT#; s#LOG_DIR=$CHECKS/sup_$p#LOG_DIR=$CHECKS/s3sup_$p#; s#status/$p.json#status/s3_$p.json#; s#WORK_ROOT=out/work_${r}_$p#WORK_ROOT=out/work_s3_$p#; s#mkdir -p $STORE #mkdir -p #' ~/rsup.sh > ~/rsup3.sh   # no local folder named s3:
grep -n "STORE=\|LOG_DIR=\|mkdir" ~/rsup3.sh
for p in $(cat out/stage_west/control/PACKS.txt); do ( time bash ~/rsup3.sh west $p ) 2>&1 | tee $CHECKS/09-s3-workers-$p.txt; done
grep -h "COMPLETE\|FAILED" $CHECKS/09-s3-workers-*.txt
$PY -I -c 'import boto3,os; b,_,p=os.environ["S3ROOT"][5:].partition("/"); r=boto3.client("s3").list_objects_v2(Bucket=b, Prefix=p+"/done/"); print([o["Key"].rsplit("/",1)[-1] for o in r.get("Contents",[])])' | tee $CHECKS/09a-s3-done-markers.txt
```
**ok:** `STORE=$S3ROOT` in the script, and no `$STORE` in its `mkdir`; both packs `COMPLETE`; two done markers listed (`ind-brx-indiccorp--data__bd.txt--p00000.json`, `ind-sa-fw2--data__san_Deva__train__000_00000.parquet.json`).

**Finish with the S3 read-back, rehearsal profile, then production:**
```bash
F="env REGION=west S3_STORE=$S3ROOT CONTROL=out/stage_west/control WORK=$HOME/v5bench/rs_fwork_s3"
( time $F RECEIPTS=$CHECKS/finish_s3_rehearsal FINISH_PROFILE=rehearsal NO_S3_READBACK=0 bash teams/02-data-b/pipeline/run/finish_all.sh ) 2>&1 | tee $CHECKS/09b-s3-finish-rehearsal.txt
( time $F RECEIPTS=$CHECKS/finish_s3_production FINISH_PROFILE=production UNMANAGED_RUN=1 bash teams/02-data-b/pipeline/run/finish_all.sh ) 2>&1 | tee $CHECKS/09c-s3-finish-production.txt
for f in $CHECKS/finish_s3_*/*/finish/finish_receipt.json; do $PY -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1].split("/")[-4], sys.argv[1].split("/")[-3], r.get("status"), r.get("completion"), r["steps"].get("s3_readback", {}).get("status"))' $f; done | tee $CHECKS/09d-s3-readback.txt
```
**ok:**
- Rehearsal: `FINISH_OK ind-brx-indiccorp (s3_verified)` and `FINISH_OK ind-sa-fw2 (s3_verified)`, not `local_only`.
- Production: the same two `FINISH_OK … (s3_verified)`, and `FINISH_SUMMARY … failed=0 profile=production`. This would be the first production-profile finish of a stream pack.
- `09d`: each receipt `complete`, `s3_verified`, with `s3_readback` passed.
- A refusal in production is worth reading before anything else: paste it, with `tail -15 $CHECKS/finish_s3_production/<pack>.log`.

**Clean up the bucket** (only this run's prefix). A small script that lists what it would delete, and deletes only with `--yes`:
```bash
cat > ~/s3clean.py <<'PY'
import os, sys, boto3
bucket, prefix = os.environ["BUCKET"], f"era-v5-rehearsal/{os.environ['RUN_ID']}/"
assert prefix.startswith("era-v5-rehearsal/rs-") and prefix.endswith("/"), prefix   # never anything wider than this run
s3 = boto3.client("s3")
keys = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix) for o in page.get("Contents", [])]
print(len(keys), "objects under", f"s3://{bucket}/{prefix}"); print("\n".join(keys[:5]))
if "--yes" in sys.argv:
    for i in range(0, len(keys), 1000):
        s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})
    left = s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("KeyCount", 0)
    print("deleted; left:", left)
PY
$PY -I ~/s3clean.py          # look at the count and the first keys
$PY -I ~/s3clean.py --yes    # then delete them
```
**ok:** the first run lists only keys under `era-v5-rehearsal/rs-7915bc99/`; the second ends with `deleted; left: 0`.

## 10. Bring it back

```bash
du -sh $CHECKS; grep -rlE 'hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}' $CHECKS; echo "token files: $?  (1 = none found)"
cp ~/rs/out/caps_rehearsal.csv $MANIFEST $CHECKS/
tar -czf ~/v5bench/rs-7915bc99.tgz -C ~/v5bench rs-7915bc99 && ls -lh ~/v5bench/rs-7915bc99.tgz
```
Laptop:
```bash
D=<evidence folder on your machine>; scp VM:~/v5bench/rs-7915bc99.tgz $D/ && tar -xzf $D/rs-7915bc99.tgz -C $D && ls $D/rs-7915bc99
```
Then stop the VM (stop, not terminate).

## 11. Extras: the real run's managed setup on S3 with a requeue, the dispatch order, the warm stage server

**Why:** three paths the real run uses had not run end to end. Do A and B; C is optional. Do them before the bucket clean-up: A uses the bucket, under the same `era-v5-rehearsal/$RUN_ID/` prefix, so `~/s3clean.py` removes it too. At the end: run the clean-up (end of step 9), archive and copy again (step 10), then stop the VM.

```bash
. ~/env.sh; . ~/rs.env; cd ~/rsnode; pwd       # /home/ubuntu/rsnode
```

### 11A. A managed run on S3, finished in production with the fleet spec, then a requeue (about 30 min)

The real run: TSAI's launcher writes a fence record for every slot before the node starts, workers run with `ERA_FENCE_SLOT` and `ERA_ATTEMPT`, and the finish runs in the production profile with `FLEET_SPEC`. After a worker is replaced by a new attempt, a stale winner is taken out with `requeue` and its part is redone by the new attempt. All of it here on an S3 store, with the west packs.

**Setup: a new store, its fence record (as the launcher writes it), the fleet spec, and a managed copy of the worker script:**
```bash
export S3M=s3://$BUCKET/era-v5-rehearsal/$RUN_ID/store_west_mgd/corpus/shared FS=$CHECKS/fleet_spec_west.json; echo "export S3M=$S3M FS=$FS" >> ~/rs.env
echo '{"slots": {"west-1": {"region": "us-west-2"}}}' > $FS
cat > ~/s3json.py <<'PY'
# usage: s3json.py put <s3 key under the store> '<json>'  |  s3json.py get <key>  |  s3json.py time <key>   (store = $S3M)
import json, os, sys, boto3
b, _, p = os.environ["S3M"][5:].partition("/"); s3 = boto3.client("s3"); key = f"{p}/{sys.argv[2]}"
if sys.argv[1] == "put":
    s3.put_object(Bucket=b, Key=key, Body=json.dumps(json.loads(sys.argv[3])).encode()); print("put", sys.argv[2])
elif sys.argv[1] == "get":
    print(s3.get_object(Bucket=b, Key=key)["Body"].read().decode())
else:
    print(s3.head_object(Bucket=b, Key=key)["LastModified"].timestamp())
PY
$PY -I ~/s3json.py put _fleet/fence/west-1.json '{"slot": "west-1", "attempt": "w1", "history": []}' | tee $CHECKS/11a-fence-w1.txt
sed 's#STORE=$PWD/out/$RUN_ID/store_$r/corpus/shared#STORE=$S3M#; s#LOG_DIR=$CHECKS/sup_$p#LOG_DIR=$CHECKS/mgdsup_$p#; s#status/$p.json#status/mgd_$p.json#; s#WORK_ROOT=out/work_${r}_$p#WORK_ROOT=out/work_mgd_$p#; s#mkdir -p $STORE #mkdir -p #; s#^unset ERA_FENCE_SLOT ERA_ATTEMPT ERA_FLEET_MANAGED#unset ERA_FLEET_MANAGED; export ERA_FENCE_SLOT=$r-1 ERA_ATTEMPT=${ATTEMPT:?set ATTEMPT}#; s#^echo "region $r pack $p #echo "region $r pack $p attempt $ERA_ATTEMPT #' ~/rsup.sh > ~/rsupm.sh
grep -n "STORE=\|ERA_\|mkdir" ~/rsupm.sh
```
**ok:** `put _fleet/fence/west-1.json`; the script shows `STORE=$S3M`, `export ERA_FENCE_SLOT=$r-1 ERA_ATTEMPT=${ATTEMPT:?…}`, and no `$STORE` in its `mkdir`.

**A1. Attempt `w1` runs both west packs; the production finish with the fleet spec accepts them:**
```bash
pid(){ $PY -I -c 'import json,sys; print(json.loads(open(sys.argv[1]).readline())["part"])' out/stage_west/control/$1/queue.jsonl; }     # the part id of a one-part pack
for p in ind-brx-indiccorp ind-sa-fw2; do ( time ATTEMPT=w1 bash ~/rsupm.sh west $p ) 2>&1 | tee $CHECKS/11a1-workers-$p.txt; done
grep -h "COMPLETE\|FAILED" $CHECKS/11a1-workers-*.txt
for p in ind-brx-indiccorp ind-sa-fw2; do $PY -I -c 'import json,sys; m=json.loads(sys.stdin.read()); print(m["part"][:40], "attempt_token", m.get("attempt_token"), "fence_generation", m.get("fence_generation"))' <<< "$($PY -I ~/s3json.py get done/$(pid $p).json)"; done | tee $CHECKS/11a1-markers.txt
F="env REGION=west S3_STORE=$S3M CONTROL=out/stage_west/control WORK=$HOME/v5bench/rs_fwork_mgd FLEET_SPEC=$FS FINISH_PROFILE=production"
( time $F RECEIPTS=$CHECKS/finish_mgd_1 bash teams/02-data-b/pipeline/run/finish_all.sh ) 2>&1 | tee $CHECKS/11a1-finish-production.txt
```
**ok:** both packs `COMPLETE` with `attempt w1` in the first line; both markers `attempt_token w1`; then `FINISH_OK ind-brx-indiccorp (s3_verified)`, `FINISH_OK ind-sa-fw2 (s3_verified)`, `FINISH_SUMMARY … failed=0 profile=production`. This is the real run's finish: managed, fleet spec, production, S3.

**A2. A replacement attempt: `w1` is fenced 5 s after its last winner (the `ind-sa-fw2` marker, as that pack ran second), so that winner falls inside the fence window. The finish must refuse it:**
```bash
SA=$(pid ind-sa-fw2)
T=$($PY -I ~/s3json.py time done/$SA.json); echo "last w1 winner $SA at $T (S3 clock)" | tee $CHECKS/11a2-fence-moved.txt
$PY -I ~/s3json.py put _fleet/fence/west-1.json "{\"slot\": \"west-1\", \"attempt\": \"w2\", \"history\": [{\"attempt\": \"w1\", \"fenced_at\": $(python3 -c "print($T + 5)")}]}" | tee -a $CHECKS/11a2-fence-moved.txt
$F RECEIPTS=$CHECKS/finish_mgd_2 bash teams/02-data-b/pipeline/run/finish_all.sh 2>&1 | grep FINISH_ | tee $CHECKS/11a2-finish-refuses.txt
```
**ok:** `FINISH_OK ind-brx-indiccorp (s3_verified)` (its winner is minutes older than the fence), and `FINISH_FAILED ind-sa-fw2: plan refused: … committed at … by attempt w1, which was fenced at …`.

**A3. The requeue takes out the stale winner (dry run, then `--apply`), on S3:**
```bash
FF=teams/02-data-b/pipeline/run/finish_fetch.py; Q=out/stage_west/control/ind-sa-fw2/queue.jsonl
EV="rehearsal 20 Dec: w1 fenced inside the window on purpose (runbook 11A), the replacement-attempt path"
$PY -I $FF requeue --store $S3M --queue $Q --fleet-spec $FS --region west --evidence "$EV" | tee $CHECKS/11a3-requeue-dry.txt
$PY -I $FF requeue --store $S3M --queue $Q --fleet-spec $FS --region west --evidence "$EV" --apply | tee $CHECKS/11a3-requeue-apply.txt
$PY -I -c 'import boto3,os; b,_,p=os.environ["S3M"][5:].partition("/"); s3=boto3.client("s3"); [print(d, [o["Key"].rsplit("/",1)[-1] for o in s3.list_objects_v2(Bucket=b, Prefix=f"{p}/{d}/").get("Contents",[])]) for d in ("done", "quarantine/done")]' | tee -a $CHECKS/11a3-requeue-apply.txt
```
**ok:** the dry run prints `would_requeue` with the `ind-sa-fw2` part and its reason; `--apply` prints `requeued` with the same; then `done` holds only the brx marker, and `quarantine/done` one copy of the `ind-sa-fw2` marker.

**A4. The new attempt `w2` redoes the part; the production finish accepts both packs again:**
```bash
( time ATTEMPT=w2 bash ~/rsupm.sh west ind-sa-fw2 ) 2>&1 | tee $CHECKS/11a4-workers-w2.txt
$PY -I ~/s3json.py get done/$SA.json | $PY -I -c 'import json,sys; m=json.load(sys.stdin); print("new marker: attempt_token", m.get("attempt_token"), "object prefix", m["attempt"])' | tee $CHECKS/11a4-redone.txt
( time $F RECEIPTS=$CHECKS/finish_mgd_3 bash teams/02-data-b/pipeline/run/finish_all.sh ) 2>&1 | tee $CHECKS/11a4-finish-production.txt
```
**ok:** `COMPLETE … 1 of 1` with `attempt w2`; the new marker names `w2`; then both packs `FINISH_OK … (s3_verified)`, `profile=production`. **Note** the object prefix in `11a4-redone.txt` against the one in the quarantined copy (the 19 Dec runbook's open question): the same prefix means `w2` re-published `w1`'s already uploaded objects after checking each one against its own output; another prefix means it uploaded new ones. Either is allowed; write down which.

### 11B. Dispatch order (about 5 min, local)

TSAI's node launcher sets `DISPATCH_FILE` for every pack that has a `dispatch.jsonl` (README, "Dispatch order"). A sidecar with one part per group and two workers: they should start in different groups, not on queue lines 1 and 2.
```bash
p=math-finemath; Q=out/stage_east/control/$p/queue.jsonl; D=teams/02-data-b/pipeline/run/dolma_dispatch.py
$PY -I $D build --queue $Q --pack $p --out $CHECKS/dispatch.jsonl --max-children 1 | tee $CHECKS/11b-dispatch.txt
$PY -I $D verify --queue $Q --dispatch $CHECKS/dispatch.jsonl | tee -a $CHECKS/11b-dispatch.txt
( unset ERA_FENCE_SLOT ERA_ATTEMPT ERA_FLEET_MANAGED; export DISPATCH_FILE=$CHECKS/dispatch.jsonl QUEUE=$Q VERIFY_SAMPLE=out/stage_east/control/$p/verify_sample.json
  export STORE=$PWD/out/store_disp/corpus/shared WORK_ROOT=out/work_disp LOG_DIR=$CHECKS/disp STAGES_TEMPLATE=teams/02-data-b/pipeline/stages_packs/stages_top1m_$p.json
  export DATASET_VERSION=corpus-v1 PREFIX=disp IDLE_SHUTDOWN=60 V5_EVENTS_DIR=$HOME/v5bench/events; mkdir -p $STORE $LOG_DIR
  bash teams/02-data-b/pipeline/start_workers.sh start 2 )
sleep 60; for c in out/store_disp/corpus/shared/claims/*.json; do id=$(basename $c .json); echo "$id queue line $(grep -n "\"$id\"" $Q | cut -d: -f1)"; done | tee -a $CHECKS/11b-dispatch.txt
head -c 200 $CHECKS/dispatch.jsonl; echo
( export LOG_DIR=$CHECKS/disp WORK_ROOT=out/work_disp; bash teams/02-data-b/pipeline/start_workers.sh stop )
```
**ok:** `DISPATCH_OK`; after 60 s, two claims on queue lines that are **not** 1 and 2 (the sidecar's first two entries; with six groups of one part, most likely lines 1 and 4). Lines 1 and 2 mean the sidecar was not used.

**A sidecar for another queue must stop the worker:**
```bash
( p=ind-sa-fw2; C=out/stage_west/control/$p; unset ERA_FENCE_SLOT ERA_ATTEMPT ERA_FLEET_MANAGED; export DISPATCH_FILE=$CHECKS/dispatch.jsonl QUEUE=$C/queue.jsonl VERIFY_SAMPLE=$C/verify_sample.json
  export STORE=$PWD/out/store_disp2/corpus/shared WORK_ROOT=out/work_disp2 LOG_DIR=$CHECKS/disp2 STAGES_TEMPLATE=teams/02-data-b/pipeline/stages_packs/stages_top1m_$p.json
  export DATASET_VERSION=corpus-v1 PREFIX=disp2 IDLE_SHUTDOWN=60 V5_EVENTS_DIR=$HOME/v5bench/events; mkdir -p $STORE $LOG_DIR
  bash teams/02-data-b/pipeline/start_workers.sh start 1 )
sleep 20; tail -3 $CHECKS/disp2/disp2-w1.log | tee $CHECKS/11b2-dispatch-wrong-queue.txt
ls out/store_disp2/corpus/shared/claims 2>/dev/null | wc -l | tee -a $CHECKS/11b2-dispatch-wrong-queue.txt
( export LOG_DIR=$CHECKS/disp2 WORK_ROOT=out/work_disp2; bash teams/02-data-b/pipeline/start_workers.sh stop )
```
**ok:** a refusal naming `DISPATCH_FILE` (it names no part of this queue), the worker has exited, and 0 claims. The log may be empty until the worker exits (its output is buffered): if `tail` shows nothing after 20 s, wait 20 s more.

### 11C. The warm stage server (optional, about 10 min, local)

`ind-sa-fw2` again into its own local store with `STAGE_WARM=1`, then its outputs are compared with step 7's, object by object. The warm path falls back to the normal one without a word on an error, so a second window must see the server while a stage runs.
```bash
sed 's#store_$r/corpus/shared#store_${r}_warm/corpus/shared#; s#LOG_DIR=$CHECKS/sup_$p#LOG_DIR=$CHECKS/warmsup_$p#; s#status/$p.json#status/warm_$p.json#; s#WORK_ROOT=out/work_${r}_$p#WORK_ROOT=out/work_warm_$p#' ~/rsup.sh > ~/rsupw.sh
grep -n "STORE=" ~/rsupw.sh
( time STAGE_WARM=1 bash ~/rsupw.sh west ind-sa-fw2 ) 2>&1 | tee $CHECKS/11c-warm.txt
```
Second window (`Ctrl-a c`, then `. ~/env.sh; . ~/rs.env; cd ~/rsnode`), a minute in, while a stage runs:
```bash
ps -ef --forest | grep -B1 -A3 "[s]tage_warm.py serve" | tee $CHECKS/11c-warm-ps.txt
```
After the run:
```bash
$PY -I - out/$RUN_ID/store_west/corpus/shared out/$RUN_ID/store_west_warm/corpus/shared <<'PY' | tee $CHECKS/11c2-warm-compare.txt
import json, sys, glob
def outs(S):
    d = {}
    for f in glob.glob(S + "/done/ind-sa-fw2*.json"):
        m = json.load(open(f))
        for o in m["outputs"]:
            d[(m["part"], o["key"].split("/", 3)[-1])] = (o["sha256"], o["bytes"])
    return d
a, b = outs(sys.argv[1]), outs(sys.argv[2])
print("objects", len(a), len(b), "same names", set(a) == set(b), "same bytes", sum(a[k] == b.get(k) for k in a), "of", len(a))
for k in sorted(set(a) | set(b)):
    if a.get(k) != b.get(k):
        print("DIFF", k, a.get(k), b.get(k))
PY
ps -ef | grep -c "[s]tage_warm.py serve" | tee -a $CHECKS/11c2-warm-compare.txt
```
**ok:** `COMPLETE`; `11c-warm-ps.txt` shows a `stage_warm.py serve` process per worker with the stage as its child (no server there means the warm path was not used: note it, and the compare says nothing about it); the same object names and the same bytes for every shard and parquet object (a small file that records a time or a path may differ: list it); 0 servers left after the run. Compare the time with `07-workers-ind-sa-fw2.txt` (3 min 50 s).

### 11D. Then

Clean up the bucket (end of step 9: `$PY -I ~/s3clean.py`, then `--yes`), archive and copy again (step 10), and stop the VM.
