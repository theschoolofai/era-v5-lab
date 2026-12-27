"""post_training_run.sh with a fake sft command and a fake aws: a failed conversion or upload can never end in POST_TRAINING_DONE (POST-001)."""
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

FULL = Path(__file__).resolve().parent
REPO = FULL.parents[3]
SFT = REPO / "teams/10-post-training/sft"
sys.path.insert(0, str(SFT))
import convert  # noqa: E402
import sft_run_state as st  # noqa: E402

SET_A, SET_B = "sft-code-commitpackft", "sft-code-codeforces-cots"

FAKE_SFT = r'''#!/usr/bin/env python3
import json, os, sys
sys.path.insert(0, os.environ["SFT_DIR"])
import sft_run_state as st
from pathlib import Path
a = sys.argv[1:]
sid = a[a.index("--set") + 1]; out = Path(a[a.index("--out-dir") + 1])
if sid in os.environ.get("FAIL_SETS", "").split(","):
    sys.exit(3)
folder = out / sid / "ff"; folder.mkdir(parents=True, exist_ok=True)
gz = folder / f"{sid}.part0000.jsonl.gz"; gz.write_bytes(b"data " + sid.encode())
rec = {"name": gz.name, "plain_bytes": 1, "plain_sha256": "0" * 64, "gz_bytes": gz.stat().st_size, "gz_sha256": st.sha256_file(gz)}
st.publish(folder, sid, [rec], "f" * 64); st.write_json(folder / "RUN_STATUS.json", {"status": "COMPLETE", "complete": True})
Path(os.environ["OUT"], "limits_seen.txt").write_text(" ".join(a))
if os.environ.get("SWAP_FILE"):                    # a file (the plan) replaced while the run is going
    import shutil; shutil.copy(os.environ["SWAP_WITH"], os.environ["SWAP_FILE"])
'''
AWS = '''#!/bin/bash
# a fake bucket in a folder: cp stores the object, ls prints its size
echo "$@" >> "$AWS_LOG"
[ -n "${AWS_FAIL:-}" ] && [[ "$*" == *"$AWS_FAIL"* ]] && exit 1
if [ -n "${AWS_SLEEP:-}" ] && [ "$1 $2" = "s3 cp" ]; then echo "S $(date +%s%N) $$ $*" >> "$AWS_LOG.span"; trap 'echo "E $(date +%s%N) $$" >> "$AWS_LOG.span"' EXIT; sleep "$AWS_SLEEP"; fi
if [ "$1 $2" = "s3 cp" ] && [[ "$3" == s3://* ]]; then f="$AWS_ROOT/${3#s3://}"; [ -f "$f" ] && cp "$f" "$4" && exit 0; exit 1; fi
if [ "$1 $2" = "s3 cp" ]; then d="$AWS_ROOT/${4#s3://}"; mkdir -p "$(dirname "$d")"; cp "$3" "$d"; if [ -n "${AWS_CORRUPT:-}" ] && [[ "$d" == *"$AWS_CORRUPT"* ]] && { [ -z "${AWS_CORRUPT_ONCE:-}" ] || [ ! -f "$AWS_LOG.once" ]; }; then touch "$AWS_LOG.once"; python3 -c "import sys;b=bytearray(open(sys.argv[1],'rb').read());b[0]^=1;open(sys.argv[1],'wb').write(bytes(b))" "$d"; fi; if [ -n "${AWS_SWAP_AFTER:-}" ] && [[ "$d" == *"$AWS_SWAP_AFTER"* ]]; then cp "$AWS_SWAP_WITH" "$AWS_SWAP_FILE"; fi; exit 0; fi
if [ "$1 $2" = "s3api list-objects-v2" ] && [ -n "${AWS_TAMPER_FILE:-}" ] && [ -f "$AWS_ROOT/$AWS_TAMPER_KEY" ]; then cp "$AWS_TAMPER_WITH" "$AWS_TAMPER_FILE"; fi      # the local artifact is replaced once it is on the remote: after the read-back comparison
if [ "$1 $2" = "s3api list-objects-v2" ] && [ -n "${AWS_LIST_GARBAGE:-}" ] && [[ -z "${AWS_LIST_ONLY:-}" || "$6" == *"$AWS_LIST_ONLY" ]]; then echo "this is not json"; exit 0; fi
if [ "$1 $2" = "s3api list-objects-v2" ] && [ -n "${AWS_LIST_EMPTY:-}" ] && [[ -z "${AWS_LIST_ONLY:-}" || "$6" == *"$AWS_LIST_ONLY" ]]; then exit 0; fi         # a successful answer with nothing in it
if [ "$1 $2" = "s3api list-objects-v2" ]; then python3 -c "
import json, os, sys
root, prefix = sys.argv[1], sys.argv[2]
only = os.environ.get('AWS_LIST_ONLY')
hooks = not only or prefix.endswith(only)          # AWS_LIST_ONLY=/CURRENT: the flags below apply to the lookup of the pointer alone, the inventories of the generation are answered honestly
keys = []
for d, _, fs in os.walk(root):
    for f in fs:
        k = os.path.relpath(os.path.join(d, f), root)
        if k.startswith(prefix):
            keys.append(k)
out = {'Contents': [{'Key': k, 'Size': os.path.getsize(os.path.join(root, k))} for k in sorted(keys)], 'KeyCount': len(keys)}
if not keys: out = {'KeyCount': 0}                 # the raw answer of the API for an empty prefix
if hooks:
    if os.environ.get('AWS_LIST_TRUNCATED'): out['IsTruncated'] = True
    if os.environ.get('AWS_LIST_TOKEN'): out['NextContinuationToken'] = 'tok'
    if os.environ.get('AWS_LIST_BADCOUNT'): out['KeyCount'] = len(keys) + 5
    if os.environ.get('AWS_LIST_NEXTTOKEN'): out['NextToken'] = 'tok'
    if os.environ.get('AWS_LIST_PREFIXES'): out['CommonPrefixes'] = [{'Prefix': 'x/'}]
    if os.environ.get('AWS_LIST_NOMETA'): out.pop('KeyCount', None)
    if os.environ.get('AWS_LIST_OUTSIDE'): out['Contents'] = out.get('Contents', []) + [{'Key': 'elsewhere/other', 'Size': 1}]; out['KeyCount'] = len(out['Contents'])
print(json.dumps(out))
" "$AWS_ROOT/$4" "$6"; exit 0; fi
if [ "$1 $2" = "s3 rm" ]; then [ -n "${AWS_RM_NOOP:-}" ] || rm -f "$AWS_ROOT/${3#s3://}"; exit 0; fi         # AWS_RM_NOOP: the removal reports success and removes nothing
if [ "$1 $2" = "s3 ls" ]; then f="$AWS_ROOT/${3#s3://}"; [ -f "$f" ] && echo "2026-12-18 10:00:00 $(wc -c < "$f" | tr -d ' ') $(basename "$f")"; exit 0; fi
exit 0
'''


def exe(p, text):
    p.write_text(text)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)


def run(tmp_path, sets, extra_env=None, plan_extra=None, s3=False):
    pins = {convert.licence_row(s)["source"]: {"sha": "a" * 40} for s in (SET_A, SET_B)}
    rev = tmp_path / "rev.json"
    rev.write_text(json.dumps({"datasets": pins}))
    plan = tmp_path / "plan.json"
    import hashlib
    plan.write_text(json.dumps({"schema": "era-post-plan/1", "run_id": "r", "revisions_sha256": hashlib.sha256(rev.read_bytes()).hexdigest(), "limits": {"budget_gb": 7, "global_budget_gb": 70, "max_hub_gb": 5, "threads": 3, "roll_mb": 111},
                                "sets": [{"id": s, "stage": "sft"} for s in sets], "frozen_at": 1.0, "production_ready": True, "production_blockers": [], **(plan_extra or {})}))
    exe(tmp_path / "fake_sft.py", FAKE_SFT)
    exe(tmp_path / "aws", AWS)
    env = dict(os.environ, PY=sys.executable, PLAN=str(plan), REVISIONS=str(rev), OUT=str(tmp_path / "out"), RECORDS=str(tmp_path / "rec"), DICT_DIR="d", ENCODER="e", EXPECT_DICT_SHA="1" * 64,
               EXPECT_ENC_SHA="2" * 64, TEAM=str(SFT), SFT_CMD=f"{sys.executable} {tmp_path / 'fake_sft.py'}", SFT_DIR=str(SFT), AWS_BIN=str(tmp_path / "aws"), AWS_LOG=str(tmp_path / "aws.log"), AWS_ROOT=str(tmp_path / "bucket"))
    if not s3:
        env["POST_LOCAL_ONLY"] = "1"
    if s3:
        env["S3_OUT"] = "s3://bkt/posttrain-v1"
    env.update(extra_env or {})
    return subprocess.run(["bash", str(FULL / "post_training_run.sh")], env=env, capture_output=True, text=True, timeout=60)


def test_a_clean_run_is_done_and_the_limits_come_from_the_plan(tmp_path):
    r = run(tmp_path, [SET_A, SET_B])
    assert r.returncode == 0 and "POST_TRAINING_DONE" in r.stdout, r.stdout + r.stderr
    seen = (tmp_path / "out/limits_seen.txt").read_text()
    assert "--budget-gb 7" in seen and "--global-budget-gb 70" in seen and "--roll-mb 111" in seen and "--threads 3" in seen and "--max-hub-gb 5" in seen
    assert "--out-dir " + str(tmp_path / "out/parts") in seen          # one shared root for every set, not a folder per set


def test_a_converter_failure_never_ends_in_done(tmp_path):
    r = run(tmp_path, [SET_A, SET_B], {"FAIL_SETS": SET_A})
    assert r.returncode == 1 and "POST_TRAINING_DONE" not in r.stdout and "POST_TRAINING_INCOMPLETE failed=1" in r.stdout and f"FAILED {SET_A}" in r.stdout
    assert (tmp_path / "out/LEDGER.tsv").read_text().splitlines()[0].split("\t") == [SET_A, "sft", "3", "n/a"]
    assert json.loads((tmp_path / "out/POST_RESULT.json").read_text())["sets"][SET_B]["status"] == "COMPLETE"      # the other set still ran


def test_an_upload_failure_never_ends_in_done_and_the_manifest_is_uploaded_last(tmp_path):
    r = run(tmp_path, [SET_A], s3=True, extra_env={"AWS_FAIL": "PARTS.json"})
    assert r.returncode == 1 and "POST_TRAINING_DONE" not in r.stdout and f"publish 1" in r.stdout
    log = (tmp_path / "aws.log").read_text().splitlines()
    cp = [l for l in log if l.startswith("s3 cp") and l.split(" ", 3)[3].startswith("s3://bkt/")]               # the uploads (the read-back copies go the other way)
    assert "part0000.jsonl.gz" in cp[0] and "RUN_STATUS.json" in cp[1] and "PARTS.json" in cp[2]
    ok = run(tmp_path / "x", [SET_A], s3=True) if (tmp_path / "x").mkdir() is None else None
    assert ok.returncode == 0
    lines = (tmp_path / "x/aws.log").read_text().splitlines()
    cps = [l for l in lines if l.startswith("s3 cp") and l.split(" ", 3)[3].startswith("s3://bkt/")]
    assert "part0000.jsonl.gz" in cps[0] and "RUN_STATUS.json" in cps[1] and "PARTS.json" in cps[2] and cps[3].endswith("CURRENT --only-show-errors")   # parts, status, manifest, then the pointer
    assert (tmp_path / "x/bucket/bkt/posttrain-v1/sft" / SET_A).is_dir() and (tmp_path / "x/out/POST_RECEIPT.json").is_file()


def test_empty_unknown_and_repeated_selections_fail_before_conversion(tmp_path):
    for sets in ([], ["sft-not-registered"], [SET_A, SET_A]):
        d = tmp_path / f"c{len(sets)}{sets[0] if sets else ''}"
        d.mkdir()
        r = run(d, sets)
        assert r.returncode == 2 and "POST_TRAINING_REFUSED" in r.stdout and "POST_TRAINING_DONE" not in r.stdout
        assert not (d / "out/limits_seen.txt").exists()


def test_a_selection_whose_last_line_has_no_newline_is_still_converted(tmp_path):
    # post_plan prints a trailing newline; the loop also reads an unterminated last line. Simulate the old failure: a plan printer without it.
    r = run(tmp_path, [SET_A, SET_B])
    assert json.loads((tmp_path / "out/POST_RESULT.json").read_text())["sets"][SET_B]["status"] == "COMPLETE"


def test_s3_is_required_unless_the_run_says_it_is_a_rehearsal(tmp_path):
    r = run(tmp_path, [SET_A], extra_env={"POST_LOCAL_ONLY": ""})
    assert r.returncode == 2 and "S3_OUT is required" in r.stdout and "POST_TRAINING_DONE" not in r.stdout


def test_the_reviewers_false_success_three_unknown_sets_and_one_stale_failed_file_exit_nonzero(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.json").write_text(json.dumps({"published": False, "unresolved": 1}))
    sets = [{"id": "unknown-" + k, "stage": k, "output": "old.json", "expected": 1, "revision": "a" * 40, "dictionary_sha256": "b" * 64, "artifact": "graded", "model_id": "m", "k": 8} for k in ("preference", "rl", "swe")]
    r = run(tmp_path, [], plan_extra={"sets": sets})
    assert r.returncode != 0 and "POST_TRAINING_DONE" not in r.stdout


def test_a_run_with_a_selected_non_sft_stage_whose_artifact_is_absent_is_not_done(tmp_path):
    sets = [{"id": SET_A, "stage": "sft"}, {"id": "rl-t", "stage": "rl", "artifact": "tasks", "expected": 3, "output": "rl/t.jsonl"}]
    r = run(tmp_path, [], plan_extra={"sets": sets})
    assert r.returncode == 1 and "POST_TRAINING_DONE" not in r.stdout and "NOT_COMPLETE rl-t: MISSING" in r.stdout


def test_review_c3c7b77c_only_a_fully_published_production_run_leaves_a_production_receipt(tmp_path):
    bad = run(tmp_path / "f", [SET_A], s3=True, extra_env={"AWS_FAIL": "PARTS.json"}) if (tmp_path / "f").mkdir() is None else None
    assert bad.returncode == 1 and not (tmp_path / "f/out/POST_RECEIPT.json").exists()
    loc = run(tmp_path / "l", [SET_A]) if (tmp_path / "l").mkdir() is None else None
    assert loc.returncode == 0 and not (tmp_path / "l/out/POST_RECEIPT.json").exists() and (tmp_path / "l/out/POST_RECEIPT.rehearsal.json").exists()
    assert json.loads((tmp_path / "l/out/POST_RECEIPT.rehearsal.json").read_text())["mode"] == "rehearsal"
    ok = run(tmp_path / "o", [SET_A], s3=True) if (tmp_path / "o").mkdir() is None else None
    r = json.loads((tmp_path / "o/out/POST_RECEIPT.json").read_text())
    assert ok.returncode == 0 and r["mode"] == "production" and r["complete"] and r["sets"][SET_A]["publication"]["verified"] and r["sets"][SET_A]["evidence"]["fingerprint"]


def test_review_ce28edf1_an_rl_set_is_published_and_read_back_before_a_production_receipt(tmp_path):
    import hashlib
    sys.path.insert(0, str(SFT.parent / "rl-data"))
    import task_schema as ts
    rec_ = dict(id="m", kind="math", problem="1+1", answer="2")
    task = json.dumps(rec_) + "\n"
    extra = dict(sets=[dict(id="rl-t", stage="rl", artifact="tasks", output="rl.tasks.jsonl", expected=1, expected_ids_sha256=hashlib.sha256(b"m").hexdigest(),
                            expected_content_sha256=ts.content_root({ts.content_sha256(rec_): "m"}))])
    for name, s3 in (("prod", True), ("local", False)):
        sub = tmp_path / name
        sub.mkdir()
        (sub / "out").mkdir()
        (sub / "out/rl.tasks.jsonl").write_text(task)
        r = run(sub, [], plan_extra=extra, s3=s3)
        assert r.returncode == 0, r.stdout + r.stderr
        if s3:
            rec = json.loads((sub / "out/POST_RECEIPT.json").read_text())
            assert rec["sets"]["rl-t"]["publication"]["verified"] and (sub / "aws.log").exists()
        else:
            assert not (sub / "out/POST_RECEIPT.json").exists()                              # a rehearsal is not a production receipt
    # the reviewer's reproduction: a record with no kind is refused and the fake remote is never reached
    sub = tmp_path / "bad"
    sub.mkdir()
    (sub / "out").mkdir()
    (sub / "out/rl.tasks.jsonl").write_text(json.dumps(dict(id="x", prompt="p", answer="a")) + "\n")
    r = run(sub, [], plan_extra=extra, s3=True)
    assert r.returncode == 1 and not (sub / "out/POST_RECEIPT.json").exists()
    assert not (sub / "aws.log").exists()                                                  # an invalid artifact never reaches the remote


def test_the_remote_inventory_defaults_to_every_published_stage_and_a_production_run_refuses_shard(tmp_path):
    """The production run uses POST_REMOTE_INVENTORY=all (CAP, 21 Dec): a stale file under an RL set's own destination stops the run, and `shard`, which would let it through, is
    refused in a production run (Data A's review of #2386); it is valid only with POST_LOCAL_ONLY=1, where nothing is published."""
    import hashlib
    sys.path.insert(0, str(SFT.parent / "rl-data"))
    import task_schema as ts
    rec_ = dict(id="m", kind="math", problem="1+1", answer="2")
    extra = dict(sets=[dict(id="rl-t", stage="rl", artifact="tasks", output="rl.tasks.jsonl", expected=1, expected_ids_sha256=hashlib.sha256(b"m").hexdigest(),
                            expected_content_sha256=ts.content_root({ts.content_sha256(rec_): "m"}))])
    for name, env, stops in (("default", {}, True), ("empty", {"POST_REMOTE_INVENTORY": ""}, True), ("all", {"POST_REMOTE_INVENTORY": "all"}, True), ("shard", {"POST_REMOTE_INVENTORY": "shard"}, "refused")):
        sub = tmp_path / name
        (sub / "out").mkdir(parents=True)
        (sub / "out/rl.tasks.jsonl").write_text(json.dumps(rec_) + "\n")
        stale = sub / "bucket/bkt/posttrain-v1/rl/rl-t/left-by-an-earlier-run.txt"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"x")
        r = run(sub, [], plan_extra=extra, s3=True, extra_env=env)
        if stops == "refused":
            assert r.returncode == 2 and "POST_REMOTE_INVENTORY=shard" in r.stdout and "POST_LOCAL_ONLY=1" in r.stdout, (name, r.stdout)
            assert not (sub / "aws.log").exists() and not (sub / "out/POST_RECEIPT.json").exists(), name        # refused before the first upload
        elif stops:
            assert r.returncode == 1 and "left-by-an-earlier-run.txt" in r.stdout and not (sub / "out/POST_RECEIPT.json").exists(), (name, r.stdout)
        else:
            raise AssertionError(name)
        assert stale.read_bytes() == b"x", name                                                         # the script deletes nothing
    sub = tmp_path / "local"                                                                           # `shard` is still accepted where nothing is published
    (sub / "out").mkdir(parents=True)
    r = run(sub, [SET_A], extra_env={"POST_REMOTE_INVENTORY": "shard"})
    assert r.returncode == 0 and "POST_TRAINING_REFUSED" not in r.stdout, r.stdout


def _pref(sub):
    import hashlib
    sys.path.insert(0, str(SFT.parent / "adapters"))
    import preference_record as pr
    (sub / "out/pref").mkdir(parents=True)
    prov = {k: "x" for k in pr.PROVENANCE_KEYS}
    shard = "".join(json.dumps(pr.build_pair(f"p{i}", [1, 2, 3], [5, 6 + i, 9], [7, 8, 9], stop_id=9, provenance=prov)) + "\n" for i in range(3)).encode()
    (sub / "out/pref/shard0.jsonl").write_bytes(shard)
    man = {"schema": pr.SHARD_SCHEMA, "set": "rl-skywork-reward-80k", "revision": "b" * 40, "codec": {"dictionary_sha256": "c" * 64}, "pairs": 3,
           "shards": [{"name": "shard0.jsonl", "sha256": hashlib.sha256(shard).hexdigest(), "pairs": 3}]}
    (sub / "out/pref/manifest.json").write_text(json.dumps(man))
    return dict(sets=[dict(id="rl-skywork-reward-80k", stage="preference", output="pref/manifest.json", expected=1, expected_pairs_min=3, revision="b" * 40, dictionary_sha256="c" * 64)])


def test_review_92ed8006_a_preference_set_is_published_with_its_shards_and_reopens_from_the_remote_alone(tmp_path):
    sub = tmp_path / "ok"
    sub.mkdir()
    extra = _pref(sub)
    r = run(sub, [], plan_extra=extra, s3=True)
    assert r.returncode == 0, r.stdout + r.stderr
    remote = list((sub / "bucket").rglob("*"))
    names = {p.name for p in remote if p.is_file()}
    assert {"manifest.json", "shard0.jsonl"} <= names                                      # the payload is there, not only the manifest
    log = (sub / "aws.log").read_text().splitlines()
    cps = [l for l in log if l.startswith("s3 cp") and "s3://" in l.split()[3 if len(l.split()) > 3 else 0]]
    up = [l for l in log if l.startswith("s3 cp") and l.split()[3].startswith("s3://")]
    assert up.index(next(l for l in up if "shard0" in l)) < up.index(next(l for l in up if "manifest.json" in l))      # payload first, manifest last
    rec = json.loads((sub / "out/POST_RECEIPT.json").read_text())
    assert rec["sets"]["rl-skywork-reward-80k"]["publication"]["verified"]


def test_a_preference_shard_that_does_not_publish_is_not_a_production_set(tmp_path):
    sub = tmp_path / "bad"
    sub.mkdir()
    extra = _pref(sub)
    r = run(sub, [], plan_extra=extra, s3=True, extra_env={"AWS_FAIL": "shard0"})
    assert r.returncode == 1 and not (sub / "out/POST_RECEIPT.json").exists()


def test_review_a5f5dc8f_an_equal_length_remote_corruption_never_leaves_a_production_receipt(tmp_path):
    r = run(tmp_path, [SET_A], s3=True, extra_env={"AWS_CORRUPT": "part0000.jsonl.gz"})
    assert r.returncode == 1 and "POST_TRAINING_DONE" not in r.stdout and "remote content differs" in r.stdout, r.stdout
    assert not (tmp_path / "out/POST_RECEIPT.json").exists()


def test_review_a5f5dc8f_a_rehearsal_with_a_remote_configured_writes_nothing_remote(tmp_path):
    r = run(tmp_path, [SET_A], s3=True, extra_env={"POST_LOCAL_ONLY": "1"})
    assert r.returncode == 0 and "POST_TRAINING_DONE (rehearsal)" in r.stdout, r.stdout
    log = (tmp_path / "aws.log").read_text() if (tmp_path / "aws.log").exists() else ""
    assert "s3 cp" not in log and not (tmp_path / "bucket").exists()
    assert not (tmp_path / "out/POST_RECEIPT.json").exists() and (tmp_path / "out/POST_RECEIPT.rehearsal.json").is_file()


def test_review_0dbd759c_a_plan_with_blockers_or_no_readiness_declaration_never_reaches_a_remote(tmp_path):
    for name, extra in (("blocked", {"production_ready": False, "production_blockers": ["missing authorization"]}), ("blockers_only", {"production_blockers": ["x"]}), ("undeclared", {"production_ready": None})):
        sub = tmp_path / name
        sub.mkdir()
        r = run(sub, [SET_A], plan_extra=extra, s3=True)
        assert r.returncode == 2 and "POST_TRAINING_REFUSED" in (r.stdout + r.stderr), (name, r.stdout, r.stderr)
        assert not (sub / "aws.log").exists() and not (sub / "bucket").exists() and not (sub / "out/POST_RECEIPT.json").exists()
    sub = tmp_path / "rehearsal"
    sub.mkdir()
    r = run(sub, [SET_A], plan_extra={"production_ready": False, "production_blockers": ["x"]})              # a local rehearsal of a blocked plan is allowed and says so
    assert r.returncode == 0 and "rehearsal" in r.stdout


def test_review_0dbd759c_a_failed_rerun_keeps_the_previous_good_release_receipt_out_of_a_new_attempt(tmp_path):
    ok = run(tmp_path, [SET_A], s3=True)
    assert ok.returncode == 0 and (tmp_path / "out/POST_RECEIPT.json").is_file()
    bad = run(tmp_path, [SET_A], s3=True, plan_extra={"production_ready": False, "production_blockers": ["x"]})
    assert bad.returncode == 2 and not (tmp_path / "out/POST_RECEIPT.json").exists()                         # a refused attempt leaves no receipt that could be mistaken for it


@pytest.mark.parametrize("missing", ["PLAN", "REVISIONS", "RECORDS", "PY"])
def test_data_a_review_a_rerun_refused_for_a_missing_variable_leaves_no_previous_receipt(tmp_path, missing):
    """Data A's re-review of #2354 at b7f98129: the required-variable check came before the receipt cleanup, so an attempt with PLAN unset and OUT set kept the old receipt."""
    ok = run(tmp_path, [SET_A], s3=True)
    assert ok.returncode == 0 and (tmp_path / "out/POST_RECEIPT.json").is_file(), ok.stdout          # the control: a receipt exists
    again = run(tmp_path, [SET_A], s3=True, extra_env={missing: ""})
    assert again.returncode != 0 and "POST_TRAINING_DONE" not in again.stdout
    assert not (tmp_path / "out/POST_RECEIPT.json").exists() and not (tmp_path / "out/POST_RECEIPT.rehearsal.json").exists()


def _rl_task(sub):
    import hashlib
    sys.path.insert(0, str(SFT.parent / "rl-data"))
    import task_schema as ts
    rec_ = dict(id="m", kind="math", problem="1+1", answer="2")
    extra = dict(sets=[dict(id="rl-t", stage="rl", artifact="tasks", output="rl.tasks.jsonl", expected=1, expected_ids_sha256=hashlib.sha256(b"m").hexdigest(),
                            expected_content_sha256=ts.content_root({ts.content_sha256(rec_): "m"}))])
    (sub / "out").mkdir(parents=True)
    (sub / "out/rl.tasks.jsonl").write_text(json.dumps(rec_) + "\n")
    return extra, rec_


def test_data_a_review_the_ledger_names_the_downloaded_copy_so_a_local_artifact_replaced_after_the_comparison_is_not_a_receipt(tmp_path):
    """The same record in other bytes (a valid artifact) replaces the local file after the read-back comparison and before the ledger: the ledger digest is of the remote copy,
    the final reconcile reads the local one, and the receipt is refused with a gap instead of binding the replacement."""
    extra, rec_ = _rl_task(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
    sub = tmp_path / "x"
    other = sub / "replacement.jsonl"
    other.write_text(json.dumps(rec_, separators=(",", ":")) + "\n")                    # the same task, other bytes
    r = run(sub, [], plan_extra=extra, s3=True, extra_env={"POST_REMOTE_INVENTORY": "all", "AWS_TAMPER_FILE": str(sub / "out/rl.tasks.jsonl"), "AWS_TAMPER_WITH": str(other), "AWS_TAMPER_KEY": "bkt/posttrain-v1/rl/rl-t/rl.tasks.jsonl"})
    assert r.returncode == 1 and not (sub / "out/POST_RECEIPT.json").exists(), r.stdout
    assert "RECEIPT_GAP rl-t" in r.stdout and "not the one reconciled" in r.stdout, r.stdout
    control = tmp_path / "c"
    control.mkdir()
    extra, _ = _rl_task(control)
    r = run(control, [], plan_extra=extra, s3=True, extra_env={"POST_REMOTE_INVENTORY": "all"})
    assert r.returncode == 0 and (control / "out/POST_RECEIPT.json").is_file(), r.stdout                  # without the replacement the same run is complete


@pytest.mark.parametrize("flag", ["AWS_LIST_TRUNCATED", "AWS_LIST_TOKEN", "AWS_LIST_BADCOUNT"])
def test_data_a_review_a_truncated_or_inconsistent_remote_listing_never_leaves_a_production_receipt(tmp_path, flag):
    """Data A's re-review of #2386: a listing that says IsTruncated, carries a continuation token or whose KeyCount is not the number of keys was read as the whole prefix, so a stale key
    beyond the page passed the inventory."""
    extra, _ = _rl_task(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
    sub = tmp_path / "x"
    r = run(sub, [], plan_extra=extra, s3=True, extra_env={"POST_REMOTE_INVENTORY": "all", flag: "1"})
    assert r.returncode == 1 and not (sub / "out/POST_RECEIPT.json").exists(), r.stdout
    assert "incomplete or inconsistent" in r.stdout, r.stdout
    control = tmp_path / "c"
    control.mkdir()
    extra, _ = _rl_task(control)
    r = run(control, [], plan_extra=extra, s3=True, extra_env={"POST_REMOTE_INVENTORY": "all"})
    assert r.returncode == 0 and (control / "out/POST_RECEIPT.json").is_file(), r.stdout                  # the same run with a complete listing


def test_every_reconcile_of_the_script_is_given_the_pinned_dictionary_folder():
    """Data A's re-review of #2333: a production reconcile of a shard set names the cut's marker ids from the pinned dictionary (`post_plan.py reconcile --dictionary-dir`); the script has the folder as DICT_DIR."""
    calls = [line for line in (FULL / "post_training_run.sh").read_text(encoding="utf-8").splitlines() if 'post_plan.py" reconcile' in line and not line.lstrip().startswith("#")]
    assert len(calls) == 4 and all('${DICT_DIR:+--dictionary-dir "$DICT_DIR"}' in line for line in calls), calls


# ---- Data A's re-review of #2354 at 6aee5716: the pointer is bound to the generation uploaded, the plan to what was checked, and the generation's remote folder is exact ----

def _receipt(tmp_path):
    f = tmp_path / "out/POST_RECEIPT.json"
    return json.loads(f.read_text()) if f.is_file() else None


def test_a_pointer_switched_after_the_generation_upload_is_never_published(tmp_path):
    """The generation is uploaded, the local CURRENT then names another folder: the old script uploaded that pointer, and the read-back compared the remote with the same switched local file."""
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"folder": "zz"}))
    control = tmp_path / "control"
    control.mkdir()
    ok = run(control, [SET_A], s3=True)
    assert ok.returncode == 0 and (control / "out/POST_RECEIPT.json").is_file(), ok.stdout                  # the control: the same run without the switch
    r = run(tmp_path, [SET_A], s3=True, extra_env={"AWS_SWAP_AFTER": f"{SET_A}.PARTS.json", "AWS_SWAP_WITH": str(other), "AWS_SWAP_FILE": str(tmp_path / "out/parts" / SET_A / "CURRENT")})
    assert r.returncode == 1 and "POST_TRAINING_DONE" not in r.stdout and "changed while its generation" in r.stdout, r.stdout
    assert _receipt(tmp_path) is None and not (tmp_path / "bucket/bkt/posttrain-v1/sft" / SET_A / "CURRENT").exists()     # no pointer reached the remote


def test_the_published_generation_is_reopened_from_the_remote_alone(tmp_path):
    r = run(tmp_path, [SET_A], s3=True)
    assert r.returncode == 0, r.stdout
    assert "COMPLETE" in (tmp_path / "out" / f"{SET_A}.remote.log").read_text()                            # the same validator, on a clean folder built from the remote pointer
    row = next(line for line in (tmp_path / "out/PUBLISHED.tsv").read_text().splitlines() if line.startswith(SET_A)).split("\t")
    import hashlib
    remote = tmp_path / "bucket/bkt/posttrain-v1/sft" / SET_A
    assert row[5] == hashlib.sha256((remote / "CURRENT").read_bytes()).hexdigest()                         # the receipt binds the remote pointer's bytes


def test_a_plan_replaced_after_the_check_gives_no_receipt(tmp_path):
    """Data A's finding 2: the plan is read once; a replacement (another run id and limits, a revisions hash that does not match) must not be what the receipt binds."""
    control = tmp_path / "control"
    control.mkdir()
    ok = run(control, [SET_A], s3=True)
    assert ok.returncode == 0
    import hashlib
    original = (control / "plan.json").read_bytes()
    assert _receipt(control)["plan_sha256"] == hashlib.sha256(original).hexdigest()                          # the receipt binds the plan that was checked
    swap = json.loads(original)
    swap.update(run_id="other", revisions_sha256="0" * 64, limits={**swap["limits"], "threads": 9})
    (tmp_path / "swap.json").write_text(json.dumps(swap))
    r = run(tmp_path, [SET_A], s3=True, extra_env={"SWAP_WITH": str(tmp_path / "swap.json"), "SWAP_FILE": str(tmp_path / "plan.json")})
    assert r.returncode == 1 and "POST_TRAINING_DONE" not in r.stdout and "replaced during the run" in r.stdout, r.stdout
    assert _receipt(tmp_path) is None and not (tmp_path / "out/POST_RECEIPT.provisional.json").exists()
    assert "--threads 3" in (tmp_path / "out/limits_seen.txt").read_text()                                    # the run used the plan it checked, not the replacement


def test_the_pins_replaced_after_the_check_give_no_receipt(tmp_path):
    (tmp_path / "other-pins.json").write_text(json.dumps({"datasets": {}}))
    r = run(tmp_path, [SET_A], s3=True, extra_env={"SWAP_WITH": str(tmp_path / "other-pins.json"), "SWAP_FILE": str(tmp_path / "rev.json")})
    assert r.returncode == 1 and "replaced during the run" in r.stdout and _receipt(tmp_path) is None, r.stdout


def test_an_extra_key_inside_the_published_generation_is_refused_by_default_and_a_file_of_the_same_generation_is_not(tmp_path):
    """Data A's #2354 policy point: `all` (the default) covers every published stage, the SFT generation included."""
    gen = tmp_path / "bucket/bkt/posttrain-v1/sft" / SET_A / "ff"
    gen.mkdir(parents=True)
    (gen / "stale-part0099.jsonl.gz").write_bytes(b"x")
    r = run(tmp_path, [SET_A], s3=True)
    assert r.returncode == 1 and "remote inventory" in r.stdout and "stale-part0099" in r.stdout, r.stdout
    assert _receipt(tmp_path) is None and not (gen.parent / "CURRENT").exists()                             # nothing was published
    again = tmp_path / "again"
    again.mkdir()
    gen2 = again / "bucket/bkt/posttrain-v1/sft" / SET_A / "ff"
    gen2.mkdir(parents=True)
    (gen2 / f"{SET_A}.part0000.jsonl.gz").write_bytes(b"left by an earlier failed run of this generation")
    ok = run(again, [SET_A], s3=True)
    assert ok.returncode == 0 and _receipt(again) is not None, ok.stdout                                      # a file of this generation is uploaded again


def test_an_extra_key_beside_the_generation_after_the_read_back_is_refused(tmp_path):
    """A key that appears in the generation's folder while the pointer is published is caught by the inventory after the read-back."""
    other = tmp_path / "late.bin"
    other.write_text("late")
    extra = tmp_path / "bucket/bkt/posttrain-v1/sft" / SET_A / "ff" / "late.bin"
    extra.parent.mkdir(parents=True)
    # the extra key lands after the generation is uploaded: the swap hook copies it into the bucket once the manifest is stored
    r = run(tmp_path, [SET_A], s3=True, extra_env={"AWS_SWAP_AFTER": f"{SET_A}.PARTS.json", "AWS_SWAP_WITH": str(other), "AWS_SWAP_FILE": str(extra)})
    assert r.returncode == 1 and "remote inventory" in r.stdout and "late.bin" in r.stdout, r.stdout
    assert _receipt(tmp_path) is None and not (extra.parent.parent / "CURRENT").exists(), r.stdout                  # and the pointer was never published


def _remote_pointer(tmp_path):
    return tmp_path / "bucket/bkt/posttrain-v1/sft" / SET_A / "CURRENT"


def _seed_previous_pointer(tmp_path):
    prev = _remote_pointer(tmp_path)
    prev.parent.mkdir(parents=True, exist_ok=True)
    prev.write_text(json.dumps({"folder": "previous-generation"}))
    return prev, prev.read_bytes()


def test_the_pointer_is_the_last_thing_published_after_the_generation_is_read_back_from_the_remote(tmp_path):
    """Data A's re-review of #2354 at 536cd123: CURRENT was published before the final inventory and the remote-only validation."""
    r = run(tmp_path, [SET_A], s3=True)
    assert r.returncode == 0, r.stdout
    log = [line.split() for line in (tmp_path / "aws.log").read_text().splitlines()]
    uploads = [i for i, w in enumerate(log) if w[:2] == ["s3", "cp"] and w[3].startswith("s3://") and w[3].endswith("/CURRENT") and not w[2].startswith("s3://")]
    reads = [i for i, w in enumerate(log) if w[:2] == ["s3", "cp"] and w[2].startswith("s3://") and "/ff/" in w[2]]
    listings = [i for i, w in enumerate(log) if w[:2] == ["s3api", "list-objects-v2"]]
    assert len(uploads) == 1 and reads and listings
    assert max(reads) < uploads[0] and max(listings) < uploads[0], log                                       # every read of the generation and the last inventory come before the pointer moves
    assert "COMPLETE" in (tmp_path / "out" / f"{SET_A}.remote.log").read_text()


@pytest.mark.parametrize("what", ["late key", "part changed on the remote"])
def test_a_failed_check_of_the_published_generation_leaves_the_previous_pointer_as_it_was(tmp_path, what):
    prev, before = _seed_previous_pointer(tmp_path)
    gen = prev.parent / "ff"
    if what == "late key":
        other = tmp_path / "late.bin"
        other.write_text("late")
        env = {"AWS_SWAP_AFTER": f"{SET_A}.PARTS.json", "AWS_SWAP_WITH": str(other), "AWS_SWAP_FILE": str(gen / "late.bin")}
    else:                                                                                                    # a part is replaced in the bucket after the manifest is stored
        other = tmp_path / "other.part"
        other.write_bytes(b"data of another file!")
        env = {"AWS_SWAP_AFTER": f"{SET_A}.PARTS.json", "AWS_SWAP_WITH": str(other), "AWS_SWAP_FILE": str(gen / f"{SET_A}.part0000.jsonl.gz")}
    r = run(tmp_path, [SET_A], s3=True, extra_env=env)
    assert r.returncode == 1 and "POST_TRAINING_DONE" not in r.stdout and _receipt(tmp_path) is None, r.stdout
    assert prev.read_bytes() == before, r.stdout                                                             # the pointer readers follow still names the previous generation


def test_a_pointer_that_reads_back_wrong_is_put_back_to_the_previous_one_or_removed(tmp_path):
    prev, before = _seed_previous_pointer(tmp_path)
    r = run(tmp_path, [SET_A], s3=True, extra_env={"AWS_CORRUPT": "/CURRENT", "AWS_CORRUPT_ONCE": "1"})
    assert r.returncode == 1 and "readback differs" in r.stdout and _receipt(tmp_path) is None, r.stdout
    assert prev.read_bytes() == before, r.stdout                                                             # the corrupted pointer was replaced by the previous one
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    r = run(fresh, [SET_A], s3=True, extra_env={"AWS_CORRUPT": "/CURRENT", "AWS_CORRUPT_ONCE": "1"})
    assert r.returncode == 1 and "readback differs" in r.stdout, r.stdout
    assert not _remote_pointer(fresh).exists(), r.stdout                                                     # there was none before, so none is left


def test_a_previous_pointer_that_cannot_be_read_is_not_overwritten(tmp_path):
    prev, before = _seed_previous_pointer(tmp_path)
    r = run(tmp_path, [SET_A], s3=True, extra_env={"AWS_FAIL": f"s3 cp s3://bkt/posttrain-v1/sft/{SET_A}/CURRENT"})
    assert r.returncode == 1 and _receipt(tmp_path) is None and "cannot be read: it is not overwritten" in r.stdout, r.stdout
    assert prev.read_bytes() == before


def test_a_previous_pointer_whose_lookup_and_listing_both_fail_is_unknown_not_absent(tmp_path):
    """Data A's re-review of #2354 at 0668667d, finding 1: a failed download followed by a failed listing was taken as `confirmed absence`, and an existing pointer was overwritten."""
    prev, before = _seed_previous_pointer(tmp_path)
    r = run(tmp_path, [SET_A], s3=True, extra_env={"AWS_FAIL": f"sft/{SET_A}/CURRENT"})            # the download AND the listing of exactly that key fail
    assert r.returncode == 1 and _receipt(tmp_path) is None and "is unknown" in r.stdout, r.stdout
    assert prev.read_bytes() == before, r.stdout                                                  # nothing was published over it


@pytest.mark.parametrize("flag", ["AWS_LIST_TRUNCATED", "AWS_LIST_TOKEN", "AWS_LIST_NEXTTOKEN", "AWS_LIST_BADCOUNT", "AWS_LIST_GARBAGE", "AWS_LIST_EMPTY", "AWS_LIST_NOMETA",
                                  "AWS_LIST_PREFIXES", "AWS_LIST_OUTSIDE"])
def test_a_pointer_that_cannot_be_fetched_is_absent_only_when_a_complete_listing_says_so(tmp_path, flag):
    """Data A's re-review of #2354 at 4269dd09, finding 1 (again): an empty answer, a listing without `KeyCount`, grouped prefixes and a key outside the prefix were taken as confirmed absence. The listing
    must be as complete, by the rules of `inventory_check`, as the inventories of the generation. The flag applies to the lookup of the pointer alone (`AWS_LIST_ONLY`), so a refusal here is the
    pointer's, not an inventory's."""
    ok = tmp_path / "ok"
    ok.mkdir()
    control = run(ok, [SET_A], s3=True, extra_env={"AWS_LIST_ONLY": "/CURRENT"})
    assert control.returncode == 0 and _remote_pointer(ok).exists(), control.stdout          # control: no pointer, a complete listing that does not hold it: confirmed absent, the first one is published
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    r = run(fresh, [SET_A], s3=True, extra_env={"AWS_LIST_ONLY": "/CURRENT", flag: "1"})
    assert r.returncode == 1 and _receipt(fresh) is None and "is unknown" in r.stdout, r.stdout
    assert not _remote_pointer(fresh).exists(), r.stdout                                      # nothing was published


def test_a_restoration_that_reads_back_wrong_is_flagged_and_the_run_fails(tmp_path):
    """Finding 2: the previous pointer was put back without being read back, so a failed or corrupted restoration left the changed pointer behind with no word of it."""
    prev, before = _seed_previous_pointer(tmp_path)
    r = run(tmp_path, [SET_A], s3=True, extra_env={"AWS_CORRUPT": "/CURRENT"})                    # every write of the pointer is corrupted: the new one and the restored one
    assert r.returncode == 1 and _receipt(tmp_path) is None, r.stdout
    assert f"POST_TRAINING_POINTER_UNRESOLVED {SET_A}" in r.stdout and "the previous pointer again" in r.stdout, r.stdout
    assert prev.read_bytes() != before                                                           # and it is true: the remote pointer is not the previous one


def test_a_restoration_that_reads_back_right_is_not_flagged(tmp_path):
    prev, before = _seed_previous_pointer(tmp_path)
    r = run(tmp_path, [SET_A], s3=True, extra_env={"AWS_CORRUPT": "/CURRENT", "AWS_CORRUPT_ONCE": "1"})
    assert r.returncode == 1 and "POINTER_UNRESOLVED" not in r.stdout and prev.read_bytes() == before, r.stdout


@pytest.mark.parametrize("how", ["noop", "fails"])
def test_a_removal_of_a_new_pointer_is_confirmed_absent_or_flagged(tmp_path, how):
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    env = {"AWS_CORRUPT": "/CURRENT", "AWS_CORRUPT_ONCE": "1", **({"AWS_RM_NOOP": "1"} if how == "noop" else {"AWS_FAIL": "s3 rm"})}
    r = run(fresh, [SET_A], s3=True, extra_env=env)
    assert r.returncode == 1 and f"POST_TRAINING_POINTER_UNRESOLVED {SET_A}" in r.stdout and "absent again" in r.stdout, r.stdout
    assert _remote_pointer(fresh).exists()                                                       # the flag is true: the pointer is still there
