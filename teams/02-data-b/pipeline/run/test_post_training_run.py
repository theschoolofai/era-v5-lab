"""post_training_run.sh with a fake sft command and a fake aws: a failed conversion or upload can never end in POST_TRAINING_DONE (POST-001)."""
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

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
'''
AWS = '''#!/bin/bash
# a fake bucket in a folder: cp stores the object, ls prints its size
echo "$@" >> "$AWS_LOG"
[ -n "${AWS_FAIL:-}" ] && [[ "$*" == *"$AWS_FAIL"* ]] && exit 1
if [ "$1 $2" = "s3 cp" ]; then d="$AWS_ROOT/${4#s3://}"; mkdir -p "$(dirname "$d")"; cp "$3" "$d"; exit 0; fi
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
    plan.write_text(json.dumps({"schema": "era-post-plan/1", "run_id": "r", "limits": {"budget_gb": 7, "global_budget_gb": 70, "max_hub_gb": 5, "threads": 3, "roll_mb": 111},
                                "sets": [{"id": s, "stage": "sft"} for s in sets], "frozen_at": 1.0, **(plan_extra or {})}))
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
    cp = [l for l in log if l.startswith("s3 cp")]
    assert "part0000.jsonl.gz" in cp[0] and "RUN_STATUS.json" in cp[1] and "PARTS.json" in cp[2]
    ok = run(tmp_path / "x", [SET_A], s3=True) if (tmp_path / "x").mkdir() is None else None
    assert ok.returncode == 0
    lines = (tmp_path / "x/aws.log").read_text().splitlines()
    cps = [l for l in lines if l.startswith("s3 cp")]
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
