"""post_training_run.sh and the OCR-2 question lookup: a plan with sft-code-opencodereasoning-2 needs the lookup as a file pinned by sha256
(OCR2_QUESTIONS, OCR2_QUESTIONS_SHA256), checked before the first set, and the converter gets it as G10_OCR2_QUESTIONS. Same fake sft command
and fake aws as test_post_training_run.py."""
import hashlib
import json
import os
import subprocess
import sys

from test_post_training_run import AWS, FULL, SET_A, SFT, convert, exe

OCR2 = "sft-code-opencodereasoning-2"

FAKE_SFT = r'''#!/usr/bin/env python3
import json, os, sys
sys.path.insert(0, os.environ["SFT_DIR"])
import sft_run_state as st
from pathlib import Path
a = sys.argv[1:]
sid = a[a.index("--set") + 1]; out = Path(a[a.index("--out-dir") + 1])
Path(os.environ["OUT"], f"seen-{sid}.txt").write_text(os.environ.get("G10_OCR2_QUESTIONS", "<unset>"))
folder = out / sid / "ff"; folder.mkdir(parents=True, exist_ok=True)
gz = folder / f"{sid}.part0000.jsonl.gz"; gz.write_bytes(b"data " + sid.encode())
rec = {"name": gz.name, "plain_bytes": 1, "plain_sha256": "0" * 64, "gz_bytes": gz.stat().st_size, "gz_sha256": st.sha256_file(gz)}
st.publish(folder, sid, [rec], "f" * 64); st.write_json(folder / "RUN_STATUS.json", {"status": "COMPLETE", "complete": True})
'''


def run(tmp_path, sets, extra_env=None):
    rev = tmp_path / "rev.json"
    rev.write_text(json.dumps({"datasets": {convert.licence_row(s)["source"]: {"sha": "a" * 40} for s in sets}}))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"schema": "era-post-plan/1", "run_id": "r", "revisions_sha256": hashlib.sha256(rev.read_bytes()).hexdigest(),
                                "limits": {"budget_gb": 7, "global_budget_gb": 70, "max_hub_gb": 5, "threads": 3, "roll_mb": 111},
                                "sets": [{"id": s, "stage": "sft"} for s in sets], "frozen_at": 1.0, "production_ready": True, "production_blockers": []}))
    exe(tmp_path / "fake_sft.py", FAKE_SFT)
    exe(tmp_path / "aws", AWS)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR2_", "G10_OCR2"))}
    env.update(PY=sys.executable, PLAN=str(plan), REVISIONS=str(rev), OUT=str(tmp_path / "out"), RECORDS=str(tmp_path / "rec"), DICT_DIR="d", ENCODER="e",
               EXPECT_DICT_SHA="1" * 64, EXPECT_ENC_SHA="2" * 64, TEAM=str(SFT), SFT_CMD=f"{sys.executable} {tmp_path / 'fake_sft.py'}", SFT_DIR=str(SFT),
               AWS_BIN=str(tmp_path / "aws"), AWS_LOG=str(tmp_path / "aws.log"), AWS_ROOT=str(tmp_path / "bucket"), POST_LOCAL_ONLY="1", **(extra_env or {}))
    return subprocess.run(["bash", str(FULL / "post_training_run.sh")], env=env, capture_output=True, text=True, timeout=60)


def lookup(tmp_path):
    f = tmp_path / "ocr2_questions.jsonl.gz"
    f.write_bytes(b"a lookup")
    return f, hashlib.sha256(b"a lookup").hexdigest()


def test_a_plan_with_ocr2_and_no_lookup_is_refused_before_the_first_set(tmp_path):
    r = run(tmp_path, [SET_A, OCR2])
    assert r.returncode == 2 and "POST_TRAINING_REFUSED: the plan has sft-code-opencodereasoning-2" in r.stdout, r.stdout + r.stderr
    assert not list((tmp_path / "out").glob("seen-*.txt")) and (tmp_path / "out/LEDGER.tsv").read_text() == ""     # no set was converted


def test_a_lookup_that_is_not_the_pinned_file_is_refused(tmp_path):
    f, sha = lookup(tmp_path)
    r = run(tmp_path, [OCR2], {"OCR2_QUESTIONS": str(f), "OCR2_QUESTIONS_SHA256": "0" * 64})
    assert r.returncode == 2 and "OCR2_QUESTIONS does not hash to OCR2_QUESTIONS_SHA256" in r.stdout, r.stdout + r.stderr
    r = run(tmp_path, [OCR2], {"OCR2_QUESTIONS": str(tmp_path / "missing.gz"), "OCR2_QUESTIONS_SHA256": sha})
    assert r.returncode == 2 and "POST_TRAINING_REFUSED" in r.stdout and not list((tmp_path / "out").glob("seen-*.txt"))


def test_the_pinned_lookup_reaches_the_converter(tmp_path):
    f, sha = lookup(tmp_path)
    r = run(tmp_path, [SET_A, OCR2], {"OCR2_QUESTIONS": str(f), "OCR2_QUESTIONS_SHA256": sha})
    assert r.returncode == 0 and "POST_TRAINING_DONE" in r.stdout, r.stdout + r.stderr
    assert (tmp_path / f"out/seen-{OCR2}.txt").read_text() == str(f)


def test_a_plan_without_ocr2_needs_no_lookup(tmp_path):
    r = run(tmp_path, [SET_A])
    assert r.returncode == 0 and "POST_TRAINING_DONE" in r.stdout, r.stdout + r.stderr
    assert (tmp_path / f"out/seen-{SET_A}.txt").read_text() == "<unset>"
