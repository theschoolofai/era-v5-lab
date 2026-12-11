"""V9-PK-003: the tiny selected route (converter, native encoder through the shard writer, strict reader, byte-table decode, learner step and
resume), run in the interpreter under test. Off the deployed image the encoder is the shards tests' stand-in program and dictionary, which speak
the same protocol; on the image the same route runs with the real assets (see the receipt test and the qualification flag in preflight.py).
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(TEAMS / "01-data-a" / "shards" / "tests"))
pytest.importorskip("pyarrow")
pytest.importorskip("torch")
import dictionary_stand_in as si  # noqa: E402
import native_route as nr  # noqa: E402
import preflight  # noqa: E402

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in encoder is a shell script")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("FAKE_ENC", raising=False)
    monkeypatch.delenv("SUPERTOK_ENC", raising=False)


@pytest.fixture
def dic(tmp_path):
    d = si.make(tmp_path / "dictionary", n_words=20, dup_rows=3)
    d.program = si.executable_encoder(tmp_path)
    return d


def spec_of(d):
    return {"vocab_size": len(d.rows), "eos_id": d.eos_id, "special_start": d.eos_id, "special_end": d.eos_id + 1, "forced_rows": len(d.forced),
            "forced_start": d.forced_start, "dictionary_sha256": d.dictionary_sha256, "byte_table_sha256": d.pin}


def route(d, tmp_path, **kw):
    return nr.run_route(d.package, d.program, d.byte_table, spec_of(d), work=tmp_path / "work", **kw)


def failed(report):
    return [n for n, ok, _ in report["steps"] if not ok]


def test_the_whole_route_passes_and_every_step_is_listed(tmp_path, dic):
    r = route(dic, tmp_path)
    assert r["ok"], r["steps"]
    assert [n for n, _, _ in r["steps"]] == ["native assets present", "converter output", "writer with the native encoder", "no document left out",
                                             "strict reader", "read-back decodes to the normalized text", "learner step and resume"]


def test_the_outcome_is_bound_to_the_identities_that_ran(tmp_path, dic):
    r = route(dic, tmp_path)
    ident = r["identities"]
    assert ident["encoder_sha256"] == nr.sha256_file(dic.program)
    assert ident["dictionary_manifest_sha256"] == nr.sha256_file(dic.package / "MANIFEST.json")
    assert ident["byte_table_listing_sha256"] == nr.sha256_file(dic.byte_table / "byte_table.sha256")
    assert set(ident["code_sha256"]) == set(nr.CODE) and all(ident["code_sha256"].values())
    assert ident["python"] and ident["platform"] and ident["torch"]
    body = {k: v for k, v in r.items() if k != "route_sha256"}
    import hashlib
    assert r["route_sha256"] == hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def test_a_missing_encoder_fails_the_route_and_is_not_skipped(tmp_path, dic):
    r = nr.run_route(dic.package, tmp_path / "no-such-encoder", dic.byte_table, spec_of(dic), work=tmp_path / "work")
    assert not r["ok"] and failed(r) == ["native assets present"]
    assert "encoder" in r["steps"][0][2]


def test_a_missing_byte_table_fails_the_route(tmp_path, dic):
    r = nr.run_route(dic.package, dic.program, tmp_path / "no-table", spec_of(dic), work=tmp_path / "work")
    assert not r["ok"] and failed(r) == ["native assets present"]


def test_an_encoder_that_lies_about_a_document_fails_the_route(tmp_path, dic, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"lie": "tide"}))   # its ids are another row's, its flag says they are right
    r = route(dic, tmp_path)
    assert not r["ok"] and "no document left out" in failed(r)


def test_a_wrong_byte_table_pin_fails_the_writer_step(tmp_path, dic):
    spec = {**spec_of(dic), "byte_table_sha256": "0" * 64}
    r = nr.run_route(dic.package, dic.program, dic.byte_table, spec, work=tmp_path / "work")
    assert not r["ok"] and "writer with the native encoder" in failed(r)


def test_a_learner_that_does_not_resume_equal_fails(tmp_path, dic, monkeypatch):
    real = nr.learner_step
    monkeypatch.setattr(nr, "learner_step", lambda tokens, d: {**real(tokens, d), "resume_equal": False})
    r = route(dic, tmp_path)
    assert failed(r) == ["learner step and resume"]


def test_the_learner_step_resumes_to_the_same_loss(tmp_path):
    got = nr.learner_step(list(range(40)) * 3, tmp_path)
    assert got["finite"] and got["resume_equal"] and got["resumed_loss"] == got["continued_loss"]


def test_the_preflight_flag_runs_the_route_and_binds_it_into_the_receipt(tmp_path, dic, monkeypatch):
    monkeypatch.setattr(preflight, "native_spec", lambda manifest: spec_of(dic))
    got = preflight.route_checks(str(dic.package), str(dic.program), str(dic.byte_table))
    assert got and all(ok for _, ok, _ in got["checks"]), got
    assert got["receipt"]["schema"] == "native-route/1"


def test_the_preflight_route_without_assets_is_a_failed_check(tmp_path):
    got = preflight.route_checks(None, None, None)
    assert got["checks"] and not any(ok for _, ok, _ in got["checks"])


def test_the_command_line_flag_runs_isolated_and_fails_without_assets(tmp_path):
    import subprocess
    p = subprocess.run([sys.executable, "-I", str(HERE.parent / "preflight.py"), "--role", "trainer", "--qualify", "--native-route",
                        "--receipt", str(tmp_path / "r.json")], capture_output=True, text=True)
    assert p.returncode == 1 and "not run without them" in p.stdout
    rec = json.loads((tmp_path / "r.json").read_text())
    assert rec["status"] == "failed" and rec["args"]["native_route"] is True and rec["native_route"] is None


def test_native_route_without_qualify_fails_instead_of_being_ignored(tmp_path):
    import subprocess
    p = subprocess.run([sys.executable, "-I", str(HERE.parent / "preflight.py"), "--role", "trainer", "--native-route"], capture_output=True, text=True)
    assert p.returncode == 1 and "--native-route needs --qualify" in p.stderr
