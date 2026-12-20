"""verify_release.py: a wrong code archive, control bundle, dictionary, manifest or runtime file is refused before anything is extracted or run (FL-009)."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_fixtures as fx  # noqa: E402
import run_manifest as rm  # noqa: E402

COMMIT = "c" * 40


def release(tmp_path):
    code, dic, req = tmp_path / "code.tgz", tmp_path / "dict.tgz", tmp_path / "requirements.txt"
    code.write_bytes(b"code archive")
    dic.write_bytes(b"dictionary archive")
    req.write_text("numpy==2.0\n")
    e = fx.write_bundle(tmp_path / "control-east.tgz", {"pack-a": fx.sealed_pack("pack-a")})
    w = fx.write_bundle(tmp_path / "control-west.tgz", {"pack-b": fx.sealed_pack("pack-b")})
    caps = tmp_path / "caps.csv"
    caps.write_text("pack_id,queued\npack-a,yes\npack-b,yes\n")
    ids = {"code_sha256": rm.sha256_file(code), "dictionary_sha256": "2" * 64, "dictionary_archive_sha256": rm.sha256_file(dic), "encoder_sha256": "3" * 64,
           "byte_table_sha256": "4" * 64, "cleaner_sha256": "5" * 64, "requirements_sha256": rm.sha256_file(req)}
    m = rm.compile_manifest("run-1", caps, {"east": e, "west": w}, ids, COMMIT)
    f = tmp_path / "m.json"
    f.write_text(json.dumps(m))
    return f, code, dic, req, e, w


def run(*args):
    r = subprocess.run([sys.executable, "-I", str(HERE / "verify_release.py"), *args], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def test_the_intended_release_passes_every_check(tmp_path):
    f, code, dic, req, e, w = release(tmp_path)
    assert run("manifest", "--file", str(f), "--trusted-sha256", rm.sha256_file(f), "--region", "east")[0] == 0
    assert run("archives", "--file", str(f), "--code", str(code), "--control", str(e), "--dictionary", str(dic), "--region", "east")[0] == 0
    assert run("archives", "--file", str(f), "--code", str(code), "--control", str(w), "--dictionary", str(dic), "--region", "west")[0] == 0
    assert run("runtime", "--file", str(f), "--requirements", str(req))[0] == 0
    rc, out = run("env", "--file", str(f), "--region", "east")
    assert rc == 0 and "export RUN_ID=run-1" in out and f"export SCRIPT_COMMIT={COMMIT}" in out


def test_a_manifest_that_is_not_the_pinned_one_is_refused(tmp_path):
    f, *_ = release(tmp_path)
    rc, out = run("manifest", "--file", str(f), "--trusted-sha256", "0" * 64, "--region", "east")
    assert rc != 0 and "is not the pinned" in out


def test_a_hand_edited_manifest_is_refused(tmp_path):
    f, *_ = release(tmp_path)
    m = json.loads(f.read_text())
    m["code_commit"] = "d" * 40
    f.write_text(json.dumps(m))
    rc, out = run("manifest", "--file", str(f), "--region", "east")
    assert rc != 0 and "matching digest" in out


def test_a_wrong_code_archive_control_bundle_or_dictionary_is_refused(tmp_path):
    f, code, dic, req, e, w = release(tmp_path)
    code.write_bytes(b"another code archive")
    rc, out = run("archives", "--file", str(f), "--code", str(code), "--control", str(e), "--dictionary", str(dic), "--region", "east")
    assert rc != 0 and "code archive" in out
    f, code, dic, req, e, w = release(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
    rc, out = run("archives", "--file", str(f), "--code", str(code), "--control", str(w), "--dictionary", str(dic), "--region", "east")
    assert rc != 0 and "control bundle east" in out
    dic.write_bytes(b"swapped")
    rc, out = run("archives", "--file", str(f), "--code", str(code), "--control", str(e), "--dictionary", str(dic), "--region", "east")
    assert rc != 0 and "dictionary archive" in out


def test_a_changed_requirements_file_is_refused(tmp_path):
    f, code, dic, req, e, w = release(tmp_path)
    req.write_text("numpy==9.9\n")
    rc, out = run("runtime", "--file", str(f), "--requirements", str(req))
    assert rc != 0 and "runtime requirements" in out


def test_env_exports_the_run_label_and_the_run_of_record_as_two_different_variables(tmp_path):
    """FL-001: RUN was exported as the run label and start_workers.sh read it as the config folder; 86 of 86 stage files then named a clean.json that does not exist."""
    f, *_ = release(tmp_path)
    rc, out = run("env", "--file", str(f), "--region", "east")
    names = {l.split("=", 1)[0].replace("export ", "") for l in out.splitlines()}
    assert rc == 0 and "RUN" not in names and {"RUN_ID", "RUN_OF_RECORD", "CLEAN_CONFIG_SHA256"} <= names
    assert "export RUN_ID=run-1" in out and "run_of_record" in out


def test_the_stages_check_renders_every_stage_of_the_real_release_tree(tmp_path):
    """The real tree: every selected stage file renders with <RUN> as the run-of-record, and every cleaner config named exists and is the manifest's."""
    import hashlib
    repo = HERE.parents[3]
    f, *_ = release(tmp_path)
    m = json.loads(f.read_text())
    m["identities"]["clean_config_sha256"] = hashlib.sha256((repo / "teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record/cfg/clean.json").read_bytes()).hexdigest()
    m["packs"] = {"cadj-commits": m["packs"]["pack-a"] | {"region": "east"}}
    m["digest"] = rm.digest_of(m)
    f.write_text(json.dumps(m))
    rc, out = run("stages", "--file", str(f), "--root", str(repo), "--region", "east")
    assert rc == 0, out
    m["identities"]["clean_config_sha256"] = "0" * 64
    m["digest"] = rm.digest_of(m)
    f.write_text(json.dumps(m))
    rc, out = run("stages", "--file", str(f), "--root", str(repo), "--region", "east")
    assert rc != 0 and "manifest" in out


def test_the_imports_check_finds_the_native_shard_reader_in_the_real_tree_and_refuses_a_tree_without_it(tmp_path):
    repo = HERE.parents[3]
    f, *_ = release(tmp_path)
    ok = run("imports", "--file", str(f), "--root", str(repo), "--python", sys.executable)
    assert ok[0] == 0 or "cannot import the native shard reader or its libraries" in ok[1]      # numpy/pyarrow/tokenizers may be absent from a bare test python; the loader itself must be found
    (tmp_path / "empty").mkdir()
    rc, out = run("imports", "--file", str(f), "--root", str(tmp_path / "empty"))
    assert rc != 0 and "not in the release archive" in out


def test_data_12_review_the_trusted_digest_pins_every_subcommand_and_the_rendered_names_come_from_start_workers(tmp_path):
    f, *_ = release(tmp_path)
    rc, out = run("env", "--file", str(f), "--region", "east", "--trusted-sha256", "0" * 64)
    assert rc != 0 and "not the pinned" in out
    import verify_release as vr
    names = vr.rendered_by_start_workers(HERE.parents[3])
    assert {"DICT_DIR", "BYTE_TABLE_DIR"} <= names and "NO_SUCH_PLACEHOLDER" not in names
