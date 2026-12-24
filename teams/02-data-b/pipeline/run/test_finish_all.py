"""finish_all.sh fails closed: a missing queue, a local-only receipt, a skipped read-back and an unfinished pack are failures (FL-005, FL-006)."""
import pytest
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import run_fixtures as fx  # noqa: E402
import run_manifest as rm  # noqa: E402
import stream_v1  # noqa: E402

IDS = {"code_sha256": "1" * 64, "dictionary_sha256": "2" * 64, "dictionary_archive_sha256": "6" * 64, "encoder_sha256": "3" * 64, "byte_table_sha256": "4" * 64,
       "cleaner_sha256": "5" * 64, "requirements_sha256": "7" * 64}


def setup(tmp_path, packs=("pack-a",), finish_body='echo ok'):
    e = fx.write_bundle(tmp_path / "control-east.tgz", {p: fx.sealed_pack(p) for p in packs})
    w = fx.write_bundle(tmp_path / "control-west.tgz", {"pack-w": fx.sealed_pack("pack-w")})
    caps = tmp_path / "caps.csv"
    caps.write_text("pack_id,queued\n" + "".join(f"{p},yes\n" for p in (*packs, "pack-w")))
    m = rm.compile_manifest("run-1", caps, {"east": e, "west": w}, IDS, "c" * 40)
    mf = tmp_path / "m.json"
    mf.write_text(json.dumps(m))
    control = tmp_path / "control"
    store = tmp_path / "bucket/corpus-v1/run-1/corpus/shared"
    for p in packs:
        (control / p).mkdir(parents=True)
        q, a, s = fx.sealed_pack(p)
        (control / p / "queue.jsonl").write_bytes(q)
        (control / p / "verify_sample.json").write_bytes(s)
        st = stream_v1.open_store(str(store))
        for line in q.decode().splitlines():
            pid = json.loads(line)["part"]
            data = pid.encode() * 5
            key = f"out/{pid}/w-1/shard.bin"
            (store / key).parent.mkdir(parents=True, exist_ok=True)
            (store / key).write_bytes(data)
            import hashlib
            st.put_json(f"done/{pid}.json", {"part": pid, "attempt": "w-1", "outputs": [{"key": key, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}]})
    fin = tmp_path / "fake_finish_pack.sh"
    pins = json.dumps({"script_commit": m["code_commit"], "dictionary_sha256": IDS["dictionary_sha256"], "encoder_sha256": IDS["encoder_sha256"]})
    cfgj = json.dumps({"shards": {"byte_table_sha256": IDS["byte_table_sha256"]}})
    fin.write_text("#!/bin/bash\nmkdir -p \"$OUTDIR/finish\"\n" + f"echo '{pins}' > \"$OUTDIR/expect_pins.json\"\necho '{cfgj}' > \"$OUTDIR/finish.json\"\n" + finish_body + "\n" + "[ -f \"$OUTDIR/finish/finish_receipt.json\" ] && $PY -I -c \"import json,hashlib,os;o=os.environ['OUTDIR'];f=o+'/finish/finish_receipt.json';r=json.load(open(f));r['config_sha256']=hashlib.sha256(open(o+'/finish.json','rb').read()).hexdigest();json.dump(r,open(f,'w'))\"\n")
    env = dict(os.environ, UNMANAGED_RUN="1", PY=sys.executable, MANIFEST=str(mf), MANIFEST_SHA256=rm.sha256_file(mf), REGION="east", S3_STORE=str(store), CONTROL=str(control), WORK=str(tmp_path / "work"),
               RECEIPTS=str(tmp_path / "receipts"), FINISH_PACK_SCRIPT=str(fin), HERE=str(HERE))
    return env, control


def receipt(completion, status="complete"):
    return f"echo '{json.dumps({'status': status, 'completion': completion, 'reason': 'fixture'})}' > \"$OUTDIR/finish/finish_receipt.json\""


def run(env, **extra):
    return subprocess.run(["bash", str(HERE / "finish_all.sh")], env=dict(env, **extra), capture_output=True, text=True, timeout=60)


def test_a_missing_required_queue_fails_the_finish(tmp_path):
    env, control = setup(tmp_path, finish_body=receipt("s3_verified"))
    (control / "pack-a/queue.jsonl").unlink()
    r = run(env)
    assert r.returncode == 1 and "FINISH_FAILED pack-a: no queue" in r.stdout and "ok=0 failed=1" in r.stdout


def test_a_queue_that_is_not_the_manifests_fails(tmp_path):
    env, control = setup(tmp_path, finish_body=receipt("s3_verified"))
    (control / "pack-a/queue.jsonl").write_text((control / "pack-a/queue.jsonl").read_text() + "\n{}\n")
    r = run(env)
    assert r.returncode == 1 and "not the manifest's queue" in r.stdout


def test_a_remote_verified_pack_is_ok_and_the_result_file_binds_the_manifest(tmp_path):
    env, _ = setup(tmp_path, finish_body=receipt("s3_verified"))
    r = run(env)
    assert r.returncode == 0 and "FINISH_OK pack-a (s3_verified)" in r.stdout, r.stdout + r.stderr
    res = json.loads((tmp_path / "receipts/FINISH_RESULT_east_shared.json").read_text())
    assert res["ok"] and res["packs"]["pack-a"]["completion"] == "s3_verified" and len(res["packs"]["pack-a"]["receipt_sha256"]) == 64
    assert not (tmp_path / "work/pack-a").exists()      # a finished pack's scratch is removed


def test_a_local_only_receipt_is_not_a_production_success(tmp_path):
    env, _ = setup(tmp_path, finish_body=receipt("local_only"))
    r = run(env)
    assert r.returncode == 1 and "FINISH_FAILED pack-a" in r.stdout and (tmp_path / "work/pack-a").exists()   # failed: its copy is kept for the retry


def test_no_s3_readback_is_refused_in_production_whatever_its_value(tmp_path):
    env, _ = setup(tmp_path, finish_body=receipt("local_only"))
    for v in ("0", "1", "false", ""):
        r = run(env, NO_S3_READBACK=v)
        assert r.returncode == 2 and "production never skips" in r.stderr, v


def test_rehearsal_may_skip_the_readback_and_says_so(tmp_path):
    env, _ = setup(tmp_path, finish_body=receipt("local_only"))
    r = run(env, FINISH_PROFILE="rehearsal", NO_S3_READBACK="1")
    assert r.returncode == 0 and "profile=rehearsal" in r.stdout
    assert run(env, FINISH_PROFILE="rehearsal", NO_S3_READBACK="maybe").returncode == 2


def test_too_little_scratch_fails_the_pack_before_any_transfer(tmp_path):
    env, _ = setup(tmp_path, finish_body=receipt("s3_verified"))
    import shutil
    free = shutil.disk_usage(tmp_path).free
    # an artificial margin so large that the plan cannot fit
    wrapper = tmp_path / "ff.py"
    wrapper.write_text(f"import sys; sys.argv[0]='x'; sys.path.insert(0, {str(HERE)!r}); import finish_fetch as ff; import functools; ff.plan = functools.partial(ff.plan, margin=1e12)\nraise SystemExit(ff.main(sys.argv[1:]))\n")
    # run the real plan with a huge margin through the module's CLI
    r = subprocess.run([sys.executable, str(HERE / "finish_fetch.py"), "plan", "--store", env["S3_STORE"], "--queue", str(Path(env["CONTROL"]) / "pack-a/queue.jsonl"), "--local", str(tmp_path / "w2"), "--margin", "1e15"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "scratch" in r.stderr and not (tmp_path / "w2/out").exists()


def test_review_5987996a_a_production_finish_needs_the_fleet_spec_or_an_explicit_unmanaged_declaration(tmp_path):
    env, control = setup(tmp_path, finish_body=receipt("s3_verified"))
    env = {k: v for k, v in env.items() if k != "UNMANAGED_RUN"}
    r = run(env)
    assert r.returncode == 2 and "FINISH_REFUSED" in r.stdout


def test_team1_review_finish_pack_needs_the_workers_byte_table_pin_not_a_copy(tmp_path):
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "BYTE_TABLE_SHA256"}
    env.update(PY=sys.executable, PACK="p", STORE=str(tmp_path), QUEUE=str(tmp_path), SAMPLE=str(tmp_path), OUTDIR=str(tmp_path), DICT_DIR=str(tmp_path), ENCODER=str(tmp_path), BYTE_TABLE_DIR=str(tmp_path), SCRIPT_COMMIT="a" * 40)
    r = subprocess.run(["bash", str(HERE / "finish_pack.sh")], env=env, capture_output=True, text=True, cwd=str(HERE.parents[3]))
    assert r.returncode != 0 and "BYTE_TABLE_SHA256" in r.stderr


def test_data_b_review_a_retry_does_not_redo_an_accepted_pack(tmp_path):
    flag = tmp_path / "pack_b_may_pass"
    body = f'if [ "$PACK" = pack-b ] && [ ! -f "{flag}" ]; then exit 1; fi\n' + receipt("s3_verified")
    env, _ = setup(tmp_path, packs=("pack-a", "pack-b"), finish_body=body)
    r1 = run(env)
    assert r1.returncode == 1 and "FINISH_OK pack-a (s3_verified)" in r1.stdout and "FINISH_FAILED pack-b" in r1.stdout
    flag.write_text("x")
    r2 = run(env)
    assert r2.returncode == 0 and "FINISH_OK pack-a (already accepted: s3_verified)" in r2.stdout and "FINISH_OK pack-b (s3_verified)" in r2.stdout, r2.stdout + r2.stderr
    assert not (tmp_path / "work/pack-a").exists()                 # pack-a was not fetched again
    res = json.loads((tmp_path / "receipts/FINISH_RESULT_east_shared.json").read_text())
    assert res["ok"] and set(res["packs"]) == {"pack-a", "pack-b"}
    # an accepted record that no longer matches the manifest is not skipped
    (tmp_path / "receipts/pack-a/ACCEPTED.json").write_text("{}")
    r3 = run(env)
    assert "already accepted" not in r3.stdout.split("pack-b")[0]


def test_riteshverma_review_an_accepted_pack_whose_scratch_copy_survived_a_kill_is_cleaned_on_the_retry(tmp_path):
    """The script killed after ACCEPTED.json was written and before `rm -rf "$L"`: the retry takes the already-accepted path and used to leave `$WORK/<pack>` behind (#2343 read, point 2)."""
    env, _ = setup(tmp_path, packs=("pack-a",), finish_body=receipt("s3_verified"))
    r1 = run(env)
    assert r1.returncode == 0 and "FINISH_OK pack-a (s3_verified)" in r1.stdout, r1.stdout + r1.stderr
    left, other = tmp_path / "work/pack-a", tmp_path / "work/pack-other"
    for folder in (left, other):
        (folder / "out").mkdir(parents=True)
        (folder / "out/obj.bin").write_bytes(b"x" * 64)
    r2 = run(env)
    assert r2.returncode == 0 and "FINISH_OK pack-a (already accepted: s3_verified)" in r2.stdout, r2.stdout + r2.stderr
    assert not left.exists(), "the accepted pack's scratch copy is removed on the retry"
    assert (other / "out/obj.bin").is_file(), "only this pack's folder is removed, not the rest of WORK"


@pytest.mark.parametrize("name", ["a/b", "pack-a/sub"])      # a `..` member never gets here: the manifest compile refuses an unsafe name in the control bundle
def test_team12_review_a_pack_name_that_is_not_one_plain_folder_name_is_refused_before_any_path_is_built(tmp_path, name):
    """The scratch delete builds `$WORK/<pack>` from a name the manifest gives, and run_manifest.py does not check its shape: a `..` or a slash widened the delete (Team 12's review of #2389, not demonstrated there)."""
    env, _ = setup(tmp_path, packs=(name,), finish_body=receipt("s3_verified"))
    other = tmp_path / "work/pack-other"
    (other / "out").mkdir(parents=True)
    (other / "out/obj.bin").write_bytes(b"x" * 64)
    r = run(env)
    assert r.returncode == 1 and f"FINISH_FAILED {name}: the pack name is not one plain folder name" in r.stdout, r.stdout + r.stderr
    assert (other / "out/obj.bin").is_file()                         # nothing outside this pack's own folder was touched
    assert "FINISH_OK" not in r.stdout


def test_team12_review_a_scratch_copy_that_cannot_be_removed_is_a_warning_not_silence(tmp_path):
    env, _ = setup(tmp_path, packs=("pack-a",), finish_body=receipt("s3_verified"))
    assert run(env).returncode == 0
    left = tmp_path / "work/pack-a"
    (left / "out").mkdir(parents=True)
    (left / "out/obj.bin").write_bytes(b"x" * 64)
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "rm").write_text("#!/bin/bash\nexit 1\n")
    (shim / "rm").chmod(0o755)
    r = run(dict(env, PATH=f"{shim}:{env['PATH']}"))
    assert r.returncode == 0 and "FINISH_WARNING pack-a: its scratch copy could not be removed" in r.stderr, r.stdout + r.stderr


def test_data_b_review_a_managed_finish_runs_plan_with_the_fleet_spec_and_refuses_a_winner_with_no_known_attempt(tmp_path):
    env, _ = setup(tmp_path, finish_body=receipt("s3_verified"))
    env.pop("UNMANAGED_RUN")
    spec = tmp_path / "fleet_spec.json"
    spec.write_text(json.dumps({"slots": {"node-0": {"region": "us-east-1"}}}))
    store = Path(env["S3_STORE"])
    st = stream_v1.open_store(str(store))
    st.put_json("_fleet/fence/node-0.json", {"attempt": "tok-0", "slot": "node-0", "generation": 0, "history": []})
    r = run(env, FLEET_SPEC=str(spec))
    # the fixture's winners carry no attempt token of the fleet: a managed finish must not certify them
    assert r.returncode == 1 and "FINISH_FAILED pack-a" in r.stdout, r.stdout + r.stderr
    log = (tmp_path / "receipts/pack-a.log").read_text()
    assert "attempt" in log or "managed" in log or "fence" in log, log
    # without a spec a production managed run refuses before any work
    r2 = run(env)
    assert r2.returncode != 0 and "FINISH_REFUSED" in (r2.stdout + r2.stderr)
