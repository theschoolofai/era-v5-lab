"""s3_put.sh against a stub `aws` (a folder is the bucket): negative controls of the audit (PK-005, PK-006)."""
import base64
import hashlib
import json
import os
import pathlib
import subprocess
import textwrap

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]

STUB = textwrap.dedent('''\
    #!/usr/bin/env python3
    import base64, hashlib, json, os, pathlib, sys
    a = sys.argv[1:]
    if a[:2] == ["--profile", "p"]: a = a[2:]
    store = pathlib.Path(os.environ["STUB_BUCKET"]); store.mkdir(exist_ok=True)
    mode = os.environ.get("STUB_MODE", "")
    def opt(name): return a[a.index(name) + 1]
    def obj(key): return store / key.replace("/", "__")
    if a[:2] == ["s3api", "head-object"]:
        if mode == "head403": print("An error occurred (403) when calling the HeadObject operation: Forbidden", file=sys.stderr); sys.exit(254)
        if mode == "neterr": print("Could not connect to the endpoint URL", file=sys.stderr); sys.exit(255)
        o = obj(opt("--key"))
        if not o.exists(): print("An error occurred (404) when calling the HeadObject operation: Not Found", file=sys.stderr); sys.exit(254)
        d = o.read_bytes(); out = {"ContentLength": len(d)}
        if mode != "nochecksum": out["ChecksumSHA256"] = base64.b64encode(hashlib.sha256(d).digest()).decode()
        print(json.dumps(out)); sys.exit(0)
    if a[:2] == ["s3api", "put-object"]:
        if mode == "deny": print("An error occurred (AccessDenied) when calling the PutObject operation: Access Denied", file=sys.stderr); sys.exit(1)
        o = obj(opt("--key"))
        if o.exists(): print("An error occurred (PreconditionFailed) (412)", file=sys.stderr); sys.exit(1)
        o.write_bytes(pathlib.Path(opt("--body")).read_bytes()); sys.exit(0)
    if a[:2] == ["s3", "cp"]:
        src, dst = [x for x in a[2:] if not x.startswith("--")][:2]
        pathlib.Path(dst).write_bytes(obj(src.split("/", 3)[3]).read_bytes()); sys.exit(0)
    sys.exit(2)
''')


@pytest.fixture
def env(tmp_path):
    stub = tmp_path / "aws"
    stub.write_text(STUB)
    stub.chmod(0o755)
    f = tmp_path / "f.bin"
    f.write_bytes(b"hello shard")
    e = dict(os.environ, STUB_BUCKET=str(tmp_path / "bucket"))
    return tmp_path, stub, f, e


def run_put(env, key="k/x.bin", mode="", file=None):
    tmp, stub, f, e = env
    e = dict(e, STUB_MODE=mode)
    script = f'AWS=({stub} --profile p); S3_BUCKET=b; log() {{ echo "$*"; }}; die() {{ echo "DIE $*"; exit 1; }}; die_denied() {{ echo "DENIED $*"; exit 3; }}; source {HERE}/s3_put.sh; put {file or f} {key}'
    return subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True)


def test_a_new_key_is_uploaded(env):
    r = run_put(env)
    assert r.returncode == 0 and "uploaded" in r.stdout
    assert (env[0] / "bucket" / "k__x.bin").read_bytes() == b"hello shard"


def test_same_content_is_skipped_by_checksum(env):
    run_put(env)
    r = run_put(env)
    assert r.returncode == 0 and "same content" in r.stdout


def test_same_size_but_different_content_is_refused_not_skipped(env):
    run_put(env)
    other = env[0] / "g.bin"
    other.write_bytes(b"hello SHARD")                       # same size, other bytes
    r = run_put(env, file=other)
    assert r.returncode == 1 and "other content" in r.stdout
    assert (env[0] / "bucket" / "k__x.bin").read_bytes() == b"hello shard"   # untouched


def test_same_size_object_stored_without_a_checksum_is_compared_by_download(env):
    run_put(env)
    other = env[0] / "g.bin"
    other.write_bytes(b"hello SHARD")
    r = run_put(env, mode="nochecksum", file=other)
    assert r.returncode == 1
    assert run_put(env, mode="nochecksum").returncode == 0           # the real same bytes still pass


def test_access_denied_is_a_failure_with_its_own_exit_code(env):
    r = run_put(env, mode="deny")
    assert r.returncode == 3 and "denied" in r.stdout.lower()
    assert not (env[0] / "bucket" / "k__x.bin").exists()


@pytest.mark.parametrize("mode", ["head403", "neterr"])
def test_a_head_error_that_is_not_absence_stops_instead_of_uploading(env, mode):
    r = run_put(env, mode=mode)
    assert r.returncode == 1 and "not an absent key" in r.stdout
    assert not (env[0] / "bucket" / "k__x.bin").exists()
