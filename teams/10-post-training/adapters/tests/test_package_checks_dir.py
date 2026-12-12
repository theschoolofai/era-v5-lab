"""V10-LD-001 follow-up: `checks_dir` is a folder INSIDE the one package root.

`assemble` writes the runner, helpers and aliases under it, and `verify` reads it back from the package's own manifest. Before this check, a value with
a `..` part (from the command line or a hand-edited manifest) put those files next to the package, and `verify` returned no mismatch for a package that
held no runner at all."""
import hashlib, json, pathlib, subprocess, sys
import pytest

A = pathlib.Path(__file__).resolve().parents[1]
ROOT = A.parents[2]
sys.path.insert(0, str(A))
import package_assemble as pa  # noqa: E402


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


@pytest.fixture
def current(tmp_path):
    table = tmp_path / "T.csv"
    table.write_text("check_id,status,requirement,evidence,evidence_level,linked_proof,source\nX-1,PASS,r,e,helper,,a.csv\n")
    side = tmp_path / "T.sidecar.json"
    side.write_text(json.dumps({"schema": "check-table-sidecar/1", "builder_sha256": sha(A / "build_table.py")}))
    return table, side


@pytest.mark.parametrize("bad", ["../outside", "03_post_training/../../outside", "/abs", "/", ".", "a\\b"])
def test_assemble_refuses_a_checks_dir_outside_the_package_and_writes_nothing(tmp_path, current, bad):
    out = tmp_path / "pkg"
    with pytest.raises(SystemExit, match="relative folder inside the package"):
        pa.assemble(ROOT, out, *current, checks_dir=bad)
    assert not (tmp_path / "outside").exists()
    assert not out.exists() or not any(out.iterdir())


def test_verify_reports_a_manifest_whose_checks_dir_leaves_the_package(tmp_path, current):
    """A correct checks folder beside the package and a manifest pointing at it: the package itself holds no runner, so it must not verify."""
    side_root = tmp_path / "beside"
    pa.assemble(ROOT, side_root, *current, checks_dir="03_post_training")
    out = tmp_path / "pkg"
    pa.assemble(ROOT, out, *current, checks_dir="03_post_training")
    for f in sorted((out / "03_post_training").rglob("*"), reverse=True):
        f.unlink() if f.is_file() else f.rmdir()
    (out / "03_post_training").rmdir()
    m = json.loads((out / "PACKAGE_MANIFEST.json").read_text())
    m["checks_dir"] = "../beside/03_post_training"
    (out / "PACKAGE_MANIFEST.json").write_text(json.dumps(m))
    bad = pa.verify(ROOT, out)
    assert [b["kind"] for b in bad] == ["checks_dir"] and bad[0]["file"] == "PACKAGE_MANIFEST.json"
    cli = subprocess.run([sys.executable, str(A / "package_assemble.py"), "verify", "--source", str(ROOT), "--package", str(out)], capture_output=True, text=True)
    assert cli.returncode == 2 and "checks_dir" in cli.stdout


@pytest.mark.parametrize("good", ["03_post_training", "03_post_training/", "a/b", "./03_post_training"])
def test_a_relative_checks_dir_still_assembles_and_verifies(tmp_path, current, good):
    out = tmp_path / "pkg"
    m = pa.assemble(ROOT, out, *current, checks_dir=good)
    assert m["checks_dir"] == good.strip("/").removeprefix("./")
    assert (out / m["checks_dir"] / "scripts" / "run_checks.py").is_file()
    assert pa.verify(ROOT, out) == []
