"""CPU test of public_repo.py on small folders that the test makes itself.

    python teams/11-release/release/public_repo/test_public_repo.py      # or: python -m pytest -q <this file>
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import public_repo as pr  # noqa: E402

FILES = ["teams/01-a/code/x.py", "teams/01-a/jobs/log.txt", "teams/02-b/tool.py"]


def layout(**take):
    return {"teams": {t.replace("_", "-")[1:]: {"take": v} for t, v in take.items()}}


def test_only_listed_paths_go_in():
    assert pr.select(layout(t01_a=["code"], t02_b=["tool.py"]), FILES) == (
        ["teams/01-a/code/x.py", "teams/02-b/tool.py"], [])


def test_missing_path_double_path_and_missing_team_are_problems():
    assert "02-b: gone is not on main" in pr.select(layout(t01_a=["code"], t02_b=["gone"]), FILES)[1]
    assert pr.select(layout(t01_a=["code", "code/x.py"], t02_b=["tool.py"]), FILES)[1] == ["01-a: code/x.py is listed twice"]
    assert pr.select(layout(t01_a=["code"]), FILES)[1] == ["team folder without a row: 02-b"]


def test_a_longer_name_is_not_inside_a_shorter_one():
    files = ["teams/01-a/spec_v1/a.py", "teams/01-a/spec_v1_1/b.py"]
    assert pr.select(layout(t01_a=["spec_v1"]), files)[0] == ["teams/01-a/spec_v1/a.py"]


def test_empty_input_and_one_file():
    assert pr.select({"teams": {}}, []) == ([], [])
    assert pr.named_paths("") == [] and pr.outside([], set(), set()) == []
    assert pr.select(layout(t01_a=["f.py"]), ["teams/01-a/f.py"]) == (["teams/01-a/f.py"], [])


def test_paths_that_text_names():
    assert pr.named_paths("run teams/01-a/code/x.py, then teams/02-b/tool.py.") == [
        "teams/01-a/code/x.py", "teams/02-b/tool.py"]
    assert pr.outside(["teams/01-a/jobs", "teams/01-a/code", "teams/09-z/none"],
                      pr.index(FILES[:1]), pr.index(FILES)) == ["teams/01-a/jobs"]


def test_scan_finds_each_kind():
    with tempfile.TemporaryDirectory() as d:
        bad = {"mail.txt": "a.person" + "@" + "mail.com", "key.txt": "AKIA" + "A" * 16,
               "pem.txt": "-----BEGIN " + "PRIVATE KEY-----", "home.txt": "/home" + "/someone/x",
               "big.bin": "x" * 1_100_000, "ok.txt": "user" + "@" + "example.com /home/user/x"}
        for n, s in bad.items():
            with open(os.path.join(d, n), "w") as h:
                h.write(s)
        assert pr.scan(d, sorted(bad), 1) == {"e-mail address": ["mail.txt"], "access key": ["key.txt"],
                                              "private key": ["pem.txt"], "home folder": ["home.txt"],
                                              "larger than 1 MB": ["big.bin"]}


def test_two_builds_in_two_processes_are_the_same():
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "src")
        for f in FILES + ["R.md"]:
            os.makedirs(os.path.dirname(os.path.join(src, f)), exist_ok=True)
            with open(os.path.join(src, f), "w") as h:
                h.write(f)
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import public_repo as p; "
                "p.build(sys.argv[2], sys.argv[4:], sys.argv[3], {'README.md': 'R.md'})")
        sums = []
        for out in ("one", "two"):
            subprocess.run([sys.executable, "-c", code, os.path.dirname(os.path.abspath(pr.__file__)), src,
                            os.path.join(d, out), *FILES], check=True)
            with open(os.path.join(d, out, "SHA256SUMS")) as h:
                sums.append(h.read())
        assert sums[0] == sums[1] and sums[0].count("\n") == 4 and "  README.md\n" in sums[0]
        try:
            pr.build(src, FILES, os.path.join(d, "one"), {})
        except SystemExit:
            return
        raise AssertionError("build wrote into a folder that is not empty")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for n, f in tests:
        f()
        print("pass ", n)
    print(f"{len(tests)} passed")
