"""CPU test of public_repo.py on small folders that the test makes itself.

    python teams/11-release/release/public_repo/test_public_repo.py      # or: python -m pytest -q <this file>
"""
import contextlib
import hashlib
import io
import json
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
               "ok.txt": "user" + "@" + "example.com /home/user/x"}
        for n, s in bad.items():
            with open(os.path.join(d, n), "w") as h:
                h.write(s)
        assert pr.scan(d, sorted(bad)) == {"e-mail address": ["mail.txt"], "access key": ["key.txt"],
                                              "private key": ["pem.txt"], "home folder": ["home.txt"]}


MODELS = ["A" "100", "H" "200", "NVIDIA " "H" "100", "GeFor" "ce R" "TX 3" "090", "R" "TX 4" "090 Ti", "Tes" "la T" "4",
          "Apple " "M" "1", "EP" "YC", "Kaggle T" "4", "p5" ".48xlarge"]
FINE = ["", "a GPU", "the CPU of one laptop", "page A1", "tests T4 and L4", "step 100", "sha100a200", "width 300"]
RULE = {"path": r"(^|[/_.-])kas([/_.-]|$)|kas_", "code": r"KASH" r"ead|^\s*def\s+\w*kas_"}


def test_hardware_names_are_found_and_types_are_not():
    with tempfile.TemporaryDirectory() as d:
        for i, text in enumerate(MODELS + FINE):
            with open(os.path.join(d, f"{i:02}.txt"), "w") as h:
                h.write("one\n" + text + "\n")
        files = sorted(os.listdir(d))
        assert pr.hardware(d, files) == [f"{f} line 2" for f in files[:len(MODELS)]]


def test_held_back_files_are_found_by_path_and_by_code():
    with tempfile.TemporaryDirectory() as d:
        files = {"a/kas_x.py": "", "a/kas/x.md": "", "a/b.py": "x = 1\nhead = KASH" "ead()\n", "a/c.py": "def fold_kas_x():\n",
                 "a/d.md": "The text may name KASH" "ead.", "a/kasten.py": "x = 1"}
        for f, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True)
            with open(os.path.join(d, f), "w") as h:
                h.write(text)
        assert pr.held_back(d, sorted(files), RULE) == ["a/b.py line 2", "a/c.py line 1", "a/kas/x.md (path)", "a/kas_x.py (path)"]
        assert pr.held_back(d, sorted(files), None) == [] and pr.held_back(d, [], RULE) == []


def test_a_large_file_goes_in_only_by_name_and_sha256():
    with tempfile.TemporaryDirectory() as d:
        sizes = {"at_limit.bin": 1_000_000, "big.bin": 1_000_001, "small.bin": 0}
        for f, n in sizes.items():
            with open(os.path.join(d, f), "wb") as h:
                h.write(b"x" * n)
        kept, good = sorted(sizes), hashlib.sha256(b"x" * 1_000_001).hexdigest()
        assert pr.large(d, kept, 1, {}) == ["big.bin is over 1 MB"]
        assert pr.large(d, kept, 1, {"big.bin": good}) == []
        assert pr.large(d, kept, 1, {"big.bin": "0" * 64}) == ["big.bin does not have the sha256 of the layout"]
        assert pr.large(d, ["small.bin"], 1, {"big.bin": good}) == ["big.bin is allowed and does not go in"]
        assert pr.large(d, [], 1, {}) == []


def test_the_allowed_tokenizer_has_the_sha256_of_the_tokenizer_release():
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(pr.__file__)), *[".."] * 4))
    with open(os.path.join(os.path.dirname(os.path.abspath(pr.__file__)), "layout.json"), encoding="utf-8") as h:
        allow = json.load(h)["allow_large"]
    with open(os.path.join(root, "teams/03-tokenizer/release/SHA256SUMS"), encoding="utf-8") as h:
        sums = dict(reversed(r.split()) for r in h if r.strip())
    assert list(allow) == ["teams/03-tokenizer/release/tokenizer.json"]
    assert allow["teams/03-tokenizer/release/tokenizer.json"] == sums["release/tokenizer.json"]


def test_left_out_files_and_compiled_files_stay_out():
    lay = dict(layout(t01_a=["code"]), left_out={"why": ["teams/01-a/code/y.py"]})
    files = ["teams/01-a/code/x.py", "teams/01-a/code/x.pyc", "teams/01-a/code/y.py"]
    assert pr.select(lay, files) == (["teams/01-a/code/x.py"], [])
    assert pr.select(lay, files[:1])[1] == ["left out and not on main: teams/01-a/code/y.py"]


def test_the_exit_code_and_no_build_on_a_planted_file():
    with tempfile.TemporaryDirectory() as d:
        root, out = os.path.join(d, "root"), os.path.join(d, "out")
        os.makedirs(os.path.join(root, "teams", "01-a", "code"))
        lay = {"teams": {"01-a": {"becomes": "x", "take": ["code"]}}, "max_file_mb": 5, "held_back": RULE,
               "root_files": {"README.md": "teams/01-a/code/R.md"}, "left_out": {}}

        def run(plant, text, left_out=()):
            for f in os.listdir(os.path.join(root, "teams", "01-a", "code")):
                os.remove(os.path.join(root, "teams", "01-a", "code", f))
            for f, t in (("R.md", "read me"), (plant, text)):
                with open(os.path.join(root, "teams", "01-a", "code", f), "w") as h:
                    h.write(t)
            lay["left_out"] = {"why": ["teams/01-a/code/" + f for f in left_out]}
            with open(os.path.join(d, "layout.json"), "w") as h:
                json.dump(lay, h)
            subprocess.run(["git", "-C", root, "add", "-A"], check=True, capture_output=True)
            with contextlib.redirect_stdout(io.StringIO()) as text_out:
                code = pr.main(["--root", root, "--layout", os.path.join(d, "layout.json"), "--out", out])
            return code, "not built" in text_out.getvalue(), os.path.exists(out)

        subprocess.run(["git", "init", "-q", root], check=True)
        assert run("m.json", '{"gpu": "' + MODELS[3] + '"}') == (1, True, False)
        assert run("kas_x.py", "x = 1") == (1, True, False)
        assert run("big.bin", "x" * 5_000_001) == (1, True, False)
        assert run("kas_x.py", "x = 1", ["kas_x.py"]) == (0, False, True)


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
