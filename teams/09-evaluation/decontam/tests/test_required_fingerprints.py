"""Tests for the required --fingerprints flag (G9): no checker picks a set on its own.

    pytest teams/09-evaluation/decontam/tests/test_required_fingerprints.py -q

Rahul warned in G9 on 13 Dec that the checkers still used the v2 set when --fingerprints was not
given, while production shards must use v3.2, so a production check that omitted the flag silently
ran against the wrong fingerprint set and passed. The fix: --fingerprints is required
(canary_scan.py: or --lab-only), so every run names its set. v2 still ships and stays selectable
for a historical rerun; the production set is fpset.PRODUCTION_VERSION (v3.2, fingerprints/V32_FROZEN.md).
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

import canary_scan
import check_jsonl as cj
import check_shards as cs
import fpset

HERE = Path(fpset.__file__).resolve().parent
FINGERPRINTS = HERE.parent / "fingerprints"
CHECKERS = ("decontam_check.py", "canary_scan.py", "check_shards.py", "check_jsonl.py")
REQUIRED = "the following arguments are required: --fingerprints"  # argparse's error for a missing flag
shipped = pytest.mark.skipif(not (FINGERPRINTS / "v32" / "MANIFEST.json").exists(),
                             reason="no shipped v32 set")


def run_script(name, *args):
    return subprocess.run([sys.executable, str(HERE / name), *map(str, args)],
                          capture_output=True, text=True)


# ---- a run that does not name its set stops before it checks anything ----

def test_decontam_check_without_fingerprints_fails(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("plain words about the weather and the harvest", encoding="utf-8")
    r = run_script("decontam_check.py", doc)
    assert r.returncode == 2 and REQUIRED in r.stderr and r.stdout == ""


def test_canary_scan_without_fingerprints_or_lab_only_fails(tmp_path, capsys):
    doc = tmp_path / "doc.txt"
    doc.write_text("plain words", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        canary_scan.main([str(doc)])
    assert e.value.code == 2
    assert "--fingerprints" in capsys.readouterr().err


def test_canary_scan_lab_only_needs_no_set(tmp_path, capsys):
    doc = tmp_path / "doc.txt"
    doc.write_text("plain words", encoding="utf-8")
    assert canary_scan.main([str(doc), "--lab-only"]) == 0
    assert "docs 1 with_canary 0 hits 0" in capsys.readouterr().err


def test_check_shards_requires_fingerprints(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cs.main([str(tmp_path), "--tokenizer", str(tmp_path / "tokenizer.json"), "--work", str(tmp_path / "w")])
    assert e.value.code == 2
    assert REQUIRED in capsys.readouterr().err


def test_check_jsonl_requires_fingerprints(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cj.main([str(tmp_path / "a.jsonl"), "--work", str(tmp_path / "w")])
    assert e.value.code == 2
    assert REQUIRED in capsys.readouterr().err


def test_heldout_prompt_f2_requires_fingerprints():
    script = HERE.parent / "prompts_heldout" / "gen_heldout_prompts.py"
    r = subprocess.run([sys.executable, str(script), "--check-f2"], capture_output=True, text=True)
    assert r.returncode == 2 and "--fingerprints is required with --check-f2" in r.stderr


# ---- a set that is named explicitly works; a wrong one is refused ----

@shipped
def test_the_production_set_v32_works(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("plain words about the weather and the harvest", encoding="utf-8")
    r = run_script("decontam_check.py", doc, "--fingerprints", FINGERPRINTS / "v32",
                   "--expect-set-sha256", fpset.PINS["v32"])
    assert r.returncode == 0, r.stderr
    assert f"fingerprints v32 set_sha256 {fpset.PINS['v32']} (full set)" in r.stderr


@shipped
def test_v2_still_works_for_a_historical_rerun(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("plain words", encoding="utf-8")
    r = run_script("canary_scan.py", doc, "--fingerprints", FINGERPRINTS / "v2",
                   "--expect-set-sha256", fpset.PINS["v2"])
    assert r.returncode == 0, r.stderr
    assert re.search(r"^canaries \d+ from ", r.stderr, re.M)  # the v2 canaries were loaded


def test_an_unknown_fingerprint_version_is_a_usage_error(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("plain words", encoding="utf-8")
    unknown_set = tmp_path / "v99"
    unknown_set.mkdir()
    (unknown_set / "MANIFEST.json").write_text('{"version":"v99"}', encoding="utf-8")
    r = run_script("decontam_check.py", doc, "--fingerprints", unknown_set)
    assert r.returncode == 2 and "unknown fingerprint version 'v99'" in r.stderr and r.stdout == ""


# ---- the docs do not rely on the old v2 default ----

def readme_commands():
    """The shell commands of the README's code blocks, with the '\\' continuations joined."""
    commands, buf = [], None
    for line in (HERE / "README.md").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if buf is not None:
            buf += " " + s
        elif re.match(r"python\S*\s", s):
            buf = s
        if buf is not None and not s.endswith("\\"):
            commands.append(buf)
            buf = None
    return commands


def test_readme_commands_name_their_fingerprint_set():
    """Every README example that runs a checker names its set with --fingerprints (or scans --lab-only),
    and the production examples name v3.2. No example may rely on a default set."""
    text = (HERE / "README.md").read_text(encoding="utf-8")
    assert "The default set is v2" not in text
    checked = [c for c in readme_commands() if any(re.search(rf"\b{n}\b", c) for n in CHECKERS)]
    assert checked, "the test no longer finds the README's checker commands"
    for c in checked:
        assert "--fingerprints" in c or "--lab-only" in c, c
    assert "--fingerprints teams/09-evaluation/fingerprints/v32" in text
    heldout_docs = HERE.parent / "prompts_heldout" / "README.md"
    assert "--check-f2 --fingerprints ../fingerprints/v3" in heldout_docs.read_text(encoding="utf-8")
