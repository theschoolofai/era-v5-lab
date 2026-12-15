"""Tests for f2_evidence.main's exit codes: 0 clean, 1 hits (report kept), 2 stopped (nothing written).

Team 9's tools are replaced by fake output in their real summary formats, on a tiny build folder; no fingerprints needed.
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
spec = importlib.util.spec_from_file_location("f2_evidence", TOOLS / "f2_evidence.py")
FE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FE)

FULL_SET = FE.F2_SET_SHA256
HIT_OUT = '{"doc_id": "d1", "flagged": true, "n_items": 2, "hits": [{"item": "milu:test:1"}, {"item": "milu:test:5"}]}\n'


def f2_err(docs=2, flagged=0, sha=FULL_SET, scope="full set"):
    by = {"milu": flagged} if flagged else {}
    return (f"fingerprints v2 set_sha256 {sha} ({scope})\ndocs {docs} flagged {flagged} "
            f"({flagged / docs:.2%}) by benchmark {by}\n")


def canary_err(docs=2, hits=0):
    return f"canaries 4 from a, b\ndocs {docs} with_canary {hits} hits {hits}\n"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def build(tmp_path):
    """A tiny build folder: summary.json with the sha256 of the pool and the audit projection (2 rows)."""
    out = tmp_path / "out"
    out.mkdir()
    pool, proj = out / "rl_math_pool_v1.parquet", out / "rl_math_pool_v1_text.parquet"
    pq.write_table(pa.table({"doc_id": ["d1", "d2"], "question": ["q1", "q2"]}), pool)
    pq.write_table(pa.table({"doc_id": ["d1", "d2"], "text": ["q1\n\na1", "q2\n\na2"]}), proj)
    summary = {"pack_id": "t", "rows": 2, "parquet_sha256": sha(pool), "audit_text_parquet_sha256": sha(proj)}
    (out / "summary.json").write_text(json.dumps(summary))
    return out, tmp_path / "ev.json"


def fake_tools(monkeypatch, f2=(0, f2_err(), ""), canary=(0, canary_err(), "")):
    """Stands in for the subprocess runner: decontam_check.py and canary_scan.py answer with (code, stderr, stdout)."""
    commands = []

    def fake(cmd, **kw):
        commands.append(cmd)
        code, err, out = f2 if "decontam_check.py" in " ".join(cmd) else canary
        return subprocess.CompletedProcess(cmd, code, stdout=out, stderr=err)
    monkeypatch.setattr(FE.subprocess, "run", fake)
    return commands


def test_clean_run_exits_0_and_writes_the_report(build, monkeypatch, capsys):
    out, ev = build
    commands = fake_tools(monkeypatch)
    assert FE.main([str(out), str(ev)]) == 0
    expected = str(FE.REPO / "teams" / "09-evaluation" / "fingerprints" / "v2")
    assert len(commands) == 2
    for cmd in commands:
        assert cmd[cmd.index("--fingerprints") + 1] == expected
    r = json.loads(ev.read_text())
    assert (r["f2"]["flagged"], r["canary"]["hits"], r["rows"]) == (0, 0, 2)
    assert "HITS" not in capsys.readouterr().err


def test_f2_hit_exits_1_and_the_report_lists_the_doc_and_item_ids(build, monkeypatch, capsys):
    out, ev = build
    fake_tools(monkeypatch, f2=(0, f2_err(flagged=1), HIT_OUT))
    assert FE.main([str(out), str(ev)]) == 1
    r = json.loads(ev.read_text())
    assert r["f2"]["flagged"] == 1
    assert r["f2"]["flagged_docs"] == [{"doc_id": "d1", "item_ids": ["milu:test:1", "milu:test:5"]}]
    assert "F2 flagged 1 docs, canary scan found 0 hits" in capsys.readouterr().err


def test_canary_hit_exits_1_and_the_report_lists_the_doc_id(build, monkeypatch, capsys):
    out, ev = build
    fake_tools(monkeypatch, canary=(1, canary_err(hits=1), '{"doc_id": "d2", "canary": "x"}\n'))
    assert FE.main([str(out), str(ev)]) == 1
    r = json.loads(ev.read_text())
    assert (r["canary"]["hits"], r["canary"]["hit_doc_ids"], r["f2"]["flagged"]) == (1, ["d2"], 0)
    assert "F2 flagged 0 docs, canary scan found 1 hits" in capsys.readouterr().err


def stops(out, ev):
    with pytest.raises(SystemExit) as e:
        FE.main([str(out), str(ev)])
    assert e.value.code == 2 and not ev.exists()


def test_a_tool_failure_exits_2_and_writes_nothing(build, monkeypatch, capsys):
    out, ev = build
    fake_tools(monkeypatch, f2=(3, "", "boom"))
    stops(out, ev)
    assert "failed (3)" in capsys.readouterr().err


def test_canary_scan_exit_2_is_a_failure_not_a_hit(build, monkeypatch):
    out, ev = build
    fake_tools(monkeypatch, canary=(2, canary_err(), ""))
    stops(out, ev)


def test_a_sha256_mismatch_exits_2_and_writes_nothing(build, monkeypatch, capsys):
    out, ev = build
    fake_tools(monkeypatch)
    pq.write_table(pa.table({"doc_id": ["d1", "d2"], "text": ["changed", "q2"]}), out / "rl_math_pool_v1_text.parquet")
    stops(out, ev)
    assert "not the ones summary.json records" in capsys.readouterr().err


def test_a_wrong_set_a_doc_count_mismatch_or_unreadable_output_exits_2(build, monkeypatch):
    out, ev = build
    fake_tools(monkeypatch, f2=(0, f2_err(sha="0" * 64), ""))
    stops(out, ev)
    fake_tools(monkeypatch, f2=(0, f2_err(scope="a sample"), ""))
    stops(out, ev)
    fake_tools(monkeypatch, f2=(0, f2_err(docs=3), ""))
    stops(out, ev)
    fake_tools(monkeypatch, canary=(0, canary_err(docs=1), ""))
    stops(out, ev)
    fake_tools(monkeypatch, f2=(0, "no summary", ""))
    stops(out, ev)


def test_canary_scan_exit_code_and_counts_that_disagree_stop(build, monkeypatch):
    out, ev = build
    fake_tools(monkeypatch, canary=(1, canary_err(hits=0), ""))
    stops(out, ev)
    fake_tools(monkeypatch, canary=(0, canary_err(hits=1), '{"doc_id": "d2"}\n'))
    stops(out, ev)


def test_flagged_lines_that_disagree_with_the_summary_count_stop(build, monkeypatch):
    out, ev = build
    fake_tools(monkeypatch, f2=(0, f2_err(flagged=0), HIT_OUT))
    stops(out, ev)
    fake_tools(monkeypatch, f2=(0, f2_err(flagged=1), ""))
    stops(out, ev)


@pytest.mark.parametrize("args", [["MISSING"], ["MISSING", "EV"], ["BUILD", "NODIR/ev.json"]])
def test_a_crash_exits_2_never_1(build, args):
    """Wrong arguments, a missing summary.json, an evidence path that cannot be written: exit 2, nothing written."""
    out, ev = build
    names = {"MISSING": str(out.parent / "missing"), "EV": str(ev), "BUILD": str(out),
             "NODIR/ev.json": str(out.parent / "nodir" / "ev.json")}
    r = subprocess.run([sys.executable, "-s", str(TOOLS / "f2_evidence.py"), *[names[a] for a in args]],
                       capture_output=True, text=True)
    assert r.returncode == 2 and not ev.exists() and not (out.parent / "nodir").exists()
