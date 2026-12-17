"""structural_identity_ids.py's encode check (#2242): it runs with tokenizers below 1.0, and skips with a note naming
tokenizers==0.23.3 when tokenizers is missing or is 1.0 or newer (1.0 makes Tokenizer a builder with no encode).
Run: python -m pytest -q teams/03-tokenizer/harness/test_structural_identity_ids.py"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t03_structural_identity_ids", HERE / "structural_identity_ids.py")
si = importlib.util.module_from_spec(_spec)
sys.modules["t03_structural_identity_ids"] = si
_spec.loader.exec_module(si)
RELEASE = HERE.parent / "release" / "tokenizer.json"


def run(monkeypatch, capsys, a, b):
    monkeypatch.setattr(sys, "argv", ["structural_identity_ids.py", str(a), str(b)])
    si.main()
    return capsys.readouterr().out


def tiny(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"model": {"vocab": {"a": 0, "b": 1}}}), encoding="utf-8")
    return path


@pytest.mark.parametrize("version, ok", [("0.21.4", True), ("0.23.3", True), ("1.0.0", False), ("1.2.0rc1", False),
                                         ("2.0", False), ("dev", False)])
def test_has_encode_is_true_only_below_1(version, ok):
    assert si.has_encode(version) is ok


def test_tokenizers_1_skips_the_encode_check_with_the_pin(monkeypatch, capsys, tmp_path):
    def refuse(_path):
        raise AssertionError("the encode check must not load a tokenizer with tokenizers 1.0")
    fake = types.SimpleNamespace(__version__="1.0.0", Tokenizer=types.SimpleNamespace(from_file=refuse))
    monkeypatch.setitem(sys.modules, "tokenizers", fake)
    path = tiny(tmp_path)
    out = run(monkeypatch, capsys, path, path)
    assert "skipped: tokenizers 1.0.0 has no Tokenizer.encode (#2242); pip install tokenizers==0.23.3" in out
    assert "all samples identical" not in out


def test_missing_tokenizers_skips_with_the_pin(monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "tokenizers", None)  # import tokenizers raises ImportError
    path = tiny(tmp_path)
    out = run(monkeypatch, capsys, path, path)
    assert "skipped: pip install tokenizers==0.23.3" in out
    assert "all samples identical" not in out


def test_tokenizers_below_1_still_runs_the_encode_check(monkeypatch, capsys):
    tokenizers = pytest.importorskip("tokenizers")
    if not si.has_encode(tokenizers.__version__):
        pytest.skip(f"tokenizers {tokenizers.__version__} is 1.0 or newer")
    out = run(monkeypatch, capsys, RELEASE, RELEASE)
    assert "all samples identical: True" in out
