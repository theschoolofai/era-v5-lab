"""Unit tests for h3_checks/labse_check.py's FLORES+ download rule: FLORES+ goes into its own Hugging Face cache
(HF_HOME), never the default one that holds corpus downloads (eval_firewall.md, section 4, rule 4).

No download happens: a stand-in `datasets` module answers load_dataset, and the files for --flores-dir are made up.

  python3 -B -m pytest dedup/tests/test_labse_check.py
"""
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h3_checks"))
import labse_check  # noqa: E402


@pytest.fixture
def fake_datasets(monkeypatch):
    calls = []

    class Split:
        column_names = ["id", "text"]

        def __getitem__(self, col):
            return ["A made-up sentence."]

    def load_dataset(*args, **kwargs):
        calls.append(args)
        return Split()

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    return calls


@pytest.mark.parametrize("home", [None, "~/.cache/huggingface", "~/.cache/huggingface/sub"])
def test_the_download_is_refused_without_a_cache_of_its_own(monkeypatch, fake_datasets, home):
    if home is None:
        monkeypatch.delenv("HF_HOME", raising=False)
    else:
        monkeypatch.setenv("HF_HOME", home)
    with pytest.raises(SystemExit, match="set HF_HOME to a folder of its own"):
        labse_check.load_flores("eng_Latn", None)
    assert fake_datasets == []                                   # nothing was downloaded


def test_the_download_goes_ahead_with_its_own_cache(tmp_path, monkeypatch, fake_datasets):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_home"))
    assert labse_check.load_flores("eng_Latn", None) == ["A made-up sentence."]
    assert fake_datasets == [("openlanguagedata/flores_plus", "eng_Latn")]


def test_flores_dir_needs_no_download(tmp_path, monkeypatch, fake_datasets):
    monkeypatch.delenv("HF_HOME", raising=False)
    (tmp_path / "eng_Latn.txt").write_text("One made-up line.\nAnother made-up line.\n", encoding="utf-8")
    assert labse_check.load_flores("eng_Latn", tmp_path) == ["One made-up line.", "Another made-up line."]
    assert fake_datasets == []
