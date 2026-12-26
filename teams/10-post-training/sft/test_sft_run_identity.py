"""The identity of an SFT run (sft_v1_records.run_identity) covers every file a run loads from the team tree.

A run is resumed only into the namespace whose identity it has (sft_run_state.fingerprint). convert.py loads helper files by path (render, hindi_text_prep, env_identity, source_index,
ocr2_questions, acquisition, heldout_registry, post_adapters, native_codec); if one of them is not part of the identity, a change to it (hindi_text_prep.py changes the text itself)
resumes into the old namespace and mixes rows written by two versions of the code. These tests read the loader calls of the source, so a file added to convert.py later without
adding it to the identity fails here.

    python -m pytest sft/test_sft_run_identity.py -q
"""
from __future__ import annotations

import re
import types
from pathlib import Path

import pytest
import sft_run_state as st
import sft_v1_records as rec

HERE = Path(__file__).resolve().parent
SOURCES = ("convert.py", "native_route.py", "sft_v1_records.py")                     # the files that load other files of the tree by path
NEWLY_COVERED = ("acquisition.py", "env_identity.py", "heldout_registry.py", "ocr2_questions.py", "source_index.py", "swe-task/hindi_text_prep.py")


def identity(**over):
    a = types.SimpleNamespace(set="s", revisions_json=None, roll_mb=1, max_rows=None, local_root=None)
    route = types.SimpleNamespace(kind="x", record_fields=lambda: {"route": "x"})
    ident = rec.run_identity(a, route)
    ident.update(over)
    return ident


def loaded_paths(source: str) -> set[str]:
    """The tree-relative names of the files a source loads by path: `_load(name, <path>)` and `spec_from_file_location(name, <path>)` with a path built from string pieces.
    A piece under TEAM keeps its folders (`TEAM / "chat-format" / "render.py"` -> `chat-format/render.py`); any other base is the sft folder (`HERE / "convert.py"`)."""
    out = set()
    for call in re.finditer(r"(?:_load|spec_from_file_location)\(([^\n]*)", source):
        for m in re.finditer(r'((?:\w+(?:\([^)]*\))*(?:\.\w+(?:\([^)]*\))*)*\s*/\s*)?(?:"[\w.\-]+"\s*/\s*)*)"([\w\-]+\.py)"', call.group(1)):
            base, name = m.group(1), m.group(2)
            dirs = re.findall(r'"([\w.\-]+)"\s*/', base)
            out.add("/".join([*dirs, name]) if "TEAM" in base else name)
    return out


# ---- the guard itself

def test_the_reader_of_loader_calls_finds_each_form_the_sources_use():
    src = '''
    render = _load("g10_render", TEAM / "chat-format" / "render.py")
    a = _load("x", Path(__file__).resolve().parent / "env_identity.py")
    spec = importlib.util.spec_from_file_location(name, HERE / "native_codec.py")
    b = _load("y", TEAM / "swe-task" / "hindi_text_prep.py")
    other = open(HERE / "not_loaded.py")
    '''
    assert loaded_paths(src) == {"chat-format/render.py", "env_identity.py", "native_codec.py", "swe-task/hindi_text_prep.py"}


def test_the_sources_do_load_the_files_this_test_is_about():
    found = set().union(*(loaded_paths((HERE / n).read_text(encoding="utf-8")) for n in SOURCES))
    assert set(NEWLY_COVERED) <= found and {"native_codec.py", "chat-format/render.py", "adapters/post_adapters.py"} <= found


# ---- the identity covers them

@pytest.mark.parametrize("source", SOURCES)
def test_every_file_a_source_loads_by_path_is_part_of_the_identity(source):
    code = identity()["code"]
    missing = sorted(p for p in loaded_paths((HERE / source).read_text(encoding="utf-8")) if p not in code and not p.startswith("adapters/"))
    assert not missing, f"{source} loads {missing}, which run_identity does not hash: a change to it would resume into the old namespace"
    if any(p.startswith("adapters/") for p in loaded_paths((HERE / source).read_text(encoding="utf-8"))):
        assert any(k.startswith("adapters/") for k in code)


@pytest.mark.parametrize("name", NEWLY_COVERED)
def test_each_newly_covered_file_is_in_the_identity_with_its_own_hash(name):
    path = HERE / name if "/" not in name else HERE.parent / name
    assert identity()["code"][name] == st.sha256_file(path)


@pytest.mark.parametrize("name", NEWLY_COVERED)
def test_a_change_to_that_file_alone_changes_the_identity_and_the_namespace(name, monkeypatch):
    before = identity()
    real = rec.sha256_file
    monkeypatch.setattr(rec, "sha256_file", lambda p: "9" * 64 if str(p).endswith(name) else real(p))
    after = identity()
    assert [k for k in after["code"] if after["code"][k] != before["code"][k]] == [name]
    assert st.fingerprint(after) != st.fingerprint(before)


def test_without_a_change_the_identity_is_the_same_every_time():
    assert st.fingerprint(identity()) == st.fingerprint(identity())


def test_a_file_a_run_does_not_load_does_not_change_the_identity(monkeypatch):
    before = st.fingerprint(identity())
    real = rec.sha256_file
    monkeypatch.setattr(rec, "sha256_file", lambda p: "9" * 64 if str(p).endswith(("README.md", "test_convert.py")) else real(p))
    assert st.fingerprint(identity()) == before
