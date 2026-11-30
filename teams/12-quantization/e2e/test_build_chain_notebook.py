"""The notebook builder stops when eval_wide.ipynb loses an anchor, and the notebook it writes compiles.

    python -m pytest test_build_chain_notebook.py -q
"""
import json, sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_chain_notebook as b  # noqa: E402


def test_the_built_notebook_compiles_and_carries_the_chain_steps(tmp_path):
    nb = json.loads(b.build(tmp_path / 'nb.ipynb').read_text())
    src = ""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"cell{i}", "exec")
            src += "".join(c["source"])
    for needle in ('chain_stage("convert"', 'chain_stage("quantize"', 'chain_stage("score"', "chain.py attach", "--only-present", "SMOKE = True"):
        assert needle in src, needle


def test_the_embedded_chain_py_is_the_file(tmp_path):
    nb = json.loads(b.build(tmp_path / 'nb.ipynb').read_text())
    cell = "".join(next(c for c in nb["cells"] if "CHAIN_PY = " in "".join(c["source"]))["source"])
    ns: dict = {}
    exec(cell.split("open(f")[0].replace("import shlex", ""), {}, ns)
    assert ns["CHAIN_PY"] == (b.HERE / "chain.py").read_text()


def test_a_missing_anchor_stops_the_build():
    cell = {"source": ["nothing here\n"]}
    with pytest.raises(SystemExit, match="anchor not found"):
        b.patch(cell, "an anchor that is not there", "x")
    twice = {"source": ["a a\n"]}
    with pytest.raises(SystemExit, match="exactly once"):
        b.patch(twice, "a", "b")


def test_the_committed_notebook_is_the_one_that_ran_on_kaggle():
    nb = json.loads((b.HERE / "e2e_gguf.ipynb").read_text())
    src = ""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"cell{i}", "exec")
            src += "".join(c["source"])
    assert 'NOTEBOOK_VERSION = "e2e-4fb944ce3721"' in src and 'TASKS = ["mmlu", "arc_challenge"]' in src and "chain_stage(\"score\"" in src
