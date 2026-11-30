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


def _settings(nb: dict) -> dict:
    """Run the settings cell (plain assignments and one assert) and return its variables."""
    ns: dict = {}
    exec("".join(nb["cells"][1]["source"]), ns)
    return ns


def _build(tmp_path):
    return json.loads(b.build(tmp_path / "nb.ipynb").read_text())


def test_the_guard_runs_at_its_defaults_in_the_built_and_the_committed_notebook(tmp_path):
    """Mutation guard: a relaxed guard (check 4 as a warning, a looser check 3) must fail this test."""
    for nb in (_build(tmp_path), json.loads((b.HERE / "e2e_gguf.ipynb").read_text())):
        ns = _settings(nb)
        assert ns["GUARD"] == {}, ns["GUARD"]
        assert ns["FORMATS"] == ["bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"] or ns["SMOKE"]          # the smoke default may use two formats
    loop = "".join(_build(tmp_path)["cells"][8]["source"])                    # the per-format loop: guard settings come only from GUARD
    assert "GUARD.items()" in loop and "EVAL_GUARD" not in loop


def test_a_quantized_file_is_hashed_right_after_llama_quantize_and_before_the_guard_and_the_scoring(tmp_path):
    cell = "".join(_build(tmp_path)["cells"][8]["source"])
    quantize = cell.index("{QUANTIZE} {extra}")
    record = cell.index('chain_stage("quantize"')
    guard = cell.index("test_llamacpp_lm.py")
    scoring = cell.index("        run_format(fmt, gguf, gpu_layers)")
    assert quantize < record < guard < scoring
    assert cell.count('chain_stage("quantize"') == 1 and 'chain_stage("score"' in cell


def test_the_paired_stage_records_the_samples_files_it_reads_with_their_format_prefix(tmp_path):
    src = "".join("".join(c["source"]) for c in _build(tmp_path)["cells"] if c["cell_type"] == "code")
    i = src.index('chain_stage("paired"')
    stage = src[i:i + 520]
    assert "*.samples.jsonl" in stage and "named_inputs=" in stage and "summary.json" not in stage


def test_the_committed_notebook_is_the_one_that_ran_on_kaggle():
    """The built notebook of the real run (version e2e-4fb944ce3721) with the two settings edited on Kaggle: SMOKE False and RUN_BY."""
    nb = json.loads((b.HERE / "e2e_gguf.ipynb").read_text())
    src = ""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"cell{i}", "exec")
            src += "".join(c["source"])
    ns = _settings(nb)
    assert 'NOTEBOOK_VERSION = "e2e-4fb944ce3721"' in src and ns["SMOKE"] is False and ns["RUN_BY"] == "SomaKorada07"
    assert ns["CAP"] is None and ns["TASKS"] == ["mmlu", "arc_challenge"] and ns["FORMATS"] == ["bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"] and ns["GUARD"] == {}
    assert 'chain_stage("score"' in src
