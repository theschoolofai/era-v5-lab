"""The notebook builds, its cells compile and its embedded glue code equals the files.

    python -m pytest test_build_notebook.py -q
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_notebook as b  # noqa: E402


def test_cells_compile_and_embedded_sources_equal_the_files(tmp_path):
    nb = json.loads(b.build(tmp_path / 'nb.ipynb').read_text())
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"cell{i}", "exec")
    cell = next("".join(c["source"]) for c in nb["cells"] if "SOURCES = " in "".join(c["source"]))
    ns: dict = {}
    exec(cell.split("for _name")[0].replace("# the glue", "#"), {}, ns)
    assert set(ns["SOURCES"]) == set(b.SOURCES) and all(ns["SOURCES"][n] == (b.HERE / n).read_text() for n in ns["SOURCES"])


def test_settings_pin_every_revision_and_default_to_smoke(tmp_path):
    src = "".join("".join(c["source"]) for c in json.loads(b.build(tmp_path / 'nb.ipynb').read_text())["cells"])
    for pin in ("8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a", "b08601e04326c79dfdd32d625aee71d232d685c3"):
        assert pin in src
    assert "SMOKE         = True" in src and "NOTEBOOK_VERSION = \"__" not in src
