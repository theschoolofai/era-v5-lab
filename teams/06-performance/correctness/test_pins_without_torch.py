"""The loader pins (#1939) can be computed where torch is not installed.

Data A's finish step writes both pins, shard_list_sha256 and catalog_sha256, into the release receipt (TSAI's #1996
row 28a ruling). It gets them from dataio.mixture.shards: read_shards, manifest_sha256 and catalog_sha256 use only
numpy. Before this change the import still needed torch twice over: the package dataio/mixture/__init__.py imported
loader.py, and shards.py imports open_shard from dataio/loader.py, which imported torch at the top.

Each test here runs a fresh Python with torch blocked (sys.modules["torch"] = None), so an import of torch fails
there even on a machine that has it. CPU only, no download.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import dataio.mixture
from dataio.mixture import loader as ml
from dataio.mixture.shards import catalog_sha256, manifest_sha256, read_shards
from test_mixture_loader import DICT_SHA256, EOS_ID, P1536_SHA256, Corpus

PERFORMANCE = Path(__file__).resolve().parents[1]
NO_TORCH = "import sys; sys.modules['torch'] = None\n"


def run_without_torch(code: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(PERFORMANCE))
    return subprocess.run([sys.executable, "-c", NO_TORCH + code], cwd=PERFORMANCE, env=env,
                          capture_output=True, text=True, timeout=120)


def test_the_pins_are_the_same_without_torch(tmp_path):
    c = Corpus(tmp_path / "corpus")
    shards = read_shards(c.root, P1536_SHA256, EOS_ID, dictionary_sha256=DICT_SHA256)
    want = {"shards": len(shards), "shard_list_sha256": manifest_sha256(shards), "catalog_sha256": catalog_sha256(shards)}
    done = run_without_torch(
        "import json\n"
        "from dataio.mixture.shards import catalog_sha256, manifest_sha256, read_shards\n"
        f"s = read_shards({str(c.root)!r}, {P1536_SHA256!r}, {EOS_ID}, dictionary_sha256={DICT_SHA256!r})\n"
        "print(json.dumps({'shards': len(s), 'shard_list_sha256': manifest_sha256(s), 'catalog_sha256': catalog_sha256(s)}))\n")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == want


def test_open_shard_imports_without_torch():
    done = run_without_torch("from dataio.loader import HEADER_BYTES, open_shard\nprint(HEADER_BYTES)\n")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "1024"


def test_the_loader_names_still_need_torch_and_say_so():
    done = run_without_torch("import dataio.mixture\ndataio.mixture.MixtureLoader\n")
    assert done.returncode != 0 and "torch" in done.stderr


def test_the_package_names_are_the_loaders_own():
    for name in dataio.mixture.__all__:
        assert getattr(dataio.mixture, name) is getattr(ml, name)
    from dataio.mixture import MixtureLoader, make_loader
    assert MixtureLoader is ml.MixtureLoader and make_loader is ml.make_loader
    assert set(dataio.mixture.__all__) <= set(dir(dataio.mixture))
