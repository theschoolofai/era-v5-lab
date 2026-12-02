"""Determinism: same config and shards give the same bytes across runs, processes, access order, shard layout
and resume. Across code versions and machines the state's resume check does the guarding (see
test_resume_refuses_a_loader_that_lays_out_differently). CPU, synthetic shards."""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from dataio.mixture import loader as ml
from test_mixture_loader import Corpus

HERE = Path(__file__).resolve().parent
PKG = HERE.parent                      # teams/06-performance
N = 40                                 # batches per check; the small packs pass several epochs in this many


def hashes(loader, ns):
    return [ml.batch_sha256(loader.global_batch(n)) for n in ns]


def run_next(config, n=N, log=None):
    loader = ml.MixtureLoader(config, log_path=log)
    return [ml.batch_sha256(loader.next()) for _ in range(n)]


def digest(items) -> str:
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


@pytest.fixture
def corpus(tmp_path):
    return Corpus(tmp_path / "c")


# ---- one process: any order, any shard layout, other code using the global RNGs ----------------------------------

def test_same_bytes_in_any_order_and_shard_layout(corpus, tmp_path):
    cfg = corpus.config()
    ref = run_next(cfg)
    assert len(set(ref)) == N and run_next(cfg) == ref                # batches differ; a fresh run is the same
    order = list(range(N))
    random.Random(5).shuffle(order)
    loader = ml.MixtureLoader(cfg)
    np.random.seed(999), torch.manual_seed(999), random.seed(999)     # other code drawing from the global RNGs
    for n in order + [N - 1, 0, N - 1, 3, 3]:                         # random order, repeats, jumps across epochs
        np.random.random(17), torch.rand(3), random.random()
        assert ml.batch_sha256(loader.global_batch(n)) == ref[n], n
    files = sorted(p for p in corpus.root.iterdir() if p.name != corpus.csv.name)
    one, two = tmp_path / "x" / "deep" / "one", tmp_path / "y" / "two"
    one.mkdir(parents=True)
    two.mkdir(parents=True)
    groups = {}
    for p in files:
        groups.setdefault(p.name.split(".")[0], []).append(p)
    for i, sid in enumerate(sorted(groups, reverse=True)):        # written in reverse order, split over two roots
        for p in reversed(groups[sid]):
            shutil.copyfile(p, (one if i % 2 else two) / p.name)  # new mtimes, new inodes
    moved = json.loads(json.dumps(cfg))
    moved["shards"]["roots"] = [str(two), str(one.parent)]       # other root order, one root a parent dir
    moved_loader = ml.MixtureLoader(moved)
    assert moved_loader.manifest == ml.MixtureLoader(cfg).manifest and hashes(moved_loader, range(N)) == ref


# ---- separate processes --------------------------------------------------------------------------------------------

CHILD = r"""
import json, random, sys
import numpy as np, torch
from dataio.mixture import loader as ml
cfg_path, out_path, mode, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
np.random.seed(k); torch.manual_seed(k); random.seed(k); torch.set_num_threads(1 + k % 3)
cfg = json.load(open(cfg_path))
loader = ml.MixtureLoader(cfg, log_path=out_path + ".log")
if mode == "resume":
    loader.load_state_dict(json.load(open(out_path + ".state_in")))
hs = [ml.batch_sha256(loader.next()) for _ in range(int(sys.argv[5]))]
json.dump({"hashes": hs, "state": loader.state_dict(), "hash_of_str": hash("probe")}, open(out_path, "w"))
"""


def child(tmp_path, cfg, name, k, n, mode="run", state=None):
    cfg_path, out = tmp_path / f"{name}.cfg.json", tmp_path / f"{name}.json"
    cfg_path.write_text(json.dumps(cfg))
    if state is not None:
        Path(str(out) + ".state_in").write_text(json.dumps(state))
    env = dict(os.environ, PYTHONHASHSEED=str(k), PYTHONPATH=str(PKG))
    subprocess.run([sys.executable, "-c", CHILD, str(cfg_path), str(out), mode, str(k), str(n)],
                   cwd=tmp_path, env=env, check=True, timeout=300)
    return json.loads(out.read_text()), Path(str(out) + ".log").read_bytes()


def test_separate_processes_agree_and_resume(corpus, tmp_path):
    """Other PYTHONHASHSEED, global seeds and thread counts per process: same batches, same log; a run stopped at
    N/2 and resumed in a new process continues with the same batches."""
    cfg = corpus.config()
    ref = run_next(cfg)
    a, log_a = child(tmp_path, cfg, "a", 1, N)
    b, log_b = child(tmp_path, cfg, "b", 2, N)
    assert a["hash_of_str"] != b["hash_of_str"]                   # the hash seed really differed
    assert a["hashes"] == b["hashes"] == ref and log_a == log_b
    first, _ = child(tmp_path, cfg, "first", 3, N // 2)
    second, _ = child(tmp_path, cfg, "second", 4, N - N // 2, mode="resume", state=first["state"])
    assert first["hashes"] + second["hashes"] == ref
