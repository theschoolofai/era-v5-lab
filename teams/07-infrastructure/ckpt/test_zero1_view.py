"""Checkpoints on the production layout for the first V5 run (TSAI, 4 Dec): ZeRO-1 + LogicalView sharded save.

CPU only, gloo, 2 ranks; about 1 min. Needs a checkout of the review repository (era-v5-review-team-07):
    cd teams/07-infrastructure
    V5_REVIEW_REPO=$V5_REVIEW python -m pytest -q ckpt/test_zero1_view.py
    V5_REVIEW_REPO=$V5_REVIEW V5_TEST_REMOTE=s3://bucket/prefix python -m pytest -q ckpt/test_zero1_view.py  # S3

In simple words: under ZeRO-1 each GPU keeps only its share of the optimizer state. The checkpoint must save every
share (no rank's share lost), and a restart must continue on exactly the same loss curve, on the same number of
GPUs or on fewer. Expert parallelism is not covered: v5/dist/ep.py is not in the review repository.
"""
import json
import os
import socket
import struct
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "zero1_view_worker.py")
REVIEW = os.environ.get("V5_REVIEW_REPO", "")
pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(REVIEW, "v5", "dist", "ckpt_view.py")),
                                reason="set V5_REVIEW_REPO to a checkout of era-v5-review-team-07")


def rdzv():
    """127.0.0.1 and a free port, not --standalone (a laptop's .local host name may not resolve)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return ["--master-addr", "127.0.0.1", "--master-port", str(s.getsockname()[1])]


@pytest.fixture
def run(tmp_path, monkeypatch):
    base = os.environ.get("V5_TEST_REMOTE")
    remote = f"{base.rstrip('/')}/{tmp_path.name}" if base else str(tmp_path / "store")
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))

    def go(name, *args, world=2, threads="1", async_save="0"):
        out = tmp_path / f"{name}.json"
        cmd = [WORKER] if world == 1 else ["-m", "torch.distributed.run", *rdzv(), f"--nproc_per_node={world}", WORKER]
        env = dict(os.environ, V5_SAVE_THREADS=threads, V5_ASYNC_SAVE=async_save, CUDA_VISIBLE_DEVICES="",
                   OMP_NUM_THREADS="1")   # torchrun sets 1; the checkpoint env check compares it
        p = subprocess.run([sys.executable, *cmd, "--local", str(tmp_path / f"local_{name}"), "--remote", remote,
                            "--out", str(out), *map(str, args)], env=env, capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        return json.loads(out.read_text())
    go.remote = remote
    return go


@pytest.mark.parametrize("threads,async_save", [("1", "0"), ("4", "0"), ("4", "1")])
def test_zero1_kill_and_resume_is_bit_equal(run, threads, async_save):
    """Save at step 6 under ZeRO-1, stop, start again on 2 ranks: steps 7-12 give the same loss bits as a run that
    never stopped. Serial and parallel save (V5_SAVE_THREADS), blocking and async."""
    straight = run("straight", "--run-id", "s", "--steps", 12, threads=threads, async_save=async_save)
    assert straight["optims"] == ["ZeroMuon", "ZeroAdamW"]
    first = run("first", "--run-id", "r", "--steps", 6, "--save-at", 6, threads=threads, async_save=async_save)
    resumed = run("resumed", "--run-id", "r", "--steps", 12, "--resume", threads=threads, async_save=async_save)
    assert resumed["restore"]["step"] == 6
    assert first["data_files"] == 2 * int(threads)      # 2 ranks x V5_SAVE_THREADS files: the save really ran parallel
    assert {**first["losses"], **resumed["losses"]} == straight["losses"]


def test_zero1_state_is_sharded_and_every_share_saved(run):
    """Rank 0 holds only part of the optimizer state (ZeRO-1), yet the checkpoint has all of it: a restore on 1
    rank with plain Muon/AdamW (the state gathered back to one owner) continues on the same curve as 2 ranks."""
    one = run("one", "--run-id", "one", "--steps", 1, world=1)
    straight = run("straight", "--run-id", "s", "--steps", 8)
    assert straight["rank0_state_tensors"] < one["rank0_state_tensors"]
    run("first", "--run-id", "w", "--steps", 4, "--save-at", 4)
    down = run("down", "--run-id", "w", "--steps", 8, "--resume", world=1)
    assert down["restore"]["step"] == 4 and down["restore"].get("resharded") is True
    for step, bits in down["losses"].items():
        a = _f(bits)
        b = _f(straight["losses"][step])
        # world 1 sums the batch in another order than 2 ranks + all-reduce: equal to a few ulps, not bit for bit
        assert abs(a - b) <= 1e-5 * abs(b), (step, a, b)


def _f(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]
