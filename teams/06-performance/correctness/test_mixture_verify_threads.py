"""The shard checks at start on several threads (runtime.verify_threads), and split between ranks that start together.

With verify: full every .bin is hashed at start. Before: one after another, and on an empty index cache every rank hashed
every shard, because a marker is only there once a check has ended. What must hold now:
  - the shards, pins and batches are the same for any number of threads, and the settings are not in config_sha256;
  - a damaged shard is refused as before, with the same error, and gets no marker;
  - ranks (real processes) that start together on an empty cache hash each payload once between them;
  - a rank that dies or fails while it checks a shard does not block the others: they check it themselves;
  - without a cache, or where a file cannot be locked, every rank checks every shard itself;
  - threads are used only when a .bin is to be hashed: a restart on a full cache, or verify: size, starts none.

  cd teams/06-performance/correctness && python -m pytest test_mixture_verify_threads.py -q
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]          # teams/06-performance (as conftest.py does) and this folder

from dataio.mixture import config as mc, loader as ml, shards as sh          # noqa: E402
from test_mixture_loader import DICT_SHA256, EOS_ID, P1536_SHA256, Corpus    # noqa: E402

TRAIN_SHARDS = 12
posix_only = pytest.mark.skipif(not sh.TRUST_MARKERS or sh.fcntl is None, reason="markers and locks are POSIX only")


@pytest.fixture
def corpus(tmp_path):
    return Corpus(tmp_path / "shards")


def read(root, cache=None, threads=1):
    return sh.read_shards([root], P1536_SHA256, EOS_ID, verify="full", cache=cache, dictionary_sha256=DICT_SHA256, threads=threads)


def count_hashes(monkeypatch, delay=0.0):
    """The .bin files hashed from now on, and the most hashed at the same moment."""
    real, lock, seen = sh._sha256_file, threading.Lock(), {"bins": [], "now": 0, "most": 0}

    def counting(path, *a, **k):
        if Path(path).suffix != ".bin":
            return real(path, *a, **k)
        with lock:
            seen["bins"].append(Path(path).name)
            seen["now"] += 1
            seen["most"] = max(seen["most"], seen["now"])
        time.sleep(delay)
        try:
            return real(path, *a, **k)
        finally:
            with lock:
                seen["now"] -= 1

    monkeypatch.setattr(sh, "_sha256_file", counting)
    return seen


def damage(root, sid):
    """Change one token id of a shard: same size, same header, still ends with EOS."""
    path = root / f"{sid}.bin"
    raw = bytearray(path.read_bytes())
    raw[sh.HEADER_BYTES] ^= 1
    path.write_bytes(raw)


def test_threads_give_the_same_shards_and_really_run_side_by_side(corpus, monkeypatch):
    seen = count_hashes(monkeypatch, delay=0.05)
    plain = read(corpus.root)
    assert seen["most"] == 1 and len(seen["bins"]) == TRAIN_SHARDS
    threaded = read(corpus.root, threads=4)
    assert 2 <= seen["most"] <= 4 and len(seen["bins"]) == 2 * TRAIN_SHARDS
    assert threaded == plain and [s.manifest for s in threaded] == [s.manifest for s in plain]
    assert sh.catalog_sha256(threaded) == sh.catalog_sha256(plain)


def test_the_setting_changes_no_batch_and_not_the_config_sha(corpus):
    loaders = []
    for extra in ({}, {"verify_threads": 1}, {"verify_threads": 5}, {"verify_threads": "auto"}):
        cfg = corpus.config()
        cfg["shards"]["verify"] = "full"
        cfg["runtime"].update(extra)
        loaders.append(ml.MixtureLoader(cfg))
    first = [loaders[0].next() for _ in range(3)]
    for other in loaders[1:]:
        assert other.config_sha256 == loaders[0].config_sha256 and other.manifest == loaders[0].manifest
        assert all(torch.equal(a, other.next()) for a in first)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4", "all", None])
def test_a_bad_setting_is_refused(corpus, bad):
    cfg = corpus.config()
    cfg["runtime"]["verify_threads"] = bad
    with pytest.raises(ValueError, match="runtime.verify_threads"):
        ml.MixtureLoader(cfg)


def test_auto_is_this_ranks_share_of_the_cpus(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(32)), raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    assert mc.verify_thread_count("auto", 1) == 32
    assert mc.verify_thread_count("auto", 4) == 8                  # no torchrun: dp_world
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    assert mc.verify_thread_count("auto", 64) == 4                 # 8 nodes of 8 ranks: this node's ranks count
    assert mc.verify_thread_count("auto", 1) == 4
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "100")
    assert mc.verify_thread_count("auto", 1) == 1
    assert mc.verify_thread_count(7, 8) == 7


@pytest.mark.parametrize("with_cache", [False, pytest.param(True, marks=posix_only)])
def test_a_damaged_shard_is_refused_with_the_same_error(corpus, tmp_path, with_cache):
    damage(corpus.root, "en-web-train-000001")
    damage(corpus.root, "sci-pdf-train-000000")
    errors = []
    for threads in (1, 2, 8):
        cache = tmp_path / f"cache-{threads}" if with_cache else None
        with pytest.raises(ValueError, match="sha256 differs from payload_sha256") as e:
            read(corpus.root, cache, threads)
        errors.append(str(e.value))
        if with_cache:
            marked = [p.name for p in (cache / "verified").iterdir()]
            assert marked and not any(n.startswith(("en-web-train-000001", "sci-pdf")) for n in marked)
    assert "en-web-train-000001" in errors[0] and len(set(errors)) == 1       # the first one in order, always


def test_a_failure_stops_the_shards_not_started_yet():
    ran = []

    def fn(i):
        ran.append(i)
        if i == 3:
            raise ValueError("item 3")
        time.sleep(0.02)
        return i

    with pytest.raises(ValueError, match="item 3"):
        sh._each(fn, list(range(200)), 4)
    assert {0, 1, 2, 3} <= set(ran) and len(ran) < 50


@posix_only
def test_threads_start_only_at_the_first_shard_to_hash(corpus, tmp_path, monkeypatch):
    asked, real = [], sh._each
    monkeypatch.setattr(sh, "_each", lambda fn, items, threads: asked.append((len(items), threads)) or real(fn, items, threads))
    cache = tmp_path / "cache"
    want = read(corpus.root, cache, 4)
    assert asked == [(TRAIN_SHARDS, 4), (0, 4)]                              # empty cache: every shard on the threads
    asked.clear()
    seen = count_hashes(monkeypatch)
    assert read(corpus.root, cache, 4) == want and seen["bins"] == []
    assert asked == [(0, 4), (0, 4)]                                         # full cache: nothing left for them
    gone = sorted((cache / "verified").iterdir())[5]
    gone.unlink()
    asked.clear()
    assert read(corpus.root, cache, 4) == want and seen["bins"] == [gone.name.rsplit("-", 1)[0] + ".bin"]
    assert asked == [(TRAIN_SHARDS - 5, 4), (0, 4)]                          # from the first one without its mark
    asked.clear()
    sh.read_shards([corpus.root], P1536_SHA256, EOS_ID, verify="size", dictionary_sha256=DICT_SHA256, threads=4)
    assert asked == [(TRAIN_SHARDS, 1), (0, 1)]                              # nothing to hash


# ---- ranks that start together: real processes ----------------------------------------------------------------------

RANK = """
import sys, time
from pathlib import Path
sys.path[:0] = [{perf!r}]
from dataio.mixture import shards as sh
root, cache, log, ready, go, threads = sys.argv[1:7]
real = sh._sha256_file
def slow(path, *a, **k):
    if Path(path).suffix == ".bin":
        with open(log, "a") as f:
            f.write(Path(path).name + "\\n")
        time.sleep(0.1)
    return real(path, *a, **k)
sh._sha256_file = slow
Path(ready).touch()
while not Path(go).exists():
    time.sleep(0.002)
found = sh.read_shards([root], {tok!r}, {eos}, verify="full", cache=Path(cache) if cache else None, dictionary_sha256={dic!r}, threads=int(threads))
print(sh.catalog_sha256(found))
""".format(perf=str(HERE.parent), tok=P1536_SHA256, eos=EOS_ID, dic=DICT_SHA256)


def start_ranks(tmp_path, root, cache, n, threads):
    """n ranks that start at the same moment; ([exit code, stdout, stderr] per rank, the .bin names hashed)."""
    log, go = tmp_path / "hashed.txt", tmp_path / "go"
    log.touch()
    ranks = [subprocess.Popen([sys.executable, "-c", RANK, str(root), str(cache or ""), str(log), str(tmp_path / f"ready-{r}"), str(go),
                               str(threads)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for r in range(n)]
    try:
        deadline = time.monotonic() + 120
        while not all((tmp_path / f"ready-{r}").exists() for r in range(n)):
            assert time.monotonic() < deadline and all(p.poll() is None for p in ranks), "a rank did not start"
            time.sleep(0.01)
        go.touch()
        out = [(p.communicate(timeout=60), p.returncode) for p in ranks]
    finally:
        for p in ranks:
            p.kill()
    return [(code, o.strip(), e) for (o, e), code in out], log.read_text().split()


@posix_only
@pytest.mark.parametrize("threads", [1, 3])
def test_ranks_on_an_empty_cache_hash_each_payload_once_between_them(corpus, tmp_path, threads):
    out, hashed = start_ranks(tmp_path, corpus.root, tmp_path / "cache", 3, threads)
    assert [code for code, _, _ in out] == [0, 0, 0], out
    assert {o for _, o, _ in out} == {sh.catalog_sha256(read(corpus.root))}
    assert sorted(hashed) == sorted(p.name for p in corpus.root.glob("*-train-*.bin")) and len(hashed) == TRAIN_SHARDS


def test_ranks_without_a_cache_each_check_every_shard(corpus, tmp_path):
    out, hashed = start_ranks(tmp_path, corpus.root, None, 2, 2)
    assert [code for code, _, _ in out] == [0, 0], out
    assert len(hashed) == 2 * TRAIN_SHARDS


@posix_only
def test_every_rank_refuses_a_damaged_shard(corpus, tmp_path):
    damage(corpus.root, "code-go-train-000001")
    out, _ = start_ranks(tmp_path, corpus.root, tmp_path / "cache", 3, 2)
    assert all(code == 1 and "code-go-train-000001.bin sha256 differs from payload_sha256" in e for code, _, e in out), out


@posix_only
def test_a_rank_killed_while_it_checks_does_not_block_the_others(corpus, tmp_path, monkeypatch):
    target = corpus.root / "math-web-train-000000.bin"
    holder = subprocess.Popen([sys.executable, "-c", "import fcntl, sys, time; f = open(sys.argv[1], 'rb'); "
                               "fcntl.flock(f, fcntl.LOCK_EX); print('held', flush=True); time.sleep(600)", str(target)],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        seen, got = count_hashes(monkeypatch), []
        waiting = threading.Thread(target=lambda: got.append(read(corpus.root, tmp_path / "cache", 4)), daemon=True)
        waiting.start()
        waiting.join(1.0)
        assert waiting.is_alive() and target.name not in seen["bins"]         # every other shard is done; this one is waited for
        assert len(seen["bins"]) == TRAIN_SHARDS - 1
        holder.kill()
        waiting.join(30)
        assert not waiting.is_alive() and len(got[0]) == TRAIN_SHARDS
        assert seen["bins"].count(target.name) == 1                           # no marker was left, so it is checked here
    finally:
        holder.kill()
        holder.wait()
        holder.stdout.close()


@posix_only
def test_a_file_system_that_cannot_lock_still_checks_every_shard(corpus, tmp_path, monkeypatch):
    def refuse(f, how):
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(sh.fcntl, "flock", refuse)
    seen = count_hashes(monkeypatch)
    assert len(read(corpus.root, tmp_path / "cache", 2)) == TRAIN_SHARDS and len(seen["bins"]) == TRAIN_SHARDS
    read(corpus.root, tmp_path / "cache", 2)
    assert len(seen["bins"]) == TRAIN_SHARDS                                  # the markers still work
