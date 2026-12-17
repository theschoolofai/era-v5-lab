"""Performance, memory, parity, and fallback tests for train_bpe.learn_merges()."""
import random
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_bpe


def _make_bpe_inputs(n_words: int = 8000, word_len: int = 24):
    # Devanagari codepoints 0x0915..0x0939 encoded as UTF-8 byte sequences (id 0..35).
    rng = random.Random(42)
    chars = [chr(0x0915 + i) for i in range(36)]
    id_bytes = {i: c.encode("utf-8") for i, c in enumerate(chars)}
    vocab_bytes = set(id_bytes.values())
    words = [[rng.randrange(36) for _ in range(word_len)] for _ in range(n_words)]
    freqs = [1 + (i % 11) for i in range(n_words)]
    return words, freqs, id_bytes, vocab_bytes


def _run_python_and_rust(monkeypatch, words, freqs, id_bytes, vocab_bytes, **kwargs):
    """Run learn_merges with Rust and pure-Python backends on independent copies."""
    rs_words = [w[:] for w in words]
    rs_id_bytes = dict(id_bytes)
    rs_vocab = set(vocab_bytes)
    rs_merges = train_bpe.learn_merges(
        rs_words, freqs[:], rs_id_bytes, rs_vocab, **kwargs
    )

    py_words = [w[:] for w in words]
    py_id_bytes = dict(id_bytes)
    py_vocab = set(vocab_bytes)
    monkeypatch.setattr(train_bpe, "_learn_merges_rs", None)
    py_merges = train_bpe.learn_merges(
        py_words, freqs[:], py_id_bytes, py_vocab, **kwargs
    )
    return (rs_merges, rs_id_bytes, rs_vocab), (py_merges, py_id_bytes, py_vocab)


@pytest.mark.skipif(
    train_bpe._learn_merges_rs is None,
    reason="train_bpe_rs extension not installed",
)
def test_learn_merges_parity_and_speed(monkeypatch):
    """8,000 words x 1,000 merges must complete in < 1.0s and < 1.0 MB Python heap and match Python."""
    words, freqs, id_bytes, vocab_bytes = _make_bpe_inputs()

    t0 = time.perf_counter()
    merges = train_bpe.learn_merges(
        [w[:] for w in words],
        freqs[:],
        dict(id_bytes),
        set(vocab_bytes),
        script="Devanagari",
        n_merges=1000,
        first_id=100,
    )
    elapsed = time.perf_counter() - t0

    assert len(merges) == 1000
    assert merges[0][2] == 100
    assert merges[-1][2] == 1099

    words2, freqs2, id_bytes2, vocab_bytes2 = _make_bpe_inputs(n_words=2000, word_len=12)
    tracemalloc.start()
    rs_merges_2 = train_bpe.learn_merges(
        [w[:] for w in words2],
        freqs2[:],
        dict(id_bytes2),
        set(vocab_bytes2),
        script="Devanagari",
        n_merges=400,
        first_id=100,
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak / (1024.0 * 1024.0)

    assert elapsed < 1.0, f"learn_merges too slow: {elapsed:.4f}s (expected < 1.0s)"
    assert peak_mb < 1.0, f"learn_merges Python heap too high: {peak_mb:.2f} MB (expected < 1.0 MB)"

    monkeypatch.setattr(train_bpe, "_learn_merges_rs", None)
    py_merges_2 = train_bpe.learn_merges(
        [w[:] for w in words2],
        freqs2[:],
        dict(id_bytes2),
        set(vocab_bytes2),
        script="Devanagari",
        n_merges=400,
        first_id=100,
    )
    assert rs_merges_2 == py_merges_2


@pytest.mark.skipif(
    train_bpe._learn_merges_rs is None,
    reason="train_bpe_rs extension not installed",
)
@pytest.mark.parametrize(
    "case_name",
    ["devanagari", "tamil", "latin", "mixed_extra_ids", "max_bytes_cap", "partial_utf8"],
)
def test_learn_merges_rust_python_parity_cases(monkeypatch, case_name):
    """Rust and pure-Python learn_merges must produce identical merges, id_bytes, and vocab_bytes."""
    if case_name == "devanagari":
        words, freqs, id_bytes, vocab_bytes = _make_bpe_inputs(n_words=200, word_len=10)
        kwargs = {"script": "Devanagari", "n_merges": 30, "first_id": 100}
    elif case_name == "tamil":
        rng = random.Random(7)
        chars = [chr(0x0B95 + i) for i in range(16)]
        id_bytes = {i: c.encode("utf-8") for i, c in enumerate(chars)}
        vocab_bytes = set(id_bytes.values())
        words = [[rng.randrange(16) for _ in range(10)] for _ in range(120)]
        freqs = [1 + (i % 5) for i in range(120)]
        kwargs = {"script": "Tamil", "n_merges": 20, "first_id": 200}
    elif case_name == "latin":
        rng = random.Random(11)
        chars = [chr(ord("a") + i) for i in range(12)]
        id_bytes = {i: c.encode("utf-8") for i, c in enumerate(chars)}
        vocab_bytes = set(id_bytes.values())
        words = [[rng.randrange(12) for _ in range(10)] for _ in range(100)]
        freqs = [1 + (i % 4) for i in range(100)]
        kwargs = {"script": "Latin", "n_merges": 15, "first_id": 300}
    elif case_name == "mixed_extra_ids":
        # Tokens 0..3 Devanagari, 4..5 Latin -> cross-script merges must be skipped.
        id_bytes = {
            0: "क".encode(),
            1: "ख".encode(),
            2: "ग".encode(),
            3: "घ".encode(),
            4: b"a",
            5: b"b",
        }
        vocab_bytes = set(id_bytes.values())
        words = [
            [0, 4, 0, 4, 0, 1, 2, 3],
            [0, 1, 2, 3, 0, 1],
            [2, 3, 0, 1],
        ]
        freqs = [10, 5, 3]
        kwargs = {"script": "Devanagari", "n_merges": 5, "first_id": 500, "extra_ids": (10, 11)}
    elif case_name == "max_bytes_cap":
        # Two 17-byte Devanagari-free ASCII-symbol tokens would exceed MAX_BYTES=32 if merged.
        id_bytes = {
            0: b"1" * 17,
            1: b"2" * 17,
            2: "क".encode(),
            3: "ख".encode(),
            4: "ग".encode(),
        }
        vocab_bytes = set(id_bytes.values())
        words = [[0, 1, 0, 1, 2, 3, 4], [2, 3, 4, 2, 3]]
        freqs = [10, 4]
        kwargs = {"script": "Devanagari", "n_merges": 3, "first_id": 600}
    elif case_name == "partial_utf8":
        # Split UTF-8 bytes of Devanagari 'क' (0xE0 0xA4 0x95) and 'ख' (0xE0 0xA4 0x96).
        id_bytes = {
            0: b"\xe0\xa4",
            1: b"\x95",
            2: b"\x96",
            3: b"\xe0\xa4\x97",  # 'ग'
        }
        vocab_bytes = set(id_bytes.values())
        words = [[0, 1, 0, 2, 3], [0, 1, 3, 0, 2]]
        freqs = [6, 4]
        kwargs = {"script": "Devanagari", "n_merges": 3, "first_id": 700}
    else:
        raise AssertionError(f"Unknown case: {case_name}")

    rs_res, py_res = _run_python_and_rust(
        monkeypatch, words, freqs, id_bytes, vocab_bytes, **kwargs
    )
    assert rs_res == py_res


def test_python_fallback_when_rs_missing(monkeypatch):
    """Pure-Python learn_merges works cleanly when _learn_merges_rs is None."""
    monkeypatch.setattr(train_bpe, "_learn_merges_rs", None)
    words, freqs, id_bytes, vocab_bytes = _make_bpe_inputs(n_words=60, word_len=8)
    merges = train_bpe.learn_merges(
        words, freqs, id_bytes, vocab_bytes, script="Devanagari", n_merges=10, first_id=100
    )
    assert len(merges) == 10
    assert merges[0][2] == 100
    assert merges[-1][2] == 109
    assert 109 in id_bytes
    assert id_bytes[109] in vocab_bytes


def test_namespace_package_does_not_break_fallback():
    """Running from train/ without an installed train_bpe_rs wheel must fall back to Python,
    not treat the local train_bpe_rs/ directory as a valid extension module."""
    script = (
        "import sys\n"
        f"sys.path = [{str(HERE)!r}] + [p for p in sys.path if 'site-packages' not in p]\n"
        "import train_bpe_rs as ns\n"
        "assert getattr(ns, '__file__', None) is None, f'Expected namespace pkg, got {ns}'\n"
        "sys.modules.pop('train_bpe_rs', None)\n"
        "import train_bpe\n"
        "assert train_bpe._learn_merges_rs is None\n"
        "id_bytes = {0: 'क'.encode('utf-8'), 1: 'ख'.encode('utf-8'), 2: 'ग'.encode('utf-8')}\n"
        "vocab_bytes = set(id_bytes.values())\n"
        "merges = train_bpe.learn_merges([[0, 1, 2], [0, 1]], [3, 2], id_bytes, vocab_bytes, 'Devanagari', 2, 10)\n"
        "assert len(merges) == 2 and merges[0][2] == 10 and merges[1][2] == 11\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(HERE),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
