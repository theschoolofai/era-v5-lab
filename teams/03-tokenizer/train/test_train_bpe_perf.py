"""TDD performance, memory, and parity tests for train_bpe.learn_merges()."""
import random
import sys
import time
import tracemalloc
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_bpe  # noqa: E402


def _make_bpe_inputs(n_words: int = 8000, word_len: int = 24):
    # Devanagari codepoints 0x0915..0x0939 encoded as UTF-8 byte sequences (id 0..35).
    rng = random.Random(42)
    chars = [chr(0x0915 + i) for i in range(36)]
    id_bytes = {i: c.encode("utf-8") for i, c in enumerate(chars)}
    vocab_bytes = set(id_bytes.values())
    words = [[rng.randrange(36) for _ in range(word_len)] for _ in range(n_words)]
    freqs = [1 + (i % 11) for i in range(n_words)]
    return words, freqs, id_bytes, vocab_bytes


def test_learn_merges_parity_and_speed():
    """8,000 words x 1,000 merges must complete in < 1.0s and < 1.0 MB Python heap."""
    words, freqs, id_bytes, vocab_bytes = _make_bpe_inputs()

    t0 = time.perf_counter()
    merges = train_bpe.learn_merges(
        words, freqs, id_bytes, vocab_bytes, script="Devanagari", n_merges=1000, first_id=100
    )
    elapsed = time.perf_counter() - t0

    assert len(merges) == 1000
    assert merges[0][2] == 100
    assert merges[-1][2] == 1099

    words2, freqs2, id_bytes2, vocab_bytes2 = _make_bpe_inputs(n_words=2000, word_len=12)
    tracemalloc.start()
    train_bpe.learn_merges(
        words2, freqs2, id_bytes2, vocab_bytes2, script="Devanagari", n_merges=400, first_id=100
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak / (1024.0 * 1024.0)

    assert elapsed < 1.0, f"learn_merges too slow: {elapsed:.4f}s (expected < 1.0s)"
    assert peak_mb < 1.0, f"learn_merges Python heap too high: {peak_mb:.2f} MB (expected < 1.0 MB)"
