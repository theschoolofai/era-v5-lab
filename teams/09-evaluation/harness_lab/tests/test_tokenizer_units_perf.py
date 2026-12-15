"""TDD performance tests for tokenizer_units.check_segmentation()."""
import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tokenizer_units as tu
from test_tokenizer_units import SHORT, WORDS, toy


def test_check_segmentation_scales_linearly_with_docs(tmp_path):
    """Checking 6,000 docs (12,000 pieces x 2 tokenizers) must complete in < 0.65s on CPU."""
    n = 6000
    text = "alpha beta gamma delta epsilon zeta eta theta " * 4
    text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    mid = len(text) // 2
    docs = [{"id": f"d{i}", "text": text} for i in range(n)]
    rows = [{"id": f"d{i}", "text_sha256": text_sha, "offsets": [mid]} for i in range(n)]
    header = {
        "kind": tu.SEGMENTATION_KIND,
        "budget": 100,
        "window": 120,
        "cuts_sha256": tu.cuts_sha256(rows),
    }
    seg = tmp_path / "seg.jsonl"
    seg.write_text(
        "\n".join([json.dumps(header)] + [json.dumps(r) for r in rows]),
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    _, failures, warnings = tu.check_segmentation(seg, docs, {"words": WORDS, "short": SHORT})
    elapsed = time.perf_counter() - t0

    assert failures == []
    assert warnings == []
    assert elapsed < 0.65, f"check_segmentation() too slow: {elapsed:.4f}s (expected < 0.65s)"


def _padded_words(length=None):
    tok = toy(r" ?\S+")
    tok.add_special_tokens(["[PAD]"])
    tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]", length=length)
    return tok


def test_check_segmentation_with_dynamic_padding_preserves_unpadded_counts(tmp_path):
    """Dynamic padding in tokenizer.json must not inflate shorter pieces in check_segmentation()."""
    tok = _padded_words()
    saved_padding = dict(tok.padding)
    docs = [{"id": "d1", "text": "a"}, {"id": "d2", "text": "a b c d"}]
    rows = [
        {"id": d["id"], "text_sha256": hashlib.sha256(d["text"].encode("utf-8")).hexdigest(), "offsets": []}
        for d in docs
    ]
    header = {
        "kind": tu.SEGMENTATION_KIND,
        "window": 3,
        "budget": 3,
        "cuts_sha256": tu.cuts_sha256(rows),
    }
    seg = tmp_path / "seg.jsonl"
    seg.write_text("\n".join([json.dumps(r) for r in [header, *rows]]), encoding="utf-8")

    _, failures, warnings = tu.check_segmentation(seg, docs, {"P": tok})
    assert failures == [("d2", 0, "P", 4)]
    assert warnings == []
    assert tok.padding == saved_padding


def test_measure_with_dynamic_padding_preserves_fitted_and_fixed_counts():
    """Dynamic padding must not inflate fitted_tokens or fixed_max_piece_tokens in measure()."""
    tok = _padded_words()
    saved_padding = dict(tok.padding)
    text = "alpha beta gamma delta epsilon"  # 3 + 2 = 5 tokens across two fitted pieces at budget=3
    rows_padded, _ = tu.measure([text], ["s"], {"P": tok}, window=3, limit=24, budget=3)
    rows_plain, _ = tu.measure([text], ["s"], {"P": WORDS}, window=3, limit=24, budget=3)

    assert rows_padded[("s", "P")]["fitted_tokens"] == 5
    assert rows_padded[("s", "P")] == rows_plain[("s", "P")]
    assert tok.padding == saved_padding


def test_batch_ntokens_with_fixed_padding_matches_individual_ntokens():
    """Fixed-length padding preserves individual ntokens() behavior."""
    tok = _padded_words(length=6)
    texts = ["a", "a b c d"]
    assert tu._batch_ntokens(tok, texts) == [tu.ntokens(tok, t) for t in texts]
