"""check_segmentation() batch path: same counts as one by one, one batch call per tokenizer (no wall-clock limits)."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tokenizer_units as tu
from test_tokenizer_units import SHORT, WORDS, toy


class _CountingTokenizer:
    """Wraps a tokenizer and counts encode_batch() and encode() calls; everything else passes through."""

    def __init__(self, tok):
        self._tok = tok
        self.batch_calls = 0
        self.single_calls = 0

    def encode_batch(self, *args, **kwargs):
        self.batch_calls += 1
        return self._tok.encode_batch(*args, **kwargs)

    def encode(self, *args, **kwargs):
        self.single_calls += 1
        return self._tok.encode(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._tok, name)


def _docs_and_rows(n=1000):
    """Documents of five lengths, one cut each, so the pieces have different token counts."""
    docs, rows = [], []
    for i in range(n):
        text = "alpha beta gamma delta " * (1 + i % 5)
        docs.append({"id": f"d{i}", "text": text})
        rows.append({
            "id": f"d{i}",
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "offsets": [len(text) // 2],
        })
    return docs, rows


def test_check_segmentation_batch_counts_match_single_counts(tmp_path):
    """The batch path finds the same failures and warnings as counting each piece with ntokens(), and encodes
    all pieces with one encode_batch() call per tokenizer (no encode() call per piece)."""
    docs, rows = _docs_and_rows()
    budget, window = 6, 10  # WORDS counts 3..11 and SHORT counts 5..21: some pieces pass, some warn, some fail
    header = {
        "kind": tu.SEGMENTATION_KIND,
        "budget": budget,
        "window": window,
        "cuts_sha256": tu.cuts_sha256(rows),
    }
    seg = tmp_path / "seg.jsonl"
    seg.write_text(
        "\n".join([json.dumps(header)] + [json.dumps(r) for r in rows]),
        encoding="utf-8",
    )
    plain = {"words": WORDS, "short": SHORT}
    counting = {label: _CountingTokenizer(tok) for label, tok in plain.items()}

    _, failures, warnings = tu.check_segmentation(seg, docs, counting)

    expected_failures, expected_warnings = [], []
    for doc, row in zip(docs, rows):
        for i, piece in enumerate(tu.pieces_at(doc["text"], row["offsets"])):
            for label, tok in plain.items():
                n = tu.ntokens(tok, piece)
                if n > window:
                    expected_failures.append((doc["id"], i, label, n))
                elif n > budget:
                    expected_warnings.append((doc["id"], i, label, n))
    assert expected_failures and expected_warnings
    assert failures == expected_failures
    assert warnings == expected_warnings
    assert {label: (t.batch_calls, t.single_calls) for label, t in counting.items()} == {
        "words": (1, 0),
        "short": (1, 0),
    }


def test_batch_ntokens_matches_ntokens_for_each_piece():
    """_batch_ntokens() gives every piece the same count as ntokens()."""
    docs, rows = _docs_and_rows()
    pieces = [p for doc, row in zip(docs, rows) for p in tu.pieces_at(doc["text"], row["offsets"])]
    for tok in (WORDS, SHORT):
        assert tu._batch_ntokens(tok, pieces) == [tu.ntokens(tok, p) for p in pieces]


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
