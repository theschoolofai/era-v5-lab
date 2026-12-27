"""Parity, edge-case, fallback, and performance tests for romanised_rs."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
WASTE = HERE.parent / "waste"
for p in (HERE, WASTE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cap_shards
import count_sidecar_v1
import doc_detector

TH = {
    "codemix_min_share": 0.10,
    "codemix_min_latin_words": 5,
    "english_heavy_min_share": 0.5,
    "english_min_function_share": 0.05,
    "function_words": {"and", "of", "with", "that", "was", "from", "the", "is", "in"},
}

SAMPLES = [
    "",
    "   \n\n  ",
    "यह एक छोटा वाक्य है और इसमें कुछ शब्द हैं।",
    "aap kaise ho? sab theek hai. kya haal hai bhai!",
    "यह वाक्य है। aap kaise ho sab theek hai! Visit https://example.com/aap/kaise @user #theek user" + "@mail.com",
    "EMI ANI AAP NASA ISRO AI. aap kaise ho? www.test.org/hai",
    "Sanskrit IAST: namaskāraḥ śrīkṛṣṇaḥ dharmakṣetre kurukṣetre.",
    "Mixed తెలుగు தமிழ் বাংলা മലയാളം ಕನ್ನಡ ગુજરાતી ଓଡ଼ିଆ गुरुमुखी with some English words and that was from Delhi.",
    "lorem ipsum dolor sit amet consectetur adipiscing elit sed eiusmod tempor incididunt labore",
    "yojana yojana yojana",  # repeated single Indic word -> not romanised (distinct < 2)
    "aap\nkya\nhai\n\nयह एक वाक्य है।",
]


def test_decide_parity(monkeypatch):
    for text in SAMPLES:
        rs = doc_detector.decide(text)
        monkeypatch.setenv("ROMANISED_NO_RUST", "1")
        py = doc_detector.decide(text)
        monkeypatch.delenv("ROMANISED_NO_RUST")
        assert rs == py, f"decide mismatch for {text!r}"


def test_count_doc_and_segment_tokens_parity(monkeypatch):
    for text in SAMPLES:
        lens = np.array([len(c.encode("utf-8")) for c in text], dtype=np.int64)
        rs_doc = cap_shards.count_doc(text, lens, TH)
        rs_seg = cap_shards.segment_tokens(text, lens)
        rs_none = cap_shards.count_doc(text, None, TH)

        monkeypatch.setenv("ROMANISED_NO_RUST", "1")
        py_doc = cap_shards.count_doc(text, lens, TH)
        py_seg = cap_shards.segment_tokens(text, lens)
        py_none = cap_shards.count_doc(text, None, TH)
        monkeypatch.delenv("ROMANISED_NO_RUST")

        assert rs_doc == py_doc, f"count_doc mismatch for {text!r}"
        assert rs_seg == py_seg, f"segment_tokens mismatch for {text!r}"
        assert rs_none == py_none, f"count_doc(None) mismatch for {text!r}"


def test_letter_columns_parity(monkeypatch):
    cache = {}
    for text in SAMPLES:
        rs = count_sidecar_v1.letter_columns(text, cache)
        monkeypatch.setenv("ROMANISED_NO_RUST", "1")
        py = count_sidecar_v1.letter_columns(text, cache)
        monkeypatch.delenv("ROMANISED_NO_RUST")
        assert rs == py, f"letter_columns mismatch for {text!r}"


@pytest.mark.skipif(cap_shards._rs is None, reason="romanised_rs not built")
def test_ffi_validation_rejects_negative_lengths():
    with pytest.raises(ValueError, match="non-negative"):
        cap_shards.segment_tokens("aap kaise ho", [-1, 3])
    with pytest.raises(ValueError, match="non-negative"):
        cap_shards.count_doc("aap kaise ho", [-1, 3], TH)


def test_namespace_package_falls_back_to_python(tmp_path):
    ns_dir = tmp_path / "romanised_rs"
    ns_dir.mkdir()
    (ns_dir / "__init__.py").write_text("", encoding="utf-8")
    script = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r}); "
        f"sys.path.insert(0, {str(HERE)!r}); "
        f"sys.path.insert(0, {str(WASTE)!r}); "
        "import cap_shards, doc_detector, count_sidecar_v1; "
        "assert doc_detector._rs is None and cap_shards._rs is None and count_sidecar_v1._rs is None; "
        "assert doc_detector.decide('aap kaise ho? sab theek hai.')['romanised'] is True; "
        "assert count_sidecar_v1.letter_columns('abc', {})['latin_letters'] == 3"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(cap_shards._rs is None, reason="romanised_rs not built")
def test_benchmark_speedup(monkeypatch):
    doc = (
        "यह एक छोटा वाक्य है। aap kaise ho? sab theek hai. "
        "Visit https://example.com/path and mail test" + "@example.com #tag @user. "
        "The minister said that the meeting was useful.\n"
    ) * 40
    lens = np.array([len(c.encode("utf-8")) for c in doc], dtype=np.int64)
    docs = [doc] * 20

    t0 = time.perf_counter()
    for d in docs:
        cap_shards.count_doc(d, lens, TH)
        count_sidecar_v1.letter_columns(d, {})
    t_rs = time.perf_counter() - t0

    monkeypatch.setenv("ROMANISED_NO_RUST", "1")
    cache = {}
    t1 = time.perf_counter()
    for d in docs:
        cap_shards.count_doc(d, lens, TH)
        count_sidecar_v1.letter_columns(d, cache)
    t_py = time.perf_counter() - t1

    print(f"\nromanised_rs benchmark: Rust={t_rs:.4f}s Python={t_py:.4f}s speedup={t_py/t_rs:.1f}x")
