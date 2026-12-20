"""Parity, edge-case, fallback, and performance tests for ke2_te_align / te_align_rs."""

from __future__ import annotations

import subprocess
import sys
import time
import unicodedata as ud
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ke2_te_align as te


def _has_te_align_rs() -> bool:
    try:
        import te_align_rs  # noqa: F401
        return True
    except ImportError:
        return False


HAS_RUST = _has_te_align_rs()

TELUGU_WORDS = [
    "కృష్ణ",
    "రావు",
    "వెంకటేశ్వర",
    "నరసింహ",
    "పురం",
    "పాలెం",
    "లక్ష్మీ",
    "సుబ్రహ్మణ్య",
    "హైదరాబాద్",
    "విజయవాడ",
    "ఎమ్మెస్",
    "జ్ఞాన",
    "చంద్రశేఖర్",
    "హఫీజ్",
    "డబ్ల్యూ",
    "అళగం",
    # ZWJ / ZWNJ and NFD-decomposable Telugu strings
    "ఇన్‌స్టిట్యూట్",
    "ఎయిర్‌పోర్ట్",
    "రాం‍పురం",
    "రాం‌పురం",
    "శ్రీ‍రామ్",
    ud.normalize("NFD", "వెంకటేశ్వర"),
    ud.normalize("NFD", "కోటేశ్వరరావు"),
]

LATIN_WORDS = [
    "Krishna",
    "Rao",
    "Venkateswara",
    "Narasimha",
    "Puram",
    "Palem",
    "Lakshmi",
    "Subrahmanya",
    "Hyderabad",
    "Vijayawada",
    "MS",
    "Gnana",
    "Chandrasekhar",
    "Hafeez",
    "W",
    "Azhagam",
    "Museum",
    "Babaji",
    "George",
    "Dnyanesh",
    "Xavior",
    "Check",
    # NFKD-changed and non-ASCII alphabetic Latin strings
    "Café",
    "Schröder",
    "Nāgārjuna",
    "Rāmāyaṇa",
    "Sītā",
    "Vēṅkaṭēśvara",
    "ﬁancé",
    "Straße",
    "Søren",
    "Łódź",
    "Ångström",
    "Æon",
    "Air\u200cport",
    "Sri\u200dram",
]

NAME_PAIRS = [
    ("కృష్ణ రావు", "Krishna Rao"),
    ("వెంకటేశ్వర రావు", "Venkateswara Rao"),
    ("ఎమ్మెస్ సుబ్బలక్ష్మి", "M S Subbulakshmi"),
    ("ఎమ్మెస్ సుబ్బలక్ష్మి", "MS Subbulakshmi"),
    ("ఏపీజే అబ్దుల్ కలాం", "APJ Abdul Kalam"),
    ("పి వి నరసింహారావు", "P V Narasimha Rao"),
    ("రామకృష్ణ పురం", "Ramakrishna Puram"),
    ("విజయవాడ", "Hyderabad"),
    ("హఫీజ్ ఖాన్", "Hafeez Khan"),
    ("జ్ఞాన ప్రకాశ్", "Gnana Prakash"),
    ("చంద్రశేఖర్", "Chandra Sekhar"),
    ("అళగం పెరుమాళ్", "Azhagam Perumal"),
    ("శ్రీనివాస్", "Srinivas"),
    ("శ్రీనివాస్", "John Smith"),
    ("", "Krishna"),
    ("కృష్ణ", ""),
    ("బాలాజీ", "Valaji"),
    ("మ్యూజియం రోడ్", "Museum Road"),
    # Real-world ZWJ/ZWNJ and NFKD/NFD cases
    ("ఇన్‌స్టిట్యూట్", "Institute"),
    ("ఎయిర్‌పోర్ట్", "Airport"),
    ("నాగార్జున", "Nāgārjuna"),
    ("రామాయణ", "Rāmāyaṇa"),
    (ud.normalize("NFD", "వెంకటేశ్వర రావు"), "Vēṅkaṭēśvara Rao"),
    ("శ్రీ‍రామ్", "Sri\u200dram"),
]


def test_default_is_pure_python(monkeypatch):
    monkeypatch.delenv("TE_ALIGN_USE_RUST", raising=False)
    assert te._rust_module() is None
    assert te.aligned("కృష్ణ రావు", "Krishna Rao") is True


def test_opt_in_missing_rust_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("TE_ALIGN_USE_RUST", "1")
    monkeypatch.setitem(sys.modules, "te_align_rs", None)
    with pytest.raises(ImportError):
        te._rust_module()
    with pytest.raises(ImportError):
        te.aligned("కృష్ణ రావు", "Krishna Rao")

    ns_dir = tmp_path / "te_align_rs"
    ns_dir.mkdir()
    (ns_dir / "__init__.py").write_text("", encoding="utf-8")
    script = (
        f"import os, sys; sys.path.insert(0, {str(tmp_path)!r}); "
        f"sys.path.insert(0, {str(HERE)!r}); "
        "os.environ['TE_ALIGN_USE_RUST'] = '1'; "
        "import ke2_te_align as te; "
        "te.aligned('కృష్ణ రావు', 'Krishna Rao')"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    assert "ImportError" in proc.stderr


def test_no_opt_in_ignores_broken_namespace_package(tmp_path):
    ns_dir = tmp_path / "te_align_rs"
    ns_dir.mkdir()
    (ns_dir / "__init__.py").write_text("", encoding="utf-8")
    script = (
        f"import os, sys; sys.path.insert(0, {str(tmp_path)!r}); "
        f"sys.path.insert(0, {str(HERE)!r}); "
        "os.environ.pop('TE_ALIGN_USE_RUST', None); "
        "import ke2_te_align as te; "
        "assert te._rust_module() is None; "
        "assert te.aligned('కృష్ణ రావు', 'Krishna Rao') is True"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(not HAS_RUST, reason="te_align_rs not built")
@pytest.mark.parametrize("val", ["1", "true", "YES"])
def test_opt_in_env_values(monkeypatch, val):
    monkeypatch.setenv("TE_ALIGN_USE_RUST", val)
    assert te._rust_module() is not None


@pytest.mark.skipif(not HAS_RUST, reason="te_align_rs not built")
def test_tskel_parity(monkeypatch):
    for w in TELUGU_WORDS:
        for rm in (0, 1):
            monkeypatch.setenv("TE_ALIGN_USE_RUST", "1")
            rs = te.tskel(w, rm)
            monkeypatch.delenv("TE_ALIGN_USE_RUST")
            py = te.tskel(w, rm)
            assert rs == py, f"tskel({w!r}, {rm}) mismatch: {rs!r} vs {py!r}"


@pytest.mark.skipif(not HAS_RUST, reason="te_align_rs not built")
def test_lskel_all_128_modes_parity(monkeypatch):
    for w in LATIN_WORDS:
        for mode in range(128):
            monkeypatch.setenv("TE_ALIGN_USE_RUST", "1")
            rs = te.lskel(w, mode)
            monkeypatch.delenv("TE_ALIGN_USE_RUST")
            py = te.lskel(w, mode)
            assert rs == py, f"lskel({w!r}, {mode}) mismatch: {rs!r} vs {py!r}"


@pytest.mark.skipif(not HAS_RUST, reason="te_align_rs not built")
def test_tsim_parity(monkeypatch):
    pairs = [
        ("కృష్ణ", "Krishna"),
        ("రావు", "Rao"),
        ("ఎం", "M"),
        ("ఎస్", "S"),
        ("కె", "K"),
        ("విజయవాడ", "Hyderabad"),
        ("హఫీజ్", "Hafeez"),
        ("బాలాజీ", "Valaji"),
        ("ఇన్‌స్టిట్యూట్", "Institute"),
        ("నాగార్జున", "Nāgārjuna"),
        # Long strings (>= 200 chars after skeletonization) to exercise SequenceMatcher autojunk
        ("కటపస" * 60 + "మనలర", "ktps" * 60 + "mnlr"),
        ("కటపస" * 65, "ktps" * 40 + "mnlr" * 25),
        ("కట" * 110, "kt" * 110),
    ]
    for d, l in pairs:
        monkeypatch.setenv("TE_ALIGN_USE_RUST", "1")
        rs = te.tsim(d, l)
        monkeypatch.delenv("TE_ALIGN_USE_RUST")
        py = te.tsim(d, l)
        assert rs == pytest.approx(py, abs=1e-12), f"tsim({d[:20]!r}..., {l[:20]!r}...) mismatch: {rs} vs {py}"


@pytest.mark.skipif(not HAS_RUST, reason="te_align_rs not built")
def test_aligned_and_batch_parity(monkeypatch):
    monkeypatch.setenv("TE_ALIGN_USE_RUST", "1")
    rs_single = [te.aligned(a, b) for a, b in NAME_PAIRS]
    rs_batch = te.aligned_batch(NAME_PAIRS)
    monkeypatch.delenv("TE_ALIGN_USE_RUST")
    py_single = [te.aligned(a, b) for a, b in NAME_PAIRS]
    py_batch = te.aligned_batch(NAME_PAIRS)

    assert rs_single == py_single
    assert rs_batch == py_single
    assert py_batch == py_single
    # Sanity check expected True/False
    assert py_single[0] is True
    assert py_single[7] is False


@pytest.mark.skipif(not HAS_RUST, reason="te_align_rs not built")
def test_ffi_validation_rejects_non_finite_threshold(monkeypatch):
    monkeypatch.setenv("TE_ALIGN_USE_RUST", "1")
    with pytest.raises(ValueError, match="finite"):
        te.aligned("కృష్ణ", "Krishna", th=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        te.aligned_batch([("కృష్ణ", "Krishna")], th=float("inf"))


@pytest.mark.skipif(not HAS_RUST, reason="te_align_rs not built")
def test_benchmark_speedup(monkeypatch):
    batch = NAME_PAIRS * 5
    monkeypatch.setenv("TE_ALIGN_USE_RUST", "1")
    t0 = time.perf_counter()
    rs_res = te.aligned_batch(batch)
    t_rs = time.perf_counter() - t0

    monkeypatch.delenv("TE_ALIGN_USE_RUST")
    t1 = time.perf_counter()
    py_res = [te.aligned(a, b) for a, b in batch]
    t_py = time.perf_counter() - t1

    assert rs_res == py_res
    print(f"\nte_align_rs benchmark ({len(batch)} pairs): Rust={t_rs:.4f}s Python={t_py:.4f}s speedup={t_py/t_rs:.1f}x")
