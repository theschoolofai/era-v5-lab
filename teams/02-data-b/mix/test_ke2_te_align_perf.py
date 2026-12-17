"""Parity, edge-case, fallback, and performance tests for ke2_te_align / te_align_rs."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ke2_te_align as te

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
]


def test_tskel_parity(monkeypatch):
    for w in TELUGU_WORDS:
        for rm in (0, 1):
            rs = te.tskel(w, rm)
            monkeypatch.setenv("TE_ALIGN_NO_RUST", "1")
            py = te.tskel(w, rm)
            monkeypatch.delenv("TE_ALIGN_NO_RUST")
            assert rs == py, f"tskel({w!r}, {rm}) mismatch: {rs!r} vs {py!r}"


def test_lskel_all_128_modes_parity(monkeypatch):
    for w in LATIN_WORDS:
        for mode in range(128):
            rs = te.lskel(w, mode)
            monkeypatch.setenv("TE_ALIGN_NO_RUST", "1")
            py = te.lskel(w, mode)
            monkeypatch.delenv("TE_ALIGN_NO_RUST")
            assert rs == py, f"lskel({w!r}, {mode}) mismatch: {rs!r} vs {py!r}"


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
    ]
    for d, l in pairs:
        rs = te.tsim(d, l)
        monkeypatch.setenv("TE_ALIGN_NO_RUST", "1")
        py = te.tsim(d, l)
        monkeypatch.delenv("TE_ALIGN_NO_RUST")
        assert rs == pytest.approx(py, abs=1e-12), f"tsim({d!r}, {l!r}) mismatch: {rs} vs {py}"


def test_aligned_and_batch_parity(monkeypatch):
    rs_single = [te.aligned(a, b) for a, b in NAME_PAIRS]
    rs_batch = te.aligned_batch(NAME_PAIRS)
    monkeypatch.setenv("TE_ALIGN_NO_RUST", "1")
    py_single = [te.aligned(a, b) for a, b in NAME_PAIRS]
    monkeypatch.delenv("TE_ALIGN_NO_RUST")

    assert rs_single == py_single
    assert rs_batch == py_single
    # Sanity check expected True/False
    assert py_single[0] is True
    assert py_single[7] is False


@pytest.mark.skipif(te._rs is None, reason="te_align_rs not built")
def test_ffi_validation_rejects_non_finite_threshold():
    with pytest.raises(ValueError, match="finite"):
        te.aligned("కృష్ణ", "Krishna", th=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        te.aligned_batch([("కృష్ణ", "Krishna")], th=float("inf"))


def test_namespace_package_falls_back_to_python(tmp_path):
    ns_dir = tmp_path / "te_align_rs"
    ns_dir.mkdir()
    (ns_dir / "__init__.py").write_text("", encoding="utf-8")
    script = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r}); "
        f"sys.path.insert(0, {str(HERE)!r}); "
        "import ke2_te_align as te; "
        "assert te._rs is None; "
        "assert te.aligned('కృష్ణ రావు', 'Krishna Rao') is True"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(te._rs is None, reason="te_align_rs not built")
def test_benchmark_speedup(monkeypatch):
    batch = NAME_PAIRS * 5
    t0 = time.perf_counter()
    rs_res = te.aligned_batch(batch)
    t_rs = time.perf_counter() - t0

    monkeypatch.setenv("TE_ALIGN_NO_RUST", "1")
    t1 = time.perf_counter()
    py_res = [te.aligned(a, b) for a, b in batch]
    t_py = time.perf_counter() - t1

    assert rs_res == py_res
    print(f"\nte_align_rs benchmark ({len(batch)} pairs): Rust={t_rs:.4f}s Python={t_py:.4f}s speedup={t_py/t_rs:.1f}x")
