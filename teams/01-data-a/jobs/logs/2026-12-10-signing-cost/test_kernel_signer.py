"""The compiled signer (sigkernel/, sig_kernel.py, kernel_signer.py) gives byte for byte what main's Python signer gives.

  python3 -B -m pytest teams/01-data-a/jobs/logs/2026-12-10-signing-cost/test_kernel_signer.py -q

Needs cargo to build the kernel (standard library only, builds offline), or SIGKERNEL naming a built binary; skipped
otherwise.
"""
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("pygments")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kernel_signer as ks  # noqa: E402  (puts dedup/ on sys.path)
import part_signature as ps  # noqa: E402
from jaccard_matrix import gram_hashes, shingles  # noqa: E402
from minhash_overlap import hash_params, signature  # noqa: E402
from overlap_rules import CODE_LEXERS, code_shingles  # noqa: E402


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    given = os.environ.get("SIGKERNEL")
    if given:
        return given
    if not shutil.which("cargo"):
        pytest.skip("cargo is not installed and SIGKERNEL is not set")
    target = tmp_path_factory.mktemp("sigkernel-target")
    subprocess.run(["cargo", "build", "--release", "--offline", "--quiet"], cwd=HERE / "sigkernel", check=True,
                   env={**os.environ, "CARGO_TARGET_DIR": str(target)})
    return str(target / "release" / "sigkernel")


WORDS = ["alpha", "beta", "gamma", "delta", "12", "3.5", "नमस्ते", "भारत", "😀", "é", "ß", "中文", "the", "of", "2024"]

CODE = {
    "python": '"""Copyright 2020 x. Licensed MIT."""\nimport os  # c\n\ndef f{i}(a, b):\n    """doc"""\n    return a + b * {i}\n',
    "c": '/* licence */\n#include <stdio.h>\n// c\nint f{i}(int a) {{ return a * {i}; }}\n',
    "go": 'package main\n// c\nfunc F{i}(a int) int {{ return a * {i} }}\n',
    "rust": '/// doc\nfn f{i}<\'a>(a: &\'a str) -> usize {{ a.len() * {i} }} // c\n',
    "java": '/** doc */\nclass C{i} {{ int f() {{ return {i}; }} }}\n',
    "js": '// c\nconst f{i} = (a) => `t${{a}}` + "{i}";\n',
}


def text(rng, pack):
    if pack.startswith("code"):
        body = rng.choice(list(CODE.values()))
        return "".join(body.format(i=j) for j in range(rng.randint(0, 30)))
    return " ".join(rng.choice(WORDS) for _ in range(rng.choice([0, 1, 3, 4, 5, 6, 40, 400])))


def test_the_kernel_hashes_and_signs_exactly_as_python(kernel):
    from sig_kernel import SigKernel
    a, b = hash_params(128, 20261122)
    rng = random.Random(5)
    alphabet = WORDS + ["", "  ", "(", ")"]
    docs = []
    for _ in range(1500):
        key = " ".join(rng.choice(alphabet) for _ in range(rng.choice([0, 1, 4, 5, 6, 30, 300])))
        docs.append(("w", key.replace(" ", "  ") if rng.random() < 0.05 else key))
        docs.append(("c", [rng.choice(alphabet) for _ in range(rng.choice([0, 4, 5, 9, 200]))]))
    k = SigKernel(kernel, a, b, 5)
    try:
        out = k.run(docs)
    finally:
        k.close()
    for (kind, value), (n_words, grams, sig) in zip(docs, out):
        blob, words = shingles(value, 5) if kind == "w" else (gram_hashes(value, 5), 0)
        assert (grams, n_words) == (blob, words)
        assert np.array_equal(sig, signature(np.frombuffer(blob, dtype=np.uint64), a, b))


@pytest.mark.parametrize("pack", sorted(CODE_LEXERS))
def test_code_tokens_are_code_shingles_before_hashing(pack):
    rng = random.Random(3)
    for _ in range(20):
        t = text(rng, pack)
        tokens, lines = ks.code_tokens(t, pack)
        assert (gram_hashes(tokens, 5), lines) == code_shingles(t, pack)


@pytest.mark.parametrize("pack,n", [("en-dclm", 1300), ("code-go", 300), ("code-python", 40), ("math-finemath", 7),
                                    ("en-dclm", 0)])
def test_the_compiled_signer_writes_mains_files(kernel, tmp_path, pack, n):
    rng = random.Random(9)
    docs = [(2 * r + 1, pack, f"id{r}", text(rng, pack), rng.choice(["", "http://u", None])) for r in range(n)]
    files = {}
    for name in ("python", "kernel"):
        if name == "python":
            signer = ps.PartSigner({}, spool_dir=tmp_path / name / "spool")
        else:
            signer = ks.KernelPartSigner({}, spool_dir=tmp_path / name / "spool", binary=kernel, batch=64)
        for d in docs:
            signer.add(*d)
        files[name] = signer.write(tmp_path / name, f"train/{pack}/part-00000.parquet", "train", pack, "0" * 64)["files"]
    assert files["kernel"] == files["python"]


@pytest.mark.parametrize("pack,n", [("code-go", 300), ("code-python", 40), ("code-rust", 60), ("en-dclm", 200)])
def test_the_compiled_signer_with_the_fast_tokeniser_writes_the_fast_python_files(kernel, tmp_path, monkeypatch, pack, n):
    """The fast tokeniser changes the code 5-grams, so the reference is main's PartSigner with code_shingles_fast."""
    import fast_code_tokens as fct
    rng = random.Random(11)
    docs = [(2 * r + 1, pack, f"id{r}", text(rng, pack), None) for r in range(n)]
    files = {}
    for name in ("python_fast", "kernel_fast"):
        if name == "python_fast":
            with monkeypatch.context() as m:
                m.setattr(ps, "code_shingles", fct.code_shingles_fast)
                signer = ps.PartSigner({}, spool_dir=tmp_path / name / "spool")
                for d in docs:
                    signer.add(*d)
        else:
            signer = ks.KernelPartSigner({}, spool_dir=tmp_path / name / "spool", binary=kernel, batch=64,
                                         tokens=fct.code_tokens_fast)
            for d in docs:
                signer.add(*d)
        files[name] = signer.write(tmp_path / name, f"train/{pack}/part-00000.parquet", "train", pack, "0" * 64)["files"]
    assert files["kernel_fast"] == files["python_fast"]


def test_a_signer_without_a_binary_is_refused():
    with pytest.raises(ValueError):
        ks.KernelPartSigner({})


# --- bench_signer_path.py names the backend each mode really uses, and refuses a wrong one (Vijay's review, #2341) -------
import hashlib  # noqa: E402
import json  # noqa: E402
import types  # noqa: E402

import bench_signer_path as bench  # noqa: E402

NO_HOOK = types.SimpleNamespace()                                  # minhash_overlap on main: no native hook
HOOK_OFF = types.SimpleNamespace(_native=lambda: None)              # #2322's hook, no kernel loaded
HOOK_ON = types.SimpleNamespace(_native=lambda: object())           # #2322's hook, a kernel loaded


def lib(tmp_path):
    f = tmp_path / "libminhash_kernel.so"
    f.write_bytes(b"a made-up kernel library")
    return f, hashlib.sha256(f.read_bytes()).hexdigest()


def test_native_mode_is_refused_on_a_checkout_without_the_native_hook(tmp_path):
    f, sha = lib(tmp_path)
    with pytest.raises(SystemExit, match="no native hook .* would time the Python signer"):
        bench.active_backend("native", NO_HOOK, {"MINHASH_NATIVE_LIB": str(f), "MINHASH_NATIVE_SHA256": sha})


def test_native_mode_is_refused_when_the_hook_loaded_no_kernel(tmp_path):
    f, sha = lib(tmp_path)
    with pytest.raises(SystemExit, match="loaded no kernel"):
        bench.active_backend("native", HOOK_OFF, {"MINHASH_NATIVE_LIB": str(f), "MINHASH_NATIVE_SHA256": sha})


def test_native_mode_is_refused_when_the_library_is_not_the_one_given(tmp_path):
    f, _ = lib(tmp_path)
    with pytest.raises(SystemExit, match="not the " + "0" * 64 + " given"):
        bench.active_backend("native", HOOK_ON, {"MINHASH_NATIVE_LIB": str(f), "MINHASH_NATIVE_SHA256": "0" * 64})


def test_native_mode_records_its_library_and_sha256(tmp_path):
    f, sha = lib(tmp_path)
    b = bench.active_backend("native", HOOK_ON, {"MINHASH_NATIVE_LIB": str(f), "MINHASH_NATIVE_SHA256": sha})
    assert b["name"] == "native" and b["library"] == str(f) and b["library_sha256"] == sha


@pytest.mark.parametrize("mode", ["python", "sigkernel"])
def test_python_and_sigkernel_modes_are_refused_when_a_native_kernel_is_active(mode, tmp_path):
    f, _ = lib(tmp_path)
    with pytest.raises(SystemExit, match=f"{mode} mode refused: a native kernel is active"):
        bench.active_backend(mode, HOOK_ON, {}, str(f))


def test_sigkernel_mode_records_its_binary_sha256(tmp_path):
    f, sha = lib(tmp_path)
    b = bench.active_backend("sigkernel", HOOK_OFF, {}, str(f))
    assert b == {"name": "sigkernel", "signature": "sigkernel (5-gram hashing and MinHash)", "code_tokens": "Pygments",
                 "binary": str(f), "binary_sha256": sha}
    fast = bench.active_backend("sigkernel_fast", HOOK_OFF, {}, str(f))
    assert fast["name"] == "sigkernel" and fast["code_tokens"] == "fast_code_tokens" and fast["binary_sha256"] == sha
    assert bench.active_backend("python_fast", NO_HOOK, {})["code_tokens"] == "fast_code_tokens"
    assert bench.active_backend("python", NO_HOOK, {})["native_hook"] == "absent on this checkout"


def test_the_benchmark_stops_before_any_result_when_native_is_not_active(tmp_path):
    """End to end on this checkout: if minhash_overlap has no native hook (main before #2322), --native-lib stops the run
    with the reason, and no results.json is written, so no Python timing can be reported as native."""
    import minhash_overlap as mh
    if getattr(mh, "_native", None) is not None:
        pytest.skip("this checkout has a native hook (#2322): the refusal case is covered by the unit tests above")
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    part = tmp_path / "part-00000.parquet"
    pq.write_table(pa.table({"text": ["one two three four five six", "alpha beta gamma delta epsilon zeta"]}), part)
    f, sha = lib(tmp_path)
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, "-B", str(HERE / "bench_signer_path.py"), str(part), "--pack", "en-dclm",
                        "--native-lib", str(f), "--native-sha256", sha, "--repeats", "1", "--out", str(out)],
                       capture_output=True, text=True, env={**os.environ, "TMPDIR": str(tmp_path)})
    assert p.returncode != 0 and "native run on part-00000.parquet failed" in p.stderr
    assert "no native hook" in p.stderr and not (out / "results.json").exists()
