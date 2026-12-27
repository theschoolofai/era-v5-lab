"""The optional native MinHash kernel (minhash_native.py, minhash_kernel/minhash_kernel.rs): bit for bit the NumPy
`signature()` on every shape the NumPy code has a boundary at, refused when it is not the pinned library, not this
interface version or not giving the NumPy code's answers, and invisible to the outputs of a run (same signature files,
same job outputs). The tests build the kernel with rustc and skip when it is not installed; every input is made up.

  python3 -B -m pytest teams/01-data-a/dedup/tests/test_minhash_native.py -q
"""
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("pygments")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

DEDUP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEDUP))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import minhash_native as mn  # noqa: E402
import minhash_overlap as mh  # noqa: E402
import part_signature as ps  # noqa: E402
from test_minhash_overlap import config, run_mh, sample, write  # noqa: E402

needs_rustc = pytest.mark.skipif(shutil.which("rustc") is None, reason="rustc is not installed")
TOP = int(np.iinfo(np.uint64).max)
SOURCE_TEXT = mn.SOURCE.read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    """No kernel loaded and none asked for, before and after every test."""
    monkeypatch.delenv(mn.ENV_LIB, raising=False)
    monkeypatch.delenv(mn.ENV_SHA256, raising=False)
    mh._NATIVE.clear()
    mn._LOADED.clear()
    yield
    mh._NATIVE.clear()
    mn._LOADED.clear()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if shutil.which("rustc") is None:
        pytest.skip("rustc is not installed")
    return mn.build(tmp_path_factory.mktemp("kernel"))


@pytest.fixture
def kernel(built):
    path, sha = built
    return mn.load(path, sha, mh._signature_numpy)


def build_variant(tmp_path, old, new):
    """A kernel built from the source with one change; returns (path, sha256)."""
    assert SOURCE_TEXT.count(old) == 1, old
    source = tmp_path / "variant.rs"
    source.write_text(SOURCE_TEXT.replace(old, new), encoding="utf-8")
    return mn.build(tmp_path / "lib", source=source)


def shingles(rng, n):
    return rng.integers(0, TOP, n, dtype=np.uint64, endpoint=True)


def parameters(hashes, seed=3):
    return mh.hash_params(hashes, seed)


# ----------------------------------------------------------------------------------------------- the same values


@needs_rustc
@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 63, 64, 65, 1000])
@pytest.mark.parametrize("hashes", [1, 2, 3, 4, 5, 7, 8, 127, 128, 129])
def test_kernel_equals_numpy_for_every_document_and_hash_count_shape(kernel, n, hashes):
    rng = np.random.default_rng(n * 1000 + hashes)
    s, (a, b) = shingles(rng, n), parameters(hashes)
    assert np.array_equal(kernel(s, a, b), mh._signature_numpy(s, a, b))


@needs_rustc
@pytest.mark.parametrize("n", [19999, 20000, 20001, 40000, 40001])
@pytest.mark.parametrize("hashes", [3, 128])
def test_kernel_equals_numpy_across_the_numpy_code_block_boundary(kernel, n, hashes):
    """The NumPy code works in blocks of 20000 shingles; the kernel has no blocks and must still agree around each edge."""
    rng = np.random.default_rng(n + hashes)
    s, (a, b) = shingles(rng, n), parameters(hashes)
    assert np.array_equal(kernel(s, a, b), mh._signature_numpy(s, a, b))


@needs_rustc
@pytest.mark.parametrize("params", [(0, 0), (1, 0), (TOP, TOP), (2, 1), (2**63, 2**63)])
def test_kernel_equals_numpy_for_extreme_values_and_even_multipliers(kernel, params):
    """Wrapping arithmetic at both ends of the range, a multiplier of 0 or an even one (hash_params only makes odd ones)."""
    s = np.array([0, 1, 2, 2**63 - 1, 2**63, TOP - 1, TOP, TOP, 0], dtype=np.uint64)
    a, b = np.full(9, params[0], dtype=np.uint64), np.full(9, params[1], dtype=np.uint64)
    assert np.array_equal(kernel(s, a, b), mh._signature_numpy(s, a, b))


@needs_rustc
def test_a_document_without_shingles_is_all_maxu(kernel):
    a, b = parameters(128)
    got = kernel(np.empty(0, dtype=np.uint64), a, b)
    assert got.dtype == np.uint64 and got.shape == (128,) and (got == mh.MAXU).all()


@needs_rustc
def test_the_inputs_are_not_changed(kernel):
    rng = np.random.default_rng(5)
    s, (a, b) = shingles(rng, 500), parameters(128)
    s0, a0, b0 = s.copy(), a.copy(), b.copy()
    kernel(s, a, b)
    assert np.array_equal(s, s0) and np.array_equal(a, a0) and np.array_equal(b, b0)


@needs_rustc
def test_a_read_only_input_is_taken_as_is(kernel):
    """np.frombuffer on bytes (how part_signature and minhash_overlap build s) is read-only."""
    rng = np.random.default_rng(6)
    blob = shingles(rng, 300).tobytes()
    s, (a, b) = np.frombuffer(blob, dtype=np.uint64), parameters(128)
    assert not s.flags.writeable
    assert np.array_equal(kernel(s, a, b), mh._signature_numpy(s, a, b))


# ------------------------------------------------------------------------- inputs it does not take: NumPy answers


@needs_rustc
@pytest.mark.parametrize("make", [
    lambda s: s[::2],                          # not contiguous
    lambda s: s.astype(np.int64),              # not uint64
    lambda s: s.astype(">u8"),                 # not the machine's byte order
    lambda s: s.reshape(2, -1),                # not one-dimensional
], ids=["strided", "int64", "big-endian", "2d"])
def test_an_input_the_kernel_does_not_take_gives_none_and_the_numpy_code_answers(kernel, monkeypatch, built, make):
    rng = np.random.default_rng(7)
    s = make(shingles(rng, 600))
    a, b = parameters(128)
    assert kernel(s, a, b) is None
    monkeypatch.setenv(mn.ENV_LIB, str(built[0]))
    monkeypatch.setenv(mn.ENV_SHA256, built[1])
    try:
        want = mh._signature_numpy(s, a, b)
    except (TypeError, ValueError) as e:       # what the NumPy code does with it, signature() must do too
        with pytest.raises(type(e)):
            mh.signature(s, a, b)
    else:
        assert np.array_equal(mh.signature(s, a, b), want)


def unaligned(x):
    """A contiguous uint64 copy of x that does not start on an 8-byte boundary (a view into a byte buffer, one byte in)."""
    buf = np.zeros(x.nbytes + 8, dtype=np.uint8)
    y = buf[1:1 + x.nbytes].view(np.uint64)
    y[:] = x
    assert y.flags.c_contiguous and not y.flags.aligned and y.ctypes.data % 8
    return y


@needs_rustc
@pytest.mark.parametrize("which", ["shingles", "a", "b", "all"])
def test_a_contiguous_but_unaligned_array_gives_none_and_the_numpy_code_answers(kernel, monkeypatch, built, which):
    """Rust makes a u64 slice from the pointer, and that is undefined behaviour when the pointer is not 8-byte aligned;
    NumPy reads such an array correctly, so the wrapper hands it to NumPy and the result is the same."""
    rng = np.random.default_rng(11)
    s, (a, b) = shingles(rng, 600), parameters(128)
    want = mh._signature_numpy(s, a, b)
    args = {"shingles": s, "a": a, "b": b}
    for name in (("shingles", "a", "b") if which == "all" else (which,)):
        args[name] = unaligned(args[name])
    assert kernel(args["shingles"], args["a"], args["b"]) is None
    monkeypatch.setenv(mn.ENV_LIB, str(built[0]))
    monkeypatch.setenv(mn.ENV_SHA256, built[1])
    assert np.array_equal(mh.signature(args["shingles"], args["a"], args["b"]), want)


@needs_rustc
def test_an_array_that_starts_eight_bytes_in_is_aligned_and_the_kernel_takes_it(kernel):
    rng = np.random.default_rng(12)
    s, (a, b) = shingles(rng, 600), parameters(128)
    buf = np.zeros(s.nbytes + 16, dtype=np.uint8)
    inside = buf[8:8 + s.nbytes].view(np.uint64)
    inside[:] = s
    assert inside.flags.aligned and inside.ctypes.data % 8 == 0
    got = kernel(inside, a, b)
    assert got is not None and np.array_equal(got, mh._signature_numpy(s, a, b))


@needs_rustc
@pytest.mark.parametrize("which", ["shingles", "a", "b", "out"])
def test_the_c_interface_refuses_an_unaligned_pointer_and_writes_nothing(kernel, which):
    """Status 3, checked before any slice is made; the output is left as it was."""
    s, (a, b) = np.arange(5, dtype=np.uint64), parameters(8)
    out = np.full(8, 123, dtype=np.uint64)
    args = {"shingles": s, "a": a, "b": b, "out": out}
    args[which] = unaligned(args[which])
    before = args["out"].copy()
    status = kernel._fn(args["shingles"].ctypes.data, 5, args["a"].ctypes.data, args["b"].ctypes.data, 8, args["out"].ctypes.data)
    assert status == 3 and np.array_equal(args["out"], before)


@needs_rustc
def test_an_unaligned_shingle_pointer_does_not_matter_when_there_are_no_shingles(kernel):
    a, b = parameters(8)
    out = np.empty(8, dtype=np.uint64)
    assert kernel._fn(3, 0, a.ctypes.data, b.ctypes.data, 8, out.ctypes.data) == 0 and (out == mh.MAXU).all()


@needs_rustc
def test_mismatched_parameter_arrays_fail_the_same_way_with_and_without_the_kernel(monkeypatch, built):
    rng = np.random.default_rng(8)
    s, (a, b) = shingles(rng, 50), parameters(128)
    with pytest.raises(ValueError):
        mh._signature_numpy(s, a, b[:100])
    monkeypatch.setenv(mn.ENV_LIB, str(built[0]))
    monkeypatch.setenv(mn.ENV_SHA256, built[1])
    with pytest.raises(ValueError):
        mh.signature(s, a, b[:100])


@needs_rustc
def test_no_hash_functions_is_an_input_the_kernel_does_not_take(kernel):
    empty = np.empty(0, dtype=np.uint64)
    assert kernel(np.arange(5, dtype=np.uint64), empty, empty) is None


@needs_rustc
def test_the_c_interface_refuses_what_it_cannot_read(kernel):
    """Status 2: no hash functions; status 1: a null pointer (a null shingle pointer is fine for 0 shingles); 0 otherwise."""
    a, b = parameters(8)
    out = np.empty(8, dtype=np.uint64)
    s = np.arange(5, dtype=np.uint64)
    ptr = lambda x: x.ctypes.data  # noqa: E731
    assert kernel._fn(ptr(s), 5, ptr(a), ptr(b), 0, ptr(out)) == 2
    assert kernel._fn(ptr(s), 5, None, ptr(b), 8, ptr(out)) == 1
    assert kernel._fn(ptr(s), 5, ptr(a), None, 8, ptr(out)) == 1
    assert kernel._fn(ptr(s), 5, ptr(a), ptr(b), 8, None) == 1
    assert kernel._fn(None, 5, ptr(a), ptr(b), 8, ptr(out)) == 1
    assert kernel._fn(None, 0, ptr(a), ptr(b), 8, ptr(out)) == 0 and (out == mh.MAXU).all()
    assert kernel._fn(ptr(s), 5, ptr(a), ptr(b), 8, ptr(out)) == 0 and np.array_equal(out, mh._signature_numpy(s, a, b))


@needs_rustc
def test_a_status_the_library_returns_is_an_error(kernel, monkeypatch):
    monkeypatch.setattr(kernel, "_fn", lambda *args: 7)
    with pytest.raises(mn.NativeKernelError, match="returned 7"):
        kernel(np.arange(5, dtype=np.uint64), *parameters(8))


# ------------------------------------------------------------------------------------------------- refusals


@needs_rustc
def test_a_library_with_another_sha256_is_refused(built):
    with pytest.raises(mn.NativeKernelError, match="is not the pin"):
        mn.load(built[0], "0" * 64, mh._signature_numpy)


@needs_rustc
@pytest.mark.parametrize("pin", ["", "abc", "A" * 64, "g" * 64, None, 12])
def test_a_pin_that_is_not_64_lowercase_hex_is_refused(built, pin):
    with pytest.raises(mn.NativeKernelError, match="64 lowercase hex"):
        mn.load(built[0], pin, mh._signature_numpy)


def test_a_missing_library_is_refused(tmp_path):
    with pytest.raises(mn.NativeKernelError, match="cannot be read"):
        mn.load(tmp_path / "nothing.so", "0" * 64, mh._signature_numpy)


def test_a_file_that_is_not_a_library_is_refused_even_with_the_right_pin(tmp_path):
    junk = tmp_path / "junk.so"
    junk.write_bytes(b"this is not a shared library")
    with pytest.raises(mn.NativeKernelError, match="not a MinHash kernel"):
        mn.load(junk, mn.sha256_file(junk), mh._signature_numpy)


@pytest.mark.parametrize("env", [{mn.ENV_LIB: "x"}, {mn.ENV_SHA256: "0" * 64}, {mn.ENV_LIB: "", mn.ENV_SHA256: ""},
                                 {mn.ENV_LIB: "x", mn.ENV_SHA256: ""}])
def test_the_two_variables_go_together(monkeypatch, env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(mn.NativeKernelError, match="go together"):
        mh.signature(np.arange(5, dtype=np.uint64), *parameters(8))


@needs_rustc
def test_a_kernel_of_another_interface_version_is_refused(tmp_path):
    path, sha = build_variant(tmp_path, "const ABI_VERSION: u32 = 1;", "const ABI_VERSION: u32 = 2;")
    with pytest.raises(mn.NativeKernelError, match="interface version 2"):
        mn.load(path, sha, mh._signature_numpy)


@needs_rustc
@pytest.mark.parametrize("old,new", [
    ("0x94D0_49BB_1331_11EB", "0x94D0_49BB_1331_11EC"),                                 # a constant of the finaliser
    ("out[j] = minimum_one(shingles, a[j], b[j]);", "out[j] = u64::MAX;"),              # the hash counts that are not a multiple of 4
    ("out[j + 3] = m3;", "out[j + 3] = m2;"),                                           # the fourth lane
    ("if v3 < m3 {", "if v3 > m3 {"),                                                   # the direction of one lane's minimum
    ("let (b0, b1, b2, b3) = (b[j], b[j + 1], b[j + 2], b[j + 3]);", "let (b0, b1, b2, b3) = (b[j], b[j + 1], b[j + 2], b[j + 2]);"),
], ids=["constant", "remainder", "lane", "direction", "parameter"])
def test_a_kernel_that_gives_other_answers_is_refused_even_with_its_own_pin(tmp_path, old, new):
    path, sha = build_variant(tmp_path, old, new)
    with pytest.raises(mn.NativeKernelError, match="known-answer test"):
        mn.load(path, sha, mh._signature_numpy)


@needs_rustc
def test_the_library_that_runs_is_a_private_copy_of_the_bytes_that_were_hashed(tmp_path, built):
    lib = tmp_path / "copy.so"
    shutil.copy(built[0], lib)
    kernel = mn.load(lib, built[1], mh._signature_numpy)
    lib.write_bytes(b"swapped after the check")
    rng = np.random.default_rng(9)
    s, (a, b) = shingles(rng, 200), parameters(128)
    assert np.array_equal(kernel(s, a, b), mh._signature_numpy(s, a, b))


@needs_rustc
def test_the_private_copy_is_deleted_as_soon_as_the_library_is_loaded(tmp_path, built, monkeypatch):
    spare = tmp_path / "tmp"
    spare.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spare))
    kernel = mn.load(built[0], built[1], mh._signature_numpy)
    assert list(spare.iterdir()) == []
    rng = np.random.default_rng(12)
    s, (a, b) = shingles(rng, 300), parameters(128)
    assert np.array_equal(kernel(s, a, b), mh._signature_numpy(s, a, b))


def test_a_refused_library_leaves_no_private_copy_behind(tmp_path, built, monkeypatch):
    spare = tmp_path / "tmp"
    spare.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spare))
    junk = tmp_path / "junk.so"
    junk.write_bytes(b"not a library")
    with pytest.raises(mn.NativeKernelError, match="not a MinHash kernel"):
        mn.load(junk, hashlib.sha256(junk.read_bytes()).hexdigest(), mh._signature_numpy)
    with pytest.raises(mn.NativeKernelError, match="is not the pin"):
        mn.load(built[0], "0" * 64, mh._signature_numpy)
    assert list(spare.iterdir()) == []


# ------------------------------------------------------------------------------------- the hook in signature()


def test_without_the_variables_the_numpy_code_runs_and_no_kernel_is_loaded():
    rng = np.random.default_rng(10)
    s, (a, b) = shingles(rng, 300), parameters(128)
    assert mh._native() is None and not mn._LOADED
    assert np.array_equal(mh.signature(s, a, b), mh._signature_numpy(s, a, b))


@needs_rustc
def test_with_the_variables_signature_is_answered_by_the_kernel(monkeypatch, built):
    monkeypatch.setenv(mn.ENV_LIB, str(built[0]))
    monkeypatch.setenv(mn.ENV_SHA256, built[1])
    rng = np.random.default_rng(11)
    s, (a, b) = shingles(rng, 800), parameters(128)
    want = mh._signature_numpy(s, a, b)
    assert mh._native() is not None
    monkeypatch.setattr(mh, "_signature_numpy", lambda *_: pytest.fail("the NumPy code answered"))
    assert np.array_equal(mh.signature(s, a, b), want)


@needs_rustc
def test_a_wrong_request_is_an_error_and_never_a_quiet_fallback(monkeypatch, built):
    monkeypatch.setenv(mn.ENV_LIB, str(built[0]))
    monkeypatch.setenv(mn.ENV_SHA256, "1" * 64)
    with pytest.raises(mn.NativeKernelError, match="is not the pin"):
        mh.signature(np.arange(5, dtype=np.uint64), *parameters(8))


# ------------------------------------------------------------------------------- outputs of a run are unchanged


def signed(root, tmp, tag):
    out = tmp / f"sig-{tag}"
    base = root / "inputs" / "cleaned"
    records = {}
    for name in ("train/en-a/part-00000.parquet", "train/code-go/part-00000.parquet", "heldout/en-b/part-00000.parquet"):
        rec = ps.sign_cleaned_part((str(base / name), name, name.split("/")[0], str(out), {}))
        records[name] = {k: v for k, v in rec.items() if k != "seconds"}
    files = {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file() and p.suffix != ".json"}
    return records, files


@needs_rustc
def test_signing_cleaned_parts_gives_the_same_records_and_files_with_the_kernel(tmp_path, monkeypatch, built):
    write(tmp_path, sample())
    want_records, want_files = signed(tmp_path, tmp_path, "numpy")
    monkeypatch.setenv(mn.ENV_LIB, str(built[0]))
    monkeypatch.setenv(mn.ENV_SHA256, built[1])
    mh._NATIVE.clear()
    got_records, got_files = signed(tmp_path, tmp_path, "native")
    assert mh._NATIVE["kernel"] is not None
    assert got_records == want_records           # each record holds the sha256 of every file it names
    assert got_files == want_files
    assert any(k.endswith(".sig.npy") for k in want_files) and any(k.endswith(".csig.npy") for k in want_files)


def job_outputs(out):
    """The job's csv files and every signature array under work/ (byte for byte), and its documents table."""
    files = {p.relative_to(out).as_posix(): p.read_bytes() for p in sorted(out.rglob("*"))
             if p.is_file() and p.suffix in (".csv", ".npy")}
    return files, pq.read_table(out / "overlap_docs.parquet")


@needs_rustc
def test_a_whole_job_with_worker_processes_gives_the_same_outputs_with_the_kernel(tmp_path, monkeypatch, built, capfd):
    write(tmp_path, sample())
    cfg = config(tmp_path, "mh", "out/numpy", workers=2, chunk_rows=2)
    out_numpy, _ = run_mh(monkeypatch, tmp_path, cfg)
    assert "minhash_native: using" not in capfd.readouterr().err
    want_files, want_docs = job_outputs(out_numpy)
    monkeypatch.setenv(mn.ENV_LIB, str(built[0]))
    monkeypatch.setenv(mn.ENV_SHA256, built[1])
    cfg = config(tmp_path, "mh2", "out/native", workers=2, chunk_rows=2)
    out_native, _ = run_mh(monkeypatch, tmp_path, cfg)
    assert "minhash_native: using" in capfd.readouterr().err       # the worker processes loaded it
    got_files, got_docs = job_outputs(out_native)
    assert got_files == want_files and got_docs.equals(want_docs)
    assert any(k.endswith(".sig.npy") for k in want_files)


# ------------------------------------------------------------------------------------- building and the command line


def test_building_without_rustc_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(mn.shutil, "which", lambda _: None)
    with pytest.raises(mn.NativeKernelError, match="rustc is not installed"):
        mn.build(tmp_path)


@needs_rustc
def test_a_source_that_does_not_compile_is_reported(tmp_path):
    bad = tmp_path / "bad.rs"
    bad.write_text("fn nothing( {", encoding="utf-8")
    with pytest.raises(mn.NativeKernelError, match="rustc failed"):
        mn.build(tmp_path / "lib", source=bad)


@pytest.mark.parametrize("platform,name", [("linux", "libminhash_kernel.so"), ("darwin", "libminhash_kernel.dylib"),
                                           ("win32", "minhash_kernel.dll")])
def test_the_library_name_follows_the_platform(monkeypatch, platform, name):
    monkeypatch.setattr(mn.sys, "platform", platform)
    assert mn.library_name() == name


@needs_rustc
def test_the_build_command_prints_the_two_variables_and_check_accepts_them(tmp_path, capsys, monkeypatch):
    mn.main(["build", "--out", str(tmp_path / "lib")])
    lines = capsys.readouterr().out.splitlines()
    env = dict(line.split("=", 1) for line in lines)
    assert set(env) == {mn.ENV_LIB, mn.ENV_SHA256} and len(env[mn.ENV_SHA256]) == 64
    assert mn.sha256_file(env[mn.ENV_LIB]) == env[mn.ENV_SHA256]
    monkeypatch.setenv(mn.ENV_LIB, env[mn.ENV_LIB])
    monkeypatch.setenv(mn.ENV_SHA256, env[mn.ENV_SHA256])
    mn.main(["check"])
    assert "known-answer test passed" in capsys.readouterr().err


def test_check_without_the_variables_says_there_is_nothing_to_check():
    with pytest.raises(SystemExit) as e:
        mn.main(["check"])
    assert "nothing to check" in str(e.value)


@needs_rustc
def test_the_benchmark_runs_both_modes_and_leaves_no_kernel_behind(built, capsys):
    sys.path.insert(0, str(DEDUP / "minhash_kernel"))
    import bench
    args = ["--lib", str(built[0]), "--sha256", built[1], "--docs", "3", "--words", "300", "--repeat", "1"]
    bench.main(args)
    assert "identical" in capsys.readouterr().out
    bench.main(args + ["--part-signer"])
    assert "PartSigner.add" in capsys.readouterr().out
    assert "kernel" not in mh._NATIVE


@needs_rustc
@pytest.mark.parametrize("extra", [[], ["--part-signer"]], ids=["signature", "part-signer"])
def test_the_benchmark_reports_the_peak_rss_of_each_mode_run_alone(built, capsys, extra):
    """--rss runs numpy and the kernel each in a fresh process and prints the RSS when the work starts and its peak."""
    sys.path.insert(0, str(DEDUP / "minhash_kernel"))
    import bench
    bench.main(["--lib", str(built[0]), "--sha256", built[1], "--docs", "3", "--words", "300", "--repeat", "1", "--rss"] + extra)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith(("  numpy ", "  kernel "))]
    assert len(lines) == 2 and lines[0].startswith("  numpy") and lines[1].startswith("  kernel")
    for line in lines:
        before, peak = (float(x) for x in re.search(r"before the work ([\d.]+) MB\s+peak ([\d.]+) MB", line).groups())
        assert 0 < before <= peak


@needs_rustc
def test_one_benchmark_mode_prints_one_json_line_and_the_peak_never_falls_below_the_start(built, capsys):
    sys.path.insert(0, str(DEDUP / "minhash_kernel"))
    import bench
    for mode in ("numpy", "kernel"):
        bench.main(["--lib", str(built[0]), "--sha256", built[1], "--docs", "2", "--words", "200", "--repeat", "1", "--mode", mode])
        row = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert row["mode"] == mode and row["seconds"] > 0 and 0 < row["rss_before_mb"] <= row["rss_peak_mb"]


def test_the_peak_can_be_restarted_where_the_system_allows_it_and_reads_a_positive_number_everywhere():
    sys.path.insert(0, str(DEDUP / "minhash_kernel"))
    import bench
    assert bench.peak_rss_mb() > 0
    if bench.reset_peak():
        block = np.ones(32 * 1024 * 1024 // 8, dtype=np.uint64)   # 32 MB touched
        assert bench.peak_rss_mb() >= 30
        del block


@needs_rustc
def test_the_benchmark_stops_when_the_kernel_and_numpy_disagree(built, monkeypatch):
    sys.path.insert(0, str(DEDUP / "minhash_kernel"))
    import bench

    class Wrong:
        def __call__(self, s, a, b):
            return mh._signature_numpy(s, a, b) + np.uint64(1)

    monkeypatch.setattr(bench.minhash_native, "load", lambda *args: Wrong())
    with pytest.raises(SystemExit, match="DISAGREE"):
        bench.main(["--lib", "x", "--sha256", "0" * 64, "--docs", "2", "--words", "200", "--repeat", "1"])


def test_the_source_uses_the_standard_library_only():
    code = "\n".join(line for line in SOURCE_TEXT.splitlines() if not line.lstrip().startswith("//"))
    assert "extern crate" not in code and "use " not in code
    assert f"const ABI_VERSION: u32 = {mn.ABI_VERSION};" in SOURCE_TEXT
