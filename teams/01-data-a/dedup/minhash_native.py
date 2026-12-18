r"""Optional native MinHash signature kernel for dedup/minhash_overlap.py (so also for part_signature.py, the clean job's
signature files): the same arithmetic as `signature()` there, in Rust (dedup/minhash_kernel/minhash_kernel.rs), called
through ctypes. Measured (minhash_kernel/README.md, bench.py): 4.2x the NumPy code on the signature alone, and 1.24x on a document's
whole per-document path (PartSigner.add), because shingling and hashing the text stay in Python. Bit for bit the same
result: every signature file, record field and sha256 is unchanged. The ratio depends on the machine; quote those two.

OFF unless asked for. Nothing changes for a run that does not set the two variables below.

    python teams/01-data-a/dedup/minhash_native.py build --out <folder>     # needs rustc; prints the two lines below
    export MINHASH_NATIVE_LIB=<folder>/libminhash_kernel.so
    export MINHASH_NATIVE_SHA256=<the sha256 that build printed>
    python teams/01-data-a/dedup/minhash_native.py check                    # loads it and runs the known-answer test

Both variables are needed (TSAI's rule: pins are values the run gives, no defaults in code). A library that does not have
the pinned sha256, is not a MinHash kernel of this interface version, or does not give the NumPy code's answers on the
known-answer test is REFUSED with an error: a bad request for the native kernel never falls back to NumPy quietly. What
does fall back, call by call, is an input the kernel does not take (not uint64, not contiguous, not aligned to 8 bytes):
the NumPy code answers and the result is the same.

The library that runs is a private copy of the bytes that were hashed, so the file cannot change between the check and
the load.
"""
import sys
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import atexit  # noqa: E402
import ctypes  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "minhash_kernel" / "minhash_kernel.rs"
ENV_LIB, ENV_SHA256 = "MINHASH_NATIVE_LIB", "MINHASH_NATIVE_SHA256"
ABI_VERSION = 1   # minhash_kernel.rs ABI_VERSION
SHA256 = re.compile(r"[0-9a-f]{64}")


class NativeKernelError(RuntimeError):
    """The native kernel was asked for and cannot be used (or could not be built)."""


def library_name():
    return {"win32": "minhash_kernel.dll", "darwin": "libminhash_kernel.dylib"}.get(sys.platform, "libminhash_kernel.so")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(out_dir, rustc=None, source=SOURCE):
    """Compile the kernel (standard library only) into out_dir. Returns (path of the library, its sha256).
    Another rustc gives other bytes, so the sha256 belongs to the build: pin the one that is used."""
    rustc = rustc or shutil.which("rustc")
    if rustc is None:
        raise NativeKernelError("rustc is not installed (https://rustup.rs); the kernel is optional, the NumPy code runs without it")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib = out_dir / library_name()
    cmd = [rustc, "--edition", "2021", "-C", "opt-level=3", "-C", "panic=abort", "-C", "strip=symbols", "--crate-type", "cdylib",
           "--crate-name", "minhash_kernel", "-o", str(lib), str(source)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode:
        raise NativeKernelError(f"rustc failed ({done.returncode}):\n{done.stderr[-2000:]}")
    return lib, sha256_file(lib)


class NativeKernel:
    """The loaded library. kernel(s, a, b) is minhash_overlap.signature(s, a, b), or None for an input it does not take."""

    def __init__(self, lib, fn, source, sha256):
        import numpy as np
        self._np, self._lib, self._fn, self.source, self.sha256 = np, lib, fn, source, sha256

    def __call__(self, s, a, b):
        np = self._np
        if (s.dtype != np.uint64 or a.dtype != np.uint64 or b.dtype != np.uint64 or s.ndim != 1 or a.ndim != 1
                or a.shape != b.shape or a.shape[0] == 0
                or not (s.flags.c_contiguous and a.flags.c_contiguous and b.flags.c_contiguous)
                or not (s.flags.aligned and a.flags.aligned and b.flags.aligned)
                or s.ctypes.data % 8 or a.ctypes.data % 8 or b.ctypes.data % 8):
            return None
        out = np.empty(a.shape[0], dtype=np.uint64)
        status = self._fn(s.ctypes.data, s.shape[0], a.ctypes.data, b.ctypes.data, a.shape[0], out.ctypes.data)
        if status:
            raise NativeKernelError(f"minhash_signature returned {status} (1: a null pointer, 2: no hash functions, 3: a pointer not aligned to 8 bytes)")
        return out


def _self_test(kernel, reference):
    """Known answers: the NumPy code's, on inputs that reach the places a wrong kernel would differ (no shingles, one
    shingle, the extreme values, a document longer than the NumPy code's 20000-shingle block, a hash count that is not
    a multiple of the kernel's four)."""
    import numpy as np
    rng = np.random.default_rng(20261122)
    a_all = rng.integers(1, 2**63, 131, dtype=np.uint64) | np.uint64(1)
    b_all = rng.integers(0, 2**63, 131, dtype=np.uint64)
    top = np.iinfo(np.uint64).max
    cases = [np.empty(0, dtype=np.uint64), np.array([0], dtype=np.uint64), np.array([top], dtype=np.uint64),
             np.array([0, 1, 2**63, top, top, 0], dtype=np.uint64),
             rng.integers(0, top, 1000, dtype=np.uint64, endpoint=True), rng.integers(0, top, 20001, dtype=np.uint64, endpoint=True)]
    for hashes in (128, 131, 1):
        a, b = a_all[:hashes].copy(), b_all[:hashes].copy()
        for s in cases:
            got, want = kernel(s, a, b), reference(s, a, b)
            if got is None or not np.array_equal(got, want):
                raise NativeKernelError(f"{kernel.source}: its signature differs from the NumPy code's on the known-answer test "
                                        f"({len(s)} shingles, {hashes} hashes)")


def _remove_private_copy(folder):
    """Delete the private copy as soon as the library is mapped (Linux and macOS keep the mapping), so that a worker that is
    killed instead of exiting leaves nothing behind. Where the file cannot be deleted while loaded (Windows), at exit."""
    try:
        shutil.rmtree(folder)
    except OSError:
        atexit.register(shutil.rmtree, folder, True)


def load(path, sha256, reference):
    """The kernel in `path`, which must have the sha256 `sha256`; `reference` is the NumPy signature(s, a, b) it must agree with."""
    if not isinstance(sha256, str) or not SHA256.fullmatch(sha256):
        raise NativeKernelError("the pin must be 64 lowercase hex characters (the sha256 that `build` printed)")
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as e:
        raise NativeKernelError(f"{path}: cannot be read ({e.strerror or e})") from None
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        raise NativeKernelError(f"{path}: its sha256 {actual[:12]}… is not the pin {sha256[:12]}…")
    folder = Path(tempfile.mkdtemp(prefix="minhash-kernel-"))   # private (mode 0700): the copy that is loaded is the file that was hashed
    try:
        copy = folder / library_name()
        copy.write_bytes(data)
        try:
            lib = ctypes.CDLL(str(copy))
            version = lib.minhash_abi_version
            version.restype, version.argtypes = ctypes.c_uint32, []
            fn = lib.minhash_signature
        except (OSError, AttributeError) as e:
            raise NativeKernelError(f"{path}: not a MinHash kernel ({e})") from None
    finally:
        _remove_private_copy(folder)
    if version() != ABI_VERSION:
        raise NativeKernelError(f"{path}: interface version {version()}, this code needs {ABI_VERSION}")
    fn.restype = ctypes.c_int32
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    kernel = NativeKernel(lib, fn, path, sha256)
    _self_test(kernel, reference)
    print(f"minhash_native: using {path.name} (sha256 {sha256[:12]}…), known-answer test passed", file=sys.stderr)
    return kernel


_LOADED = {}   # per process: (path, pin) -> kernel


def kernel_from_environment(reference):
    """None when neither variable is set (the NumPy code runs); the kernel when both are; an error otherwise or when it cannot be used."""
    path, pin = os.environ.get(ENV_LIB), os.environ.get(ENV_SHA256)
    if path is None and pin is None:
        return None
    if not path or not pin:
        raise NativeKernelError(f"{ENV_LIB} and {ENV_SHA256} go together: set both (to a library and its sha256) or neither")
    if (path, pin) not in _LOADED:
        _LOADED[(path, pin)] = load(path, pin, reference)
    return _LOADED[(path, pin)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="compile the kernel with rustc and print the two variables")
    b.add_argument("--out", required=True, help="folder for the library")
    sub.add_parser("check", help=f"load the kernel {ENV_LIB} and {ENV_SHA256} name and run the known-answer test")
    a = ap.parse_args(argv)
    try:
        if a.command == "build":
            lib, sha = build(a.out)
            print(f"{ENV_LIB}={lib}\n{ENV_SHA256}={sha}")
        else:
            sys.path.insert(0, str(HERE))
            import minhash_overlap
            kernel = kernel_from_environment(minhash_overlap._signature_numpy)
            if kernel is None:
                sys.exit(f"{ENV_LIB} and {ENV_SHA256} are not set: nothing to check")
    except NativeKernelError as e:
        sys.exit(f"minhash_native: {e}")


if __name__ == "__main__":
    main()
