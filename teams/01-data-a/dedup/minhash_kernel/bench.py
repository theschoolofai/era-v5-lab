r"""Time the NumPy MinHash signature against the native kernel on made-up text, and check that they agree.

    python teams/01-data-a/dedup/minhash_kernel/bench.py --lib <library> --sha256 <its sha256> [--docs 100] [--words 1500]
    python teams/01-data-a/dedup/minhash_kernel/bench.py --lib ... --sha256 ... --part-signer     # the whole per-document path
    python teams/01-data-a/dedup/minhash_kernel/bench.py --lib ... --sha256 ... --rss             # also the peak process RSS

The text is random words (not a corpus): the numbers rank the two implementations on this machine, they do not size a run.
Without --part-signer: the signature of each document's shingles, NumPy against the kernel. With it: part_signature.PartSigner.add
over the same documents (normalisation, shingling, digests, signature and the spool writes), NumPy against the kernel.
With --rss each mode also runs alone in a fresh process, and the peak resident set size of that process (ru_maxrss, the
whole process: interpreter, imports, the documents and the work) is printed next to the RSS when the work starts. On Linux the
peak is restarted at that point (VmHWM reset through /proc/self/clear_refs), so the peak is the work's own; elsewhere it is
ru_maxrss of the whole process and the setup can hide the work. The two modes' peaks are never mixed.
"""
import sys
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import random  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

DEDUP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEDUP))
import minhash_native  # noqa: E402
import minhash_overlap as mh  # noqa: E402


def documents(count, words, seed=1):
    rng = random.Random(seed)
    vocab = [f"word{i}x" for i in range(50000)]
    return [" ".join(rng.choice(vocab) for _ in range(words)) for _ in range(count)]


def best_of(repeat, work):
    best, result = float("inf"), None
    for _ in range(repeat):
        start = time.perf_counter()
        result = work()
        best = min(best, time.perf_counter() - start)
    return best, result


def signing(kernel, docs, repeat):
    import part_signature

    def run():
        with tempfile.TemporaryDirectory() as spool:
            signer = part_signature.PartSigner(spool_dir=spool)
            mh._NATIVE["kernel"] = kernel
            try:
                for row, text in enumerate(docs):
                    signer.add(row, "en-bench", f"d{row}", text)
            finally:
                signer.close()
                mh._NATIVE.pop("kernel", None)
    return best_of(repeat, run)[0]


def peak_rss_mb():
    """This process's peak resident set size in MB: VmHWM on Linux (which reset_peak() can restart), else ru_maxrss."""
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1.024e-3  # kB (1024 bytes) -> MB
    except OSError:
        pass
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e6 if sys.platform == "darwin" else 1e3 / 1.024)  # KiB on Linux, bytes on macOS


def reset_peak():
    """Restart the peak at the current RSS (Linux: write 5 to /proc/self/clear_refs). False where that is not possible."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def one_mode(a, mode):
    """The child of --rss: one mode alone, so its peak RSS is its own. Prints one JSON line."""
    import numpy as np
    from jaccard_matrix import shingles
    kernel = minhash_native.load(a.lib, a.sha256, mh._signature_numpy) if mode == "kernel" else None
    docs = documents(a.docs, a.words)
    if a.part_signer:
        import part_signature  # noqa: F401  (imported before the peak restarts, so the work is not charged for it)
        reset_peak()
        before = peak_rss_mb()
        seconds = signing(kernel, docs, a.repeat)
    else:
        sets = [np.frombuffer(shingles(d, 5)[0], dtype=np.uint64) for d in docs]
        pa, pb = mh.hash_params(128, 20261122)
        reset_peak()
        before = peak_rss_mb()
        seconds = best_of(a.repeat, lambda: [(kernel or (lambda s, x, y: mh._signature_numpy(s, x, y)))(s, pa, pb) for s in sets])[0]
    print(json.dumps({"mode": mode, "seconds": seconds, "rss_before_mb": before, "rss_peak_mb": peak_rss_mb()}))


def rss_report(a):
    rows = {}
    for mode in ("numpy", "kernel"):
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--lib", a.lib, "--sha256", a.sha256, "--docs", str(a.docs),
               "--words", str(a.words), "--repeat", str(a.repeat), "--mode", mode] + (["--part-signer"] if a.part_signer else [])
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"bench: the {mode} run failed:\n{done.stderr[-800:]}")
        rows[mode] = json.loads(done.stdout.strip().splitlines()[-1])
    what = "PartSigner.add" if a.part_signer else "signature"
    print(f"{what}, {a.docs} docs x {a.words} words, each mode alone in a fresh process (peak RSS = whole process):")
    for mode in ("numpy", "kernel"):
        r = rows[mode]
        print(f"  {mode:6s} {r['seconds']:.4f}s  RSS before the work {r['rss_before_mb']:.1f} MB  peak {r['rss_peak_mb']:.1f} MB  "
              f"(+{r['rss_peak_mb'] - r['rss_before_mb']:.1f} MB)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lib", required=True, help="the kernel library (minhash_native.py build)")
    ap.add_argument("--sha256", required=True, help="its sha256")
    ap.add_argument("--docs", type=int, default=100)
    ap.add_argument("--words", type=int, default=1500, help="words per document")
    ap.add_argument("--repeat", type=int, default=3, help="the best of this many runs is reported")
    ap.add_argument("--part-signer", action="store_true", help="time the whole per-document path, not only the signature")
    ap.add_argument("--rss", action="store_true", help="also run each mode alone in a fresh process and print its peak RSS")
    ap.add_argument("--mode", choices=("numpy", "kernel"), help=argparse.SUPPRESS)  # the child of --rss
    a = ap.parse_args(argv)
    if a.mode:
        return one_mode(a, a.mode)
    import numpy as np
    from jaccard_matrix import shingles
    kernel = minhash_native.load(a.lib, a.sha256, mh._signature_numpy)
    docs = documents(a.docs, a.words)
    if a.part_signer:
        numpy_s, native_s = signing(None, docs, a.repeat), signing(kernel, docs, a.repeat)
        mb = sum(len(d.encode()) for d in docs) / 1e6
        print(f"PartSigner.add, {a.docs} docs x {a.words} words ({mb:.1f} MB): NumPy {numpy_s:.3f}s ({mb / numpy_s:.2f} MB/s), "
              f"kernel {native_s:.3f}s ({mb / native_s:.2f} MB/s), {numpy_s / native_s:.2f}x")
        if a.rss:
            rss_report(a)
        return
    sets = [np.frombuffer(shingles(d, 5)[0], dtype=np.uint64) for d in docs]
    pa, pb = mh.hash_params(128, 20261122)
    numpy_s, want = best_of(a.repeat, lambda: [mh._signature_numpy(s, pa, pb) for s in sets])
    native_s, got = best_of(a.repeat, lambda: [kernel(s, pa, pb) for s in sets])
    if not all(np.array_equal(x, y) for x, y in zip(want, got)):
        sys.exit("bench: the kernel and the NumPy code DISAGREE")
    total = sum(len(s) for s in sets)
    print(f"signature, {a.docs} docs x {a.words} words ({total} shingles): NumPy {numpy_s:.4f}s ({total / numpy_s / 1e6:.2f}M shingles/s), "
          f"kernel {native_s:.4f}s ({total / native_s / 1e6:.2f}M shingles/s), {numpy_s / native_s:.1f}x, identical")
    if a.rss:
        rss_report(a)


if __name__ == "__main__":
    main()
