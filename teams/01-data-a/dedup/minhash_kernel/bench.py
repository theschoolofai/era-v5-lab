r"""Time the NumPy MinHash signature against the native kernel on made-up text, and check that they agree.

    python teams/01-data-a/dedup/minhash_kernel/bench.py --lib <library> --sha256 <its sha256> [--docs 100] [--words 1500]
    python teams/01-data-a/dedup/minhash_kernel/bench.py --lib ... --sha256 ... --part-signer     # the whole per-document path

The text is random words (not a corpus): the numbers rank the two implementations on this machine, they do not size a run.
Without --part-signer: the signature of each document's shingles, NumPy against the kernel. With it: part_signature.PartSigner.add
over the same documents (normalisation, shingling, digests, signature and the spool writes), NumPy against the kernel.
"""
import sys
sys.dont_write_bytecode = True

import argparse  # noqa: E402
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lib", required=True, help="the kernel library (minhash_native.py build)")
    ap.add_argument("--sha256", required=True, help="its sha256")
    ap.add_argument("--docs", type=int, default=100)
    ap.add_argument("--words", type=int, default=1500, help="words per document")
    ap.add_argument("--repeat", type=int, default=3, help="the best of this many runs is reported")
    ap.add_argument("--part-signer", action="store_true", help="time the whole per-document path, not only the signature")
    a = ap.parse_args(argv)
    import numpy as np
    from jaccard_matrix import shingles
    kernel = minhash_native.load(a.lib, a.sha256, mh._signature_numpy)
    docs = documents(a.docs, a.words)
    if a.part_signer:
        numpy_s, native_s = signing(None, docs, a.repeat), signing(kernel, docs, a.repeat)
        mb = sum(len(d.encode()) for d in docs) / 1e6
        print(f"PartSigner.add, {a.docs} docs x {a.words} words ({mb:.1f} MB): NumPy {numpy_s:.3f}s ({mb / numpy_s:.2f} MB/s), "
              f"kernel {native_s:.3f}s ({mb / native_s:.2f} MB/s), {numpy_s / native_s:.2f}x")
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


if __name__ == "__main__":
    main()
