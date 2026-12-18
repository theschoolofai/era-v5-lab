# Optional native MinHash signature kernel

`minhash_kernel.rs` is `signature()` of `dedup/minhash_overlap.py` in Rust (standard library only, no crates), called
through ctypes by `dedup/minhash_native.py`. It gives **bit for bit the same signatures** as the NumPy code, so every
signature file, every record field and every sha256 of a run is unchanged. It is **off** unless two variables are set.

## What it does and does not do

Measured on this repository's code with made-up text (random words), one core, a quiet machine:

| What | NumPy | Kernel | Speed-up |
|---|---|---|---|
| the signature alone (`bench.py`, 100 docs × 1,500 words, 149,600 shingles) | 2.4M shingles/s | 10.2M shingles/s | **4.2×** (six runs, 4.2–4.3×) |
| the whole per-document path, `PartSigner.add` (`bench.py --part-signer`) | 6.2–6.6 MB/s | 7.7–8.1 MB/s | **1.24×** (three runs) |

Memory, from `bench.py --rss` (each mode alone in a fresh process; on Linux the peak is restarted when the work starts, so
the figure is the work's own growth of the process's resident set, not the interpreter and imports; 3 runs each):

| What | NumPy | Kernel |
|---|---|---|
| the signature, 100 docs × 1,500 words | +2.7 to +3.1 MB (peak 114.5 to 114.8 MB) | +0.0 MB (peak 117.3 to 117.7 MB) |
| the signature, 10 docs × 100,000 words (about 1M shingles) | +39.7 to +40.7 MB (peak 176.6 to 177.9 MB) | +0.0 MB (peak 138.7 to 138.8 MB) |
| the whole path, `PartSigner.add`, 100 docs × 1,500 words (2 runs) | peak 120.7 and 122.0 MB | peak 128.7 and 128.8 MB |

- NumPy's signature builds its hash values in blocks of 20,000 shingles × the hash count, so its extra memory grows with the
  document until it reaches that block size (about 40 MB at 128 hashes). The kernel reads the shingles and writes the
  signature and nothing else. On short documents the difference is a few MB, below the interpreter's own 110+ MB.
- The whole path is not lower with the kernel: its peak is about 7 MB higher here, from the library and its known-answer
  test, because the part's other work (normalisation, shingling, the spool) is the same Python in both. Do not quote the
  memory as a gain for the whole path.
- #2034 reports the Python heap of the signature call (3.53 MB to 0.08 MB, `tracemalloc`). That is a different quantity from
  the process's RSS above, and the two are not comparable. This table is the process figure.

- The signature is about 30% of the per-document path (profiled on English-like and Devanagari text). The rest is Python:
  the H1 key (regex and Unicode normalisation), the shingles, the digests and the spool writes. So the whole path gains
  about 1.24×, not 4×. Moving more of it to Rust is a separate, larger change (byte-identical Unicode and regex behaviour).
- NumPy's speed varied by about 2× between runs on a busy machine; the kernel's did not (it is compute-bound). On a busy
  machine the ratio was up to 7.7×. Quote 4.2× and 1.24×.
- **The run of record has MinHash off** (#1582: the clean stage took about 2.9× as long and a part peaked at 10 GB). This
  changes nothing for that run. It lowers the time cost of turning near-duplicate dedup back on. The memory is not
  touched: the kernel changes how a signature is computed, not what is held. I did not investigate where the 10 GB of
  #1582 goes (`PartSigner` now writes signatures and hashes to disk as it goes, so that figure may predate it).

## Use

```bash
python teams/01-data-a/dedup/minhash_native.py build --out <folder>      # needs rustc; prints the two variables
export MINHASH_NATIVE_LIB=<folder>/libminhash_kernel.so
export MINHASH_NATIVE_SHA256=<the sha256 build printed>
python teams/01-data-a/dedup/minhash_native.py check                     # loads it and runs the known-answer test
```

Every process of the run (clean-job workers, `minhash_overlap.py` workers) reads the two variables and loads the kernel
once: 130 to 200 ms in a fresh process, most of it NumPy's first import of its random module for the known-answer test.
The library is copied to a private temporary folder (306 KiB) and the copy is deleted as soon as it is loaded (on Windows,
where a loaded file cannot be deleted, at exit). Each process prints one line to stderr when it has loaded it. The sha256 belongs to the build (another `rustc` gives other bytes):
pin the one that is used. A run that needs the same library everywhere builds it once and copies it.

## What it refuses (an error, never a quiet fallback to NumPy)

- only one of the two variables, or a pin that is not 64 lowercase hex characters;
- a library whose sha256 is not the pin (the library that runs is a private copy of the bytes that were hashed);
- a file that is not a library, or a library of another interface version (`minhash_abi_version`);
- a library whose answers differ from the NumPy code's on the known-answer test run at load time (no shingles, one
  shingle, the extreme values, a document past NumPy's 20,000-shingle block, hash counts that are not a multiple of 4).

What does fall back, call by call, is an input the kernel does not take (not uint64, not contiguous, not aligned to 8 bytes,
not one-dimensional, mismatched parameter arrays, no hash functions): the NumPy code answers, with the same result or the same error as before. An array can be contiguous and still
not start on an 8-byte boundary (a `uint64` view into a byte buffer at an odd offset): Rust makes a `u64` slice from
the pointer, which is undefined behaviour when it is misaligned, so the wrapper checks it and the C function itself
returns status 3 for a misaligned pointer, before it reads or writes anything.

A pinned library is code that runs in the process; the sha256 and the known-answer test guard against the wrong file, not
against a malicious one that was pinned on purpose.

## Checks

`dedup/tests/test_minhash_native.py` (needs `rustc`, skips without it): the kernel equals NumPy for 90 document and
hash-count shapes plus the block boundaries and extreme values; the refusals above, with deliberately wrong kernels built
from changed sources; signing cleaned parts and a whole `minhash_overlap.py` job with worker processes give the same files
and outputs with and without the kernel. Not run: a real corpus, macOS or Windows (only Linux x86-64), an ARM machine.
