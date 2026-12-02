"""E1 and E3: the LSH stage of minhash_overlap.py three ways, on a finished run's work/ signatures, with the same
candidate pairs required of each.

  python3 -I e1_e3_bands.py <tree> <config json, relative to tree> main            <out json>
  python3 -I e1_e3_bands.py <tree> <config json, relative to tree> ranges <K>      <out json>   (option 1)
  python3 -I e1_e3_bands.py <tree> <config json, relative to tree> spill <P>       <out json>   (option 3)

<tree> is this repository, or a copy of it holding the run's out/ folder; minhash_overlap.py is imported from it,
unchanged, and its main() is not run.
main    main's band_pairs, unchanged: every eligible document's band key in memory at once, per band.
ranges  option 1: K passes; pass k streams every signature file part by part and keeps only the band keys with
        key % K == k, then finds the buckets among them. Memory per pass is about 16 B x eligible / K.
spill   option 3: for each band, one stream of the signature files writes (key, row) to P files on disk by key
        range; each file is then sorted in memory and its buckets found. Memory is about 16 B x eligible / P; disk is
        16 B x eligible per band.
All three keep main's bucket rules (pairs inside a bucket, star edges above max_bucket) and return int64 a*N+b keys.
The result records the time, the peak owned memory of this process above its level before the stage (footprint.read:
the physical footprint on macOS, RssAnon on Linux; sampled every 0.05 s), the candidate pairs, and whether they equal
main's (mode main saves them next to the output as e1_main.keys.npy).
"""
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np


class Ctx:
    """What the LSH stage needs: the signature files (hash-major, hashes x docs), each file's first row, the eligible
    documents (non-empty H1 representatives, as main bands), the band shape and main's mix function."""

    def __init__(self, sig_files, offsets, eligible, bands, rows, max_bucket, mix):
        self.sig_files, self.offsets, self.eligible = sig_files, offsets, eligible
        self.N, self.bands, self.r, self.max_bucket, self.mix = len(eligible), bands, rows, max_bucket, mix


def load_ctx(tree, cfg_rel):
    """(Ctx, minhash_overlap module) for a finished run, built as minhash_overlap.main() builds them."""
    sys.path.insert(0, str(tree / "teams/01-data-a/dedup"))
    import minhash_overlap as mo
    cfg = mo.load_config(str(tree / cfg_rel))
    inputs, work = tree / cfg["inputs"], tree / cfg["work"]
    stems = [mo.part_stem(work, sp, pt) for sp, pt, _ in mo.find_parts(inputs, cfg["splits"])]
    sha, sizes = [], []
    for stem in stems:
        z = np.load(stem.with_suffix(".docs.npz"), allow_pickle=True)
        sha.append(z["sha"]); sizes.append(z["shingles"])
    sha, sizes = np.concatenate(sha), np.concatenate(sizes)
    N = len(sha)
    _, inv, counts = np.unique(sha, return_inverse=True, return_counts=True)      # as main(): H1 groups
    order = np.argsort(inv, kind="stable")
    first = order[np.r_[0, np.cumsum(counts)[:-1]]]
    eligible = (sizes > 0) & (first[inv] == np.arange(N))
    sig_files = [s.with_suffix(".sig.npy") for s in stems]
    offsets = np.r_[0, np.cumsum([np.load(f, mmap_mode="r").shape[1] for f in sig_files])]
    assert offsets[-1] == N
    return Ctx(sig_files, offsets, eligible, cfg["bands"], cfg["hashes"] // cfg["bands"], cfg["max_bucket"], mo.mix), mo


def band_hash(ctx, v):
    h = np.zeros(len(v), np.uint64)
    with np.errstate(over="ignore"):
        for j in range(ctx.r):
            h = ctx.mix(h ^ v[:, j].astype(np.uint64) ^ np.uint64(j + 1) * np.uint64(0x9E3779B97F4A7C15))
    return h


def stream(ctx, band):
    """(keys, rows) of the eligible documents for one band, one signature file at a time."""
    cols = slice(band * ctx.r, (band + 1) * ctx.r)
    for f, lo in zip(ctx.sig_files, ctx.offsets[:-1]):
        m = np.load(f, mmap_mode="r")
        v = np.array(m[cols, :]).T
        del m
        rows = np.arange(lo, lo + len(v))
        keep = ctx.eligible[rows]
        yield band_hash(ctx, v)[keep], rows[keep]


def bucket_pairs(ctx, h, members, keys, stats):
    """main's bucket rules on one set of (key, row): pairs inside each bucket, star edges above max_bucket."""
    o = np.argsort(h, kind="stable")
    hs, mem = h[o], members[o]
    if not len(hs):
        return
    starts = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]])
    sz = np.diff(np.r_[starts, len(hs)])
    multi = sz >= 2
    stats["buckets_2_or_more"] += int(multi.sum())
    for size in np.unique(sz[multi]):
        st = starts[sz == size]
        grp = mem[st[:, None] + np.arange(size)[None, :]]
        grp.sort(axis=1)
        if size > ctx.max_bucket:
            a, b = np.repeat(grp[:, 0], size - 1), grp[:, 1:].ravel()
        else:
            iu, ju = np.triu_indices(size, 1)
            a, b = grp[:, iu].ravel(), grp[:, ju].ravel()
        keys.append(np.unique(a.astype(np.int64) * ctx.N + b.astype(np.int64)))
    if len(keys) > 64:
        keys[:] = [np.unique(np.concatenate(keys))]


def run_ranges(ctx, K):
    keys, stats = [], {"buckets_2_or_more": 0}
    for k in range(K):
        for band in range(ctx.bands):
            hk, rk = [], []
            for h, rows in stream(ctx, band):
                sel = (h % np.uint64(K)) == np.uint64(k)
                hk.append(h[sel]); rk.append(rows[sel])
            bucket_pairs(ctx, np.concatenate(hk), np.concatenate(rk), keys, stats)
    return (np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)), stats


def run_spill(ctx, P, tmpdir):
    keys, stats = [], {"buckets_2_or_more": 0, "disk_bytes_written": 0}
    with tempfile.TemporaryDirectory(dir=tmpdir) as tmp:
        for band in range(ctx.bands):
            files = [open(Path(tmp) / f"b{band}_p{p}.bin", "wb") for p in range(P)]
            for h, rows in stream(ctx, band):
                p_of = (h >> np.uint64(56)).astype(np.int64) * P // 256          # key range, top 8 bits
                for p in np.unique(p_of):
                    s = p_of == p
                    rec = np.empty((int(s.sum()), 2), np.uint64)
                    rec[:, 0], rec[:, 1] = h[s], rows[s].astype(np.uint64)
                    files[p].write(rec.tobytes()); stats["disk_bytes_written"] += rec.nbytes
            for fh in files:
                fh.close()
            for p in range(P):
                fp = Path(tmp) / f"b{band}_p{p}.bin"
                rec = np.fromfile(fp, dtype=np.uint64).reshape(-1, 2)
                fp.unlink()
                bucket_pairs(ctx, rec[:, 0], rec[:, 1].astype(np.int64), keys, stats)
    return (np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)), stats


def main(argv):
    tree, cfg_rel, mode = Path(argv[0]).resolve(), argv[1], argv[2]
    arg = int(argv[3]) if mode in ("ranges", "spill") else None
    out = Path(argv[-1])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import footprint
    ctx, mo = load_ctx(tree, cfg_rel)
    peak, stop = [0], threading.Event()

    def sampler():
        while not stop.is_set():
            peak[0] = max(peak[0], footprint.read(os.getpid())[1])
            time.sleep(0.05)

    base = footprint.read(os.getpid())[1]
    th = threading.Thread(target=sampler, daemon=True); th.start()
    t0 = time.time()
    if mode == "main":
        keys, stats = mo.band_pairs(ctx.sig_files, ctx.N, ctx.bands, ctx.r, ctx.eligible, ctx.max_bucket)
    elif mode == "ranges":
        keys, stats = run_ranges(ctx, arg)
    else:
        keys, stats = run_spill(ctx, arg, out.parent)
    secs = time.time() - t0
    stop.set(); th.join()
    res = {"mode": mode, "arg": arg, "documents": int(ctx.N), "eligible": int(ctx.eligible.sum()),
           "seconds": round(secs, 2), "peak_footprint_above_start_mib": round((peak[0] - base) / 2**20, 1),
           "candidate_pairs": int(len(keys)), "candidate_pairs_mib": round(keys.nbytes / 2**20, 1), "stats": stats}
    main_keys = out.parent / "e1_main.keys.npy"
    if mode == "main":
        np.save(main_keys, keys)
    else:
        res["identical_to_main"] = bool(main_keys.exists() and np.array_equal(np.load(main_keys), keys))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1:])
