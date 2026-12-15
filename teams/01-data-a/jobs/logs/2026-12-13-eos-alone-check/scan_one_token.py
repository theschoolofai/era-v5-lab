"""Count documents of one token (an index step of 1: the EOS alone) in every .idx.npy under the folders given, and time the
new check (np.flatnonzero(np.diff(idx) == 1)) on the largest index. Reads only; writes nothing."""
import glob, json, sys, time
import numpy as np

files = docs = ones = 0
largest = None
for root in sys.argv[1:]:
    for f in sorted(glob.glob(f"{root}/**/*.idx.npy", recursive=True)):
        idx = np.load(f, allow_pickle=False)
        d = np.diff(idx)
        k = int((d == 1).sum())
        files, docs, ones = files + 1, docs + len(d), ones + k
        if k:
            print(json.dumps({"one_token_documents": k, "file": f}))
        if largest is None or len(idx) > len(largest[1]):
            largest = (f, idx)
print(json.dumps({"folders": len(sys.argv) - 1, "index_files": files, "documents": docs, "one_token_documents": ones}))
f, idx = largest
reps = 200
t = time.perf_counter()
for _ in range(reps):
    np.flatnonzero(np.diff(idx) == 1)
ms = (time.perf_counter() - t) / reps * 1e3
print(json.dumps({"largest_index": f.rsplit("/", 1)[-1], "documents": len(idx) - 1, "new_check_ms": round(ms, 3)}))
