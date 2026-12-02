"""E5: LSH band shape against candidate pairs and recall, on a finished run's signatures (128 hashes, no new signing).

  python3 -I e5_lsh_shape.py <tree> <config json, relative to tree> <out json>

<tree> is this repository, or a copy of it holding the run's out/ folder; minhash_overlap.py is imported from it,
unchanged. For each shape (bands x rows), using the first bands * rows of the 128 hashes, main's band_pairs gives the
candidate pairs. The reference pairs are the run's own verified pairs at or above 0.80 / 0.85 / 0.90 word Jaccard (overlap_pairs.csv,
exact = False, both documents H1 representatives, as LSH sees them). Recall is the share of them each shape still
finds. Chance candidates (below 0.50) are the candidates minus the pairs at or above the 0.50 floor.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

tree, cfg_rel, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(tree / "teams/01-data-a/dedup"))
import minhash_overlap as mo  # main's module, unchanged

cfg = mo.load_config(str(tree / cfg_rel))
inputs, work, runout = tree / cfg["inputs"], tree / cfg["work"], tree / cfg["out"]
parts = mo.find_parts(inputs, cfg["splits"])
stems = [mo.part_stem(work, sp, pt) for sp, pt, _ in parts]
sha, sizes = [], []
for stem in stems:
    z = np.load(stem.with_suffix(".docs.npz"), allow_pickle=True)
    sha.append(z["sha"]); sizes.append(z["shingles"])
sha, sizes = np.concatenate(sha), np.concatenate(sizes)
N = len(sha)
_, inv, counts = np.unique(sha, return_inverse=True, return_counts=True)
order = np.argsort(inv, kind="stable")
first = order[np.r_[0, np.cumsum(counts)[:-1]]]
is_rep = first[inv] == np.arange(N)
eligible = (sizes > 0) & is_rep
sig_files = [s.with_suffix(".sig.npy") for s in stems]

pairs = pacsv.read_csv(runout / "overlap_pairs.csv", convert_options=pacsv.ConvertOptions(
    include_columns=["row_a", "row_b", "jaccard", "exact"], column_types={"exact": pa.string()}))
a, b = pairs["row_a"].to_numpy().astype(np.int64), pairs["row_b"].to_numpy().astype(np.int64)
j = pairs["jaccard"].to_numpy()
keep = ~pc.equal(pairs["exact"], "True").to_numpy(zero_copy_only=False) & is_rep[a] & is_rep[b]
pair_keys = np.minimum(a, b) * N + np.maximum(a, b)
floor_pairs = int(keep.sum())
ref = {t: np.unique(pair_keys[keep & (j >= t)]) for t in (0.80, 0.85, 0.90)}

res = {"documents": int(N), "eligible": int(eligible.sum()), "pairs_at_or_above_0.50_representatives": floor_pairs,
       "reference_pairs": {f"{t:.2f}": int(len(v)) for t, v in ref.items()}, "shapes": {}}
for bands, rows in ((32, 4), (25, 5), (21, 6), (16, 8), (8, 16)):   # uses the first bands * rows of the 128 hashes
    t0 = time.time()
    keys, stats = mo.band_pairs(sig_files, N, bands, rows, eligible, cfg["max_bucket"])
    res["shapes"][f"{bands}x{rows}"] = {
        "seconds": round(time.time() - t0, 1), "candidate_pairs": int(len(keys)),
        "recall": {f"{t:.2f}": round(float(np.isin(v, keys).mean()) if len(v) else 1.0, 4) for t, v in ref.items()},
        "theory_found_at": {f"{x:.2f}": round(1 - (1 - x ** rows) ** bands, 4) for x in (0.5, 0.8, 0.85, 0.9)},
        "theory_chance_at_0.10": float(f"{1 - (1 - 0.1 ** rows) ** bands:.3g}"),
        "largest_bucket": stats["largest_bucket"]}
    print(bands, rows, res["shapes"][f"{bands}x{rows}"], flush=True)
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
