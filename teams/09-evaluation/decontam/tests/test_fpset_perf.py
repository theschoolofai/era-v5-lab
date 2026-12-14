"""TDD performance and memory tests for fpset.Fingerprints."""
import json
import sys
import time
import tracemalloc
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fpset  # noqa: E402


def _build_synthetic_set(root: Path, n_items: int = 8000) -> tuple[Path, list[str]]:
    set_dir = root / "fpset_bench"
    bm_dir = set_dir / "bench_bm"
    bm_dir.mkdir(parents=True)
    lengths = (8, 9, 10, 12)
    shards = {str(n): [f"n{n}-0.tsv"] for n in lengths}

    vocab = [f"tok{i}" for i in range(500)]
    docs = []
    for n in lengths:
        lines = []
        for idx in range(n_items):
            words = [vocab[(idx * 7 + j) % len(vocab)] for j in range(n + 2)]
            if n == 8 and idx < 200:
                docs.append(" ".join(words))
            hs = [fpset.gram_hash(words[k:k + n]) for k in range(3)]
            lines.append(f"bench_bm/{idx}\t" + " ".join(hs))
        (bm_dir / f"n{n}-0.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (bm_dir / "MANIFEST.json").write_text(json.dumps({"shards": shards}), encoding="utf-8")
    (set_dir / "MANIFEST.json").write_text(
        json.dumps({
            "normalize_id": "g9-v2",
            "set_sha256": "0" * 64,
            "benchmarks": {"bench_bm": {"tags": [], "shards": shards}},
        }),
        encoding="utf-8",
    )
    return set_dir, docs


def test_fpset_load_and_check_speed_and_memory(tmp_path):
    """Loading 96k hashes + checking 400 docs must beat Python baseline in speed and heap."""
    set_dir, sample_docs = _build_synthetic_set(tmp_path, n_items=8000)
    filler = " ".join(f"w{k}" for k in range(350))
    docs = [f"{sample_docs[i % len(sample_docs)]} {filler}" for i in range(400)]

    t0 = time.perf_counter()
    fp = fpset.Fingerprints(set_dir, verify=False)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    for d in docs:
        fp.check(d)
    t_check = time.perf_counter() - t1

    tracemalloc.start()
    fp_mem = fpset.Fingerprints(set_dir, verify=False)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del fp_mem
    peak_mb = peak / (1024.0 * 1024.0)

    assert t_load < 0.03, f"Fingerprints load too slow: {t_load:.4f}s (expected < 0.03s)"
    assert t_load + t_check < 0.85, f"Fingerprints load+check too slow: {t_load + t_check:.4f}s"
    assert peak_mb < 1.0, f"Fingerprints Python heap too high: {peak_mb:.2f} MB (expected < 1.0 MB)"
