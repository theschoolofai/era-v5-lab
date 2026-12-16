"""TDD performance, memory, parity, and fallback tests for MixtureLoader 0/1 subset-sum DP."""
import importlib.util
import os
import random
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

MIXTURE_DIR = Path(__file__).resolve().parents[1] / "dataio" / "mixture"
LOADER_PATH = MIXTURE_DIR / "loader.py"


def _py_subset_sum_dp(sizes: list[int], cap: int) -> list[int]:
    if cap <= 0 or not sizes:
        return []
    mask = (1 << (cap + 1)) - 1
    reach = [1]
    for s in sizes:
        reach.append((reach[-1] | (reach[-1] << s)) & mask)
    t = reach[-1].bit_length() - 1
    chosen = []
    for j in range(len(sizes), 0, -1):
        if not (reach[j - 1] >> t) & 1:
            chosen.append(j - 1)
            t -= sizes[j - 1]
    return chosen


def test_subset_sum_dp_parity_random_sizes_and_caps():
    """Exact parity (including tie-break index order) against the Python DP across edge cases and random inputs."""
    import mixture_dp_rs as _dp_rs

    edge_cases = [
        ([], 0),
        ([], 10),
        ([1, 2, 3], 0),
        ([0, 0, 5], 0),
        ([0, 0, 5], 5),
        ([0, 64, 128, 0], 192),
        ([100], 99),
        ([100], 100),
        ([500, 500], 400),
        ([100, 200, 300], 350),
        ([1, 2, 4, 8], 15),
        ([1, 2, 4, 8], 16),
        ([10, 10, 10, 10], 20),  # duplicate sizes: tie-breaking must match Python
    ]
    # Exercise 64-bit word boundaries (word_shift == 0, bit_shift == 0, and last_mask edges).
    for cap in (1, 62, 63, 64, 65, 127, 128, 129, 255, 256, 257):
        edge_cases.append(([1, 63, 64, 65, 128, 200], cap))
        edge_cases.append(([cap, cap + 1], cap))

    for sizes, cap in edge_cases:
        assert _dp_rs.subset_sum_dp_rs(sizes, cap) == _py_subset_sum_dp(sizes, cap), (sizes, cap)

    rng = random.Random(2037)
    for _ in range(1000):
        n = rng.randint(0, 80)
        cap = rng.choice([
            rng.randint(0, 150),
            rng.randint(151, 2048),
            rng.randint(2049, 16384),
        ])
        mode = rng.randint(0, 3)
        if mode == 0:
            sizes = [rng.randint(0, 16) for _ in range(n)]
        elif mode == 1:
            sizes = [rng.randint(1, max(1, cap + 64)) for _ in range(n)]
        elif mode == 2:
            sizes = [rng.choice([0, 1, 63, 64, 65, 128, 256, 512]) for _ in range(n)]
        else:
            sizes = [rng.randint(256, 4096) for _ in range(n)]
        assert _dp_rs.subset_sum_dp_rs(sizes, cap) == _py_subset_sum_dp(sizes, cap), (
            f"parity mismatch for n={n}, cap={cap}, sizes={sizes[:10]}..."
        )


def test_unbuilt_namespace_folder_falls_back_to_python():
    """When mixture_dp_rs is not built, importing it from dataio/mixture/ must not break loader.py."""
    script = f"""
import importlib.util
import sys
import types
from pathlib import Path

mixture_dir = Path({str(MIXTURE_DIR)!r})
team_dir = mixture_dir.parent.parent

# Simulate an environment where mixture_dp_rs is NOT installed in site-packages,
# while dataio/mixture/ IS on sys.path (e.g. running from dataio/mixture/).
sys.path = [p for p in sys.path if "site-packages" not in p]
sys.path.insert(0, str(mixture_dir))
sys.path.insert(1, str(team_dir))

import mixture_dp_rs as ns_mod
assert getattr(ns_mod, "__file__", None) is None, f"expected namespace package, got {{ns_mod}}"
assert not hasattr(ns_mod, "subset_sum_dp_rs")

# Stub optional heavy/external deps so loader.py's import block executes cleanly in any test env.
for name in ("numpy", "torch"):
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)
for sub in (
    "dataio",
    "dataio.loader",
    "dataio.mixture",
    "dataio.mixture.config",
    "dataio.mixture.fim",
    "dataio.mixture.droplist",
    "dataio.mixture.shards",
):
    mod = types.ModuleType(sub)
    for attr in (
        "open_shard", "ON_EXHAUSTED", "refuse_sft_records", "BOUND_KEYS", "CAP_KEYS",
        "CONFIG_KEYS", "FIM_KEYS", "CONFIG_REQUIRED", "ON_VIOLATION", "SHARD_KEYS",
        "SHARD_OPTIONAL", "_leaves", "check_keys", "load_config", "mix_tree",
        "pack_sources", "pack_weights", "read_byte_table", "read_packing",
        "read_sources_file", "read_weights", "resolve_path", "index_cache_setting",
        "apply_drop_list", "cache_key", "catalog_sha256", "doc_tables",
        "load_cached", "manifest_sha256", "mapped", "read_shards",
    ):
        setattr(mod, attr, object())
    sys.modules[sub] = mod

spec = importlib.util.spec_from_file_location("loader_ns_check", {str(LOADER_PATH)!r})
loader_mod = importlib.util.module_from_spec(spec)
sys.modules["loader_ns_check"] = loader_mod
spec.loader.exec_module(loader_mod)
assert loader_mod._dp_rs is None, f"expected _dp_rs to fall back to None, got {{loader_mod._dp_rs}}"

# Also verify MixtureLoader._choose executes the Python DP fallback cleanly when _dp_rs is None.
stub_loader = object.__new__(loader_mod.MixtureLoader)
stub_loader.max_wait = 10
stub_loader._capped_groups = set()
stub_loader._fill = lambda plan, L, g, tokens: None
stub_loader._budget = lambda plan, n, stage, g: 350
pool = [
    loader_mod.Window(pack=0, start=0, length=100, doc=0, offset=0, pooled_at=0),
    loader_mod.Window(pack=0, start=100, length=200, doc=1, offset=0, pooled_at=0),
    loader_mod.Window(pack=0, start=300, length=300, doc=2, offset=0, pooled_at=0),
]
plan = loader_mod.Plan(n=0, rows=0, pulled_tokens=[0], placed_tokens=[0], pools={{0: pool}})
stage = loader_mod.Stage(from_batch=0, seq_len=512, rows=4)
chosen = stub_loader._choose(plan, 0, stage, 0)
assert sum(pool[i].length for i in chosen) == 300, f"unexpected fallback choice: {{chosen}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "G6_MIXTURE_DP_RS": "1"},
    )
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_python_dp_is_default_even_when_built():
    """Python DP must remain the default unless G6_MIXTURE_DP_RS=1 is explicitly opted in."""
    script = f"""
import importlib.util
import os
import sys
import types

import mixture_dp_rs
assert callable(getattr(mixture_dp_rs, "subset_sum_dp_rs", None))

for name in ("numpy", "torch"):
    if name not in sys.modules:
        sys.modules[name] = types.ModuleType(name)
for sub in (
    "dataio",
    "dataio.loader",
    "dataio.mixture",
    "dataio.mixture.config",
    "dataio.mixture.fim",
    "dataio.mixture.droplist",
    "dataio.mixture.shards",
):
    mod = types.ModuleType(sub)
    for attr in (
        "open_shard", "ON_EXHAUSTED", "refuse_sft_records", "BOUND_KEYS", "CAP_KEYS",
        "CONFIG_KEYS", "FIM_KEYS", "CONFIG_REQUIRED", "ON_VIOLATION", "SHARD_KEYS",
        "SHARD_OPTIONAL", "_leaves", "check_keys", "load_config", "mix_tree",
        "pack_sources", "pack_weights", "read_byte_table", "read_packing",
        "read_sources_file", "read_weights", "resolve_path", "index_cache_setting",
        "apply_drop_list", "cache_key", "catalog_sha256", "doc_tables",
        "load_cached", "manifest_sha256", "mapped", "read_shards",
    ):
        setattr(mod, attr, object())
    sys.modules[sub] = mod

def load_fresh(tag):
    spec = importlib.util.spec_from_file_location(tag, {str(LOADER_PATH)!r})
    m = importlib.util.module_from_spec(spec)
    sys.modules[tag] = m
    spec.loader.exec_module(m)
    return m

os.environ.pop("G6_MIXTURE_DP_RS", None)
assert load_fresh("loader_default_check")._dp_rs is None

os.environ["G6_MIXTURE_DP_RS"] = "1"
assert load_fresh("loader_optin_check")._dp_rs is mixture_dp_rs
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_subset_sum_dp_parity_speed_and_memory():
    """2,000 calls with cap=32768, 64 windows must complete in < 0.25s and < 0.1 MB Python heap."""
    import mixture_dp_rs as _dp_rs

    rng = random.Random(42)
    cases = [([rng.randint(256, 2048) for _ in range(64)], 32768) for _ in range(200)]

    # Exact parity on diverse edge cases.
    for sizes, cap in cases[:20] + [([100, 200, 300], 350), ([500, 500], 400), ([1, 2, 4, 8], 15)]:
        assert _dp_rs.subset_sum_dp_rs(sizes, cap) == _py_subset_sum_dp(sizes, cap)

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(10):
        for sizes, cap in cases:
            _dp_rs.subset_sum_dp_rs(sizes, cap)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak / (1024.0 * 1024.0)

    assert elapsed < 0.25, f"subset_sum_dp_rs too slow: {elapsed:.4f}s (expected < 0.25s)"
    assert peak_mb < 0.1, f"subset_sum_dp_rs Python heap too high: {peak_mb:.2f} MB"
