"""Time batch_composition (metrics_logger/composition.py) of two checkouts, alternating: 20,000 calls each, twice.

    python3 -I -B teams/08-monitoring/jobs/2026-12-15-indic-share-translated/timing_batch_composition.py MAIN_ROOT BRANCH_ROOT

The batch has 25 packs, one document entry each: the 5 non-Indic lanes of the production weights and 20 Indic packs.
"""
import importlib.util
import sys
import time

LANES = [("en-web", "english"), ("code-go", "code"), ("cadj-commits", "code-adjacent"), ("math-web", "math"),
         ("sci-pdf", "science")]
INDIC = ([f"ind-{lang}-fw2" for lang in "hi gu bn mr ml or kn te ta sa".split()]
         + [f"ind-{lang}-sangraha-s" for lang in "hi kn te ta".split()]
         + [f"ind-{lang}-sangraha-v" for lang in "hi bn mr kn te ta".split()])
DOCS = [{"pack": p, "domain": d, "tokens": 600 + i, "bytes": 2000 + i}
        for i, (p, d) in enumerate(LANES + [(p, "indic") for p in INDIC])]


def load(root):
    path = f"{root}/teams/08-monitoring/metrics_logger/composition.py"
    spec = importlib.util.spec_from_file_location("composition", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    mods = {"main": load(sys.argv[1]), "branch": load(sys.argv[2])}
    for rep in (1, 2):
        for name, module in mods.items():
            t = time.perf_counter()
            for _ in range(20000):
                module.batch_composition(DOCS)
            dt = time.perf_counter() - t
            print(f"{name:6} run {rep}: 20,000 calls on {len(DOCS)} packs: {dt:.3f} s "
                  f"({dt / 20000 * 1e6:.1f} us per batch)")


if __name__ == "__main__":
    main()
