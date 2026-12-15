"""Wall time per cleaner rule on slices (no profiler overhead): python rule_times.py CLEAN_PY SLICE.parquet [...]"""
import hashlib, importlib.util, json, sys, time
from collections import defaultdict
import pyarrow.parquet as pq

spec = importlib.util.spec_from_file_location("c", sys.argv[1]); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
orig_run = c._run
for part in sys.argv[2:]:
    times = defaultdict(float)
    def timed(make):
        rid = c._ID[make]
        rule = make()
        def f(doc):
            t = time.perf_counter(); r = rule(doc); times[rid] += time.perf_counter() - t; return r
        return f
    wrapped = {}
    for rid0, make0 in list(c._RULE.items()):
        w = (lambda f: (lambda: f))(timed(make0))
        wrapped[make0] = w
        c._ID[w] = rid0
    def run(doc, *factories):
        return orig_run(doc, *(wrapped[m] for m in factories))
    c._run = run
    docs = pq.read_table(part).to_pylist()
    t0 = time.perf_counter()
    for d in docs:
        c.clean(d)
    total = time.perf_counter() - t0
    c._run = orig_run
    mb = sum(len(d["text"].encode()) for d in docs) / 1e6
    top = sorted(times.items(), key=lambda kv: -kv[1])[:6]
    print(json.dumps({"part": part.split("/")[-1], "MB": round(mb, 1), "total_s": round(total, 1),
                      "top": [(k, round(v, 1), f"{100 * v / total:.0f}%") for k, v in top]}))
