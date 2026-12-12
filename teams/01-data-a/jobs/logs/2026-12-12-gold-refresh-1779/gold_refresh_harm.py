"""Gold harm of one cleaner on math-finemath and sci-finepdfs, with a chosen gold folder. IDs and counts only.

    python3 -I gold_refresh_harm.py --repo <repo> --cleaner <clean.py> --gold-dir <gold folder> --pack math-finemath=<parquet> --pack sci-finepdfs=<parquet> --out <json>

The per-pack loop of teams/01-data-a/jobs/logs/2026-12-07-v15-preflight/harm_v1_4_v1_5.py (every rule of the pack alone and
clean() on the gold documents, with main's harmtest/harm_test.py), for the given packs and gold folder only. Both packs are
Team 1's, so the Indic engine does not run. Prints one block per pack; writes the full result to --out.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from fractions import Fraction
from pathlib import Path


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--cleaner", type=Path, required=True)
    ap.add_argument("--gold-dir", type=Path, required=True)
    ap.add_argument("--pack", action="append", required=True, help="pack_id=parquet")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.perf_counter()
    harm = a.repo / "teams/01-data-a/harmtest"
    sys.path.insert(0, str(harm))
    import harm_test as ht
    c = load("cleaner_under_test", a.cleaner)
    disabled = getattr(c, "DISABLED_RULES", frozenset())
    report = {"cleaner_sha256": sha(a.cleaner), "harm_test_sha256": sha(ht.__file__), "limit_percent": 1, "packs": {}}
    print(f"cleaner sha256 {report['cleaner_sha256']}\nharm_test.py sha256 {report['harm_test_sha256']}")
    for spec in a.pack:
        pack, parquet = spec.split("=", 1)
        gold = a.gold_dir / f"{pack}_gold.csv"
        ids = ht.read_gold(gold)
        docs = ht.read_pack_docs(Path(parquet), ids)
        for doc in docs.values():
            doc["pack_id"] = pack
        family = c._FAMILY[pack]
        factories = (*c._PIPELINES[family], c._shared_f1_rule, *c._SHARED)
        rules = [(c._ID[f], f()) for f in factories if pack in c.SCOPE[c._ID[f]] and c._ID[f] not in disabled]
        alone = [ht._result(rid, ht.run_rule(fn, docs, 5), len(docs), Fraction(1)) for rid, fn in rules]
        pipe = ht._result("clean()", ht.run_rule(c.clean, docs, 5), len(docs), Fraction(1))
        status = ("ERROR" if any(r["result"] == "ERROR" for r in alone + [pipe])
                  else "FAIL" if any(r["result"] != "PASS" for r in alone + [pipe]) else "PASS")
        limit = max(1, len(docs) // 100)
        touched = [r for r in alone if r["changed"] or r["dropped"] or r["errors"]]
        report["packs"][pack] = {"gold_sha256": sha(gold), "pack_sha256": sha(parquet), "gold_count": len(docs),
                                 "limit": limit, "status": status, "clean": pipe, "rules_alone": alone}
        print(f"\n{pack}: gold {len(docs)} documents, limit {limit}, gold sha256 {sha(gold)[:16]}")
        print(f"  clean(): changed {pipe['changed']}, dropped {pipe['dropped']}, errors {pipe['errors']}, "
              f"{pipe['result']}: {', '.join(pipe['affected_ids'])}")
        for r in touched:
            print(f"  {r['rule']} alone: changed {r['changed']}, dropped {r['dropped']}, errors {r['errors']}, "
                  f"{r['result']}: {', '.join(r['affected_ids'])}")
        print(f"  rules alone: {len(alone)} run, {sum(r['result'] == 'PASS' for r in alone)} pass; status {status}")
    a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"\nseconds: {time.perf_counter() - t0:.1f}")


if __name__ == "__main__":
    main()
