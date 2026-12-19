"""RL capacity report, the parts that need no GPU (review 92ed8006).

  capacity.py inventory --manifests manifests/ --out capacity_inventory.json
  capacity.py forecast  --target-learner-tokens 702e9 --tokens-per-sequence 4096 --kept-per-visit 4 --passes 2 --visits 4 [--eligible-tasks N] [--out F]
  capacity.py measure   ...   NOT run here: difficulty, generation throughput, verifier CPU time and acceptance need a served checkpoint and a GPU. The report keeps them as null, never as guesses.

inventory counts what the recorded manifests say, with the distinctions that matter: recorded, training candidates (after exclusions), held-out (never trained on), reserved (not admitted).
Only `training_candidates` can feed RL; held-out and reserved rows are listed and counted as 0 for capacity. forecast turns a learner-token target and explicit assumptions into the number of DISTINCT
eligible tasks needed: ceil(target / (tokens per sequence x kept completions per visit x passes x visits per task)). Unknown quantities stay null.
"""
import argparse
import json
import sys
from pathlib import Path

UNKNOWN = None


def inventory(manifests_dir):
    d = json.loads((Path(manifests_dir) / "rl_data_v1_close.json").read_text(encoding="utf-8"))
    rows = []
    for name, p in sorted(d["parts"].items()):
        kind = "heldout" if "heldout" in name or "never in RL" in str(p.get("status", "")) else ("reserved" if "reserved_tasks" in p or str(p.get("status", "")).startswith("reserved") else "pool")
        recorded = p.get("pool_tasks", p.get("reserved_tasks", p.get("tasks")))
        if kind == "pool" and "train_pool_tasks" not in p:
            raise ValueError(f"{name}: a pool part needs train_pool_tasks (a missing count is not zero training candidates)")
        cand = p.get("train_pool_tasks", 0) if kind == "pool" else 0
        rows.append({"part": name, "set": p["set"], "kind": kind, "recorded_tasks": recorded, "training_candidates": cand, "status": p.get("status"),
                     "distinct_parents": UNKNOWN, "verified_tasks": UNKNOWN, "context_qualified": UNKNOWN, "difficulty_distribution": UNKNOWN})
    top = Path(manifests_dir) / "rl_code_topup_cf_v1.json"
    if top.is_file():
        t = json.loads(top.read_text(encoding="utf-8"))
        rows.append({"part": "topup", "set": t["name"], "kind": "proposed", "recorded_tasks": t["tasks"], "training_candidates": 0, "status": t.get("status"),
                     "distinct_parents": UNKNOWN, "verified_tasks": UNKNOWN, "context_qualified": UNKNOWN, "difficulty_distribution": UNKNOWN})
    return {"schema": "era-rl-capacity-inventory/1", "rows": rows, "training_candidates": sum(r["training_candidates"] for r in rows), "note": "a recorded count is not a census; unknown fields are null"}


def forecast(target_learner_tokens, tokens_per_sequence, kept_per_visit, passes, visits, eligible_tasks=None):
    for k, v in (("target", target_learner_tokens), ("tokens_per_sequence", tokens_per_sequence), ("kept_per_visit", kept_per_visit), ("passes", passes), ("visits", visits)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
            raise ValueError(f"{k} must be a positive number, got {v!r}")
    per_task = tokens_per_sequence * kept_per_visit * passes * visits
    need = -(-int(target_learner_tokens) // int(per_task))
    out = {"assumptions": {"target_learner_tokens": int(target_learner_tokens), "tokens_per_sequence": tokens_per_sequence, "kept_per_visit": kept_per_visit, "passes": passes, "visits_per_task": visits},
           "learner_tokens_per_distinct_task": int(per_task), "distinct_tasks_required": need, "eligible_tasks": eligible_tasks, "capacity_learner_tokens": None, "covered_fraction": None}
    if eligible_tasks is not None:
        out["capacity_learner_tokens"] = int(eligible_tasks * per_task)
        out["covered_fraction"] = round(min(1.0, eligible_tasks * per_task / target_learner_tokens), 6)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inventory")
    i.add_argument("--manifests", required=True)
    i.add_argument("--out")
    f = sub.add_parser("forecast")
    f.add_argument("--target-learner-tokens", type=float, required=True)
    f.add_argument("--tokens-per-sequence", type=float, required=True)
    f.add_argument("--kept-per-visit", type=float, required=True)
    f.add_argument("--passes", type=float, required=True)
    f.add_argument("--visits", type=float, required=True)
    f.add_argument("--eligible-tasks", type=int)
    f.add_argument("--out")
    sub.add_parser("measure")
    a = ap.parse_args(argv)
    if a.cmd == "measure":
        print("capacity measure needs a served checkpoint and a GPU: not available here; no number is invented", file=sys.stderr)
        return 3
    res = inventory(a.manifests) if a.cmd == "inventory" else forecast(a.target_learner_tokens, a.tokens_per_sequence, a.kept_per_visit, a.passes, a.visits, a.eligible_tasks)
    text = json.dumps(res, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
