"""T3 (#892), check 2 (30 Nov): where do A7's and A7x's row masks differ, and by how much?

A7 (Sourav Dhar's bb78dd5e) holds a row of any Muon matrix (weights and momentum unchanged) when its gradient norm is at
most 1e-6 of the largest row of that matrix. A7x holds only exactly-zero rows of the MoE routers, with the gates
computed over the chosen experts, so a router row is exactly zero when no token chose that expert in the step. Both skip
an all-zero matrix (#919's guard).

For each pair (A7 against A7x, and A4b+A7 against A4b+A7x) this trains both arms on CPU from the same seed and data and
records, at every Muon step:
  - routers: per layer, the experts with no token (expert_load, logged every step), the rows each arm held, and every
    live row's gradient norm relative to its router's largest row (how close a live row came to A7's 1e-6 line);
  - every other matrix: the rows held, split into exactly-zero and nonzero gradients, with the relative norm of the
    held nonzero rows (quantiles);
  - the training loss of both arms;
and, at the end, compares the two arms' final weights matrix by matrix (relative difference), with the rows of the
KAS v2 head's tok_u split into "held by A7 at some step" and "never held".

    python teams/05-architecture/jobs/evidence/2026-11-29-router-balance/kaggle-1221/a7_a7x_shadow.py \\
        --tokenizer <p1536 tokenizer.json> --train-data <jsonl> --heldout-data <jsonl> --steps 60 --out <dir>

Dry run 2's model at full width and depth (176.4M parameters, 16 routed experts, top-2) in fp32 on CPU, 8 rows of
--seq-len positions per step (default 256): fewer tokens per step than dry run 2, so low-load experts are more common,
which makes it a harder test for A7's threshold. Writes <out>/<pair>/<arm>/ (the trainer's files), <out>/<pair>/steps_<arm>.jsonl
(every masked group at every step) and <out>/shadow_report.json.
"""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

TEAM = Path(__file__).resolve().parents[4]
REPO = TEAM.parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(REPO / "teams" / "07-infrastructure"))
import train_week2  # noqa: E402
from week2 import optim  # noqa: E402

PAIRS = {
    "A7_vs_A7x": {"A7": "guard_row_mask", "A7x": "guard_row_mask_exact"},
    "A4b+A7_vs_A4b+A7x": {"A4b+A7": "sample_window_bias_guard_mask", "A4b+A7x": "sample_window_bias_guard_mask_exact"},
}
N_EXP = 16


def quantiles(x):
    if x.numel() == 0:
        return None
    q = torch.quantile(x.double(), torch.tensor([0.0, 0.5, 0.99, 1.0], dtype=torch.double)).tolist()
    return {"min": q[0], "median": q[1], "p99": q[2], "max": q[3]}


def run_arm(arm_file, a, out, steps_file):
    step = {"n": 0}
    real_live_rows, real_step = optim.live_rows, optim.Muon.step
    log = open(steps_file, "w", encoding="utf8")

    def counting_step(self, *args, **kwargs):
        step["n"] += 1
        return real_step(self, *args, **kwargs)

    def recording_live_rows(grads, exact=False):
        live = real_live_rows(grads, exact)
        G = torch.stack(grads).float()
        norms = G.norm(dim=-1)                                       # [n, rows]
        rel = norms / norms.amax(dim=1, keepdim=True).clamp_min(1e-30)
        held = ~live[..., 0]
        zero = G.eq(0).all(dim=-1)
        rec = {"step": step["n"], "shape": list(G.shape[1:]), "n": G.shape[0], "exact": exact,
               "held": held.sum(dim=1).tolist(), "held_zero": (held & zero).sum(dim=1).tolist(),
               "held_nonzero": (held & ~zero).sum(dim=1).tolist()}
        if G.shape[1] == N_EXP:                                      # a router: keep every row
            rec["held_rows"] = [torch.nonzero(h).flatten().tolist() for h in held]
            rec["rel"] = rel.tolist()
        else:
            rec["held_nonzero_rel"] = quantiles(rel[held & ~zero])
            rec["live_rel_min"] = float(rel[live[..., 0] & ~zero].min()) if (live[..., 0] & ~zero).any() else None
            if G.shape[1] > 100000:                                  # tok_u: which units were held
                rec["held_rows"] = [torch.nonzero(h).flatten().tolist() for h in held]
        log.write(json.dumps(rec) + "\n")
        return live

    argv = ["train_week2.py", "--config", str(TEAM / "configs/arms/router_balance" / (arm_file + ".yaml")),
            "--runtime", str(a.runtime), "--tokenizer-release", "frozen-p1536", "--tokenizer", a.tokenizer,
            "--byte-table", str(REPO / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"),
            "--train-data", a.train_data, "--heldout-data", a.heldout_data, "--device", "cpu", "--seed", "1234",
            "--out", str(out), "--smoke", "--smoke-steps", "1221", "--stop-after", str(a.steps),
            "--smoke-seq-len", str(a.seq_len), "--smoke-batch-size", "8", "--expert-load-every", "1"]
    with patch.object(sys, "argv", argv), patch.object(optim, "live_rows", recording_live_rows), \
            patch.object(optim.Muon, "step", counting_step):
        train_week2.main()
    log.close()


def load_steps(path):
    return [json.loads(l) for l in open(path, encoding="utf8") if l.strip()]


def summarize_arm(recs, metrics):
    load = {r["step"]: r["expert_load"] for r in metrics if "expert_load" in r}
    loss = {r["step"]: r["loss_ntp"] for r in metrics if "loss_ntp" in r}
    s = {"muon_steps": max((r["step"] for r in recs), default=0), "router": {}, "other": {}, "loss_ntp": loss}
    idle = held = froze_live = missed = 0
    froze = []
    closest = []          # live (expert had tokens) router rows: the smallest relative norm seen, with its load
    for r in recs:
        if r["shape"][0] != N_EXP or r["step"] not in load:
            continue
        for layer, rows in enumerate(r["held_rows"]):
            ld = load[r["step"]][layer]
            no_tok = {e for e, n in enumerate(ld) if n == 0}
            h = set(rows)
            idle += len(no_tok)
            held += len(h)
            froze_live += len(h - no_tok)
            missed += len(no_tok - h)
            for e in sorted(h - no_tok):
                froze.append({"step": r["step"], "layer": layer + 1, "expert": e, "tokens": ld[e], "rel": r["rel"][layer][e]})
            for e, n in enumerate(ld):
                if n > 0:
                    closest.append((r["rel"][layer][e], n, r["step"], layer + 1, e))
    closest.sort()
    s["router"] = {"expert_layer_steps_with_no_token": idle, "rows_held": held,
                   "rows_held_but_expert_had_tokens": froze_live, "experts_with_no_token_not_held": missed,
                   "held_with_tokens": froze[:30],
                   "live_rows_closest_to_the_1e-6_line": [
                       {"rel": c[0], "tokens": c[1], "step": c[2], "layer": c[3], "expert": c[4]} for c in closest[:10]]}
    by = {}
    for r in recs:
        if r["shape"][0] == N_EXP:
            continue
        k = "x".join(map(str, r["shape"]))
        b = by.setdefault(k, {"steps": 0, "held": 0, "held_zero": 0, "held_nonzero": 0, "held_nonzero_rel_max": 0.0,
                              "live_rel_min": None, "rows_ever_held": set()})
        b["steps"] += 1
        b["held"] += sum(r["held"])
        b["held_zero"] += sum(r["held_zero"])
        b["held_nonzero"] += sum(r["held_nonzero"])
        if r.get("held_nonzero_rel"):
            b["held_nonzero_rel_max"] = max(b["held_nonzero_rel_max"], r["held_nonzero_rel"]["max"])
        if r.get("live_rel_min") is not None:
            b["live_rel_min"] = r["live_rel_min"] if b["live_rel_min"] is None else min(b["live_rel_min"], r["live_rel_min"])
        for rows in r.get("held_rows", []):
            b["rows_ever_held"].update(rows)
    for k, b in by.items():
        b["rows_ever_held"] = len(b["rows_ever_held"])
        b["held_per_step"] = b["held"] / max(b["steps"], 1)
    s["other"] = by
    return s


def tok_u_rows_ever_held(recs):
    rows = set()
    for r in recs:
        if r["shape"][0] > 100000:
            for h in r.get("held_rows", []):
                rows.update(h)
    return rows


def compare_weights(d1, d2, held_rows):
    a = torch.load(d1 / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    b = torch.load(d2 / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    out = {}
    for k in sorted(a):
        x, y = a[k].float(), b[k].float()
        if x.shape != y.shape or x.numel() == 0:
            continue
        rel = float((x - y).norm() / x.norm().clamp_min(1e-30))
        out[k] = rel
    top = dict(sorted(out.items(), key=lambda kv: -kv[1])[:12])
    res = {"largest_relative_differences": top,
           "median_relative_difference": float(torch.tensor(list(out.values())).median())}
    tk = [k for k in a if k.endswith("tok_u")]
    if tk:
        x, y = a[tk[0]].float(), b[tk[0]].float()
        mask = torch.zeros(x.shape[0], dtype=torch.bool)
        if held_rows:
            mask[torch.tensor(sorted(held_rows))] = True
        def part(m):
            return float((x[m] - y[m]).norm() / x[m].norm().clamp_min(1e-30)) if m.any() else None
        res["tok_u"] = {"name": tk[0], "rows": x.shape[0], "rows_held_by_the_A7_arm_at_some_step": int(mask.sum()),
                        "relative_difference_held_rows": part(mask), "relative_difference_never_held_rows": part(~mask)}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--train-data", required=True)
    p.add_argument("--heldout-data", required=True)
    p.add_argument("--runtime", default=str(TEAM / "configs/runtime.yaml"))
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--pairs", default=",".join(PAIRS))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    report = {"steps": a.steps, "seq_len": a.seq_len, "rows_per_step": 8, "device": "cpu", "dtype": "fp32", "seed": 1234}
    for pair in a.pairs.split(","):
        arms = PAIRS[pair]
        po = out / pair
        po.mkdir(parents=True, exist_ok=True)
        for arm, f in arms.items():
            if not (po / arm / "summary.json").exists():
                run_arm(f, a, po / arm, po / f"steps_{arm}.jsonl")
        (a7, a7x) = list(arms)
        sums = {}
        for arm in arms:
            metrics = [json.loads(l) for l in open(po / arm / "metrics.jsonl", encoding="utf8") if l.strip()]
            sums[arm] = summarize_arm(load_steps(po / f"steps_{arm}.jsonl"), metrics)
        l1, l2 = sums[a7]["loss_ntp"], sums[a7x]["loss_ntp"]
        common = sorted(set(l1) & set(l2))
        diffs = [abs(l1[s] - l2[s]) for s in common]
        for arm in arms:
            sums[arm]["loss_ntp"] = {s: v for s, v in sums[arm]["loss_ntp"].items() if s in (1, 2, 5, 10, 20, 30, 40, 50, 60) or s == max(common)}
        held = tok_u_rows_ever_held(load_steps(po / f"steps_{a7}.jsonl"))
        report[pair] = {"arms": arms, a7: sums[a7], a7x: sums[a7x],
                        "loss_difference": {"first_step_that_differs": next((s for s, d in zip(common, diffs) if d > 0), None),
                                            "max_abs": max(diffs) if diffs else None, "at_last_step": diffs[-1] if diffs else None,
                                            "mean_abs_last_10": sum(diffs[-10:]) / max(len(diffs[-10:]), 1)},
                        "final_weights": compare_weights(po / a7, po / a7x, held)}
        (out / "shadow_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf8")
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
