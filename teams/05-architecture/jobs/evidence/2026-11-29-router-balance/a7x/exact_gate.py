"""python exact_gate.py  (writes exact_gate.jsonl here; a few minutes on a laptop CPU)

model.moe.gate_over_chosen at dry run 2's MoE shape (width 512, 16 experts, top-2, 1 shared, expert width 768),
2,048 tokens. Expert 3 is chosen by no token; expert 5 by exactly one (p about 0.36). For the switch off and on, in fp32
and under bf16 autocast: the largest difference in the MoE output, whether expert 3's router row is exactly zero, and
expert 5's router row relative to the largest row.
"""
import json
import sys
from pathlib import Path

import torch

HARNESS = Path(__file__).resolve().parents[4] / "harness"   # teams/05-architecture/harness
sys.path.insert(0, str(HARNESS))
from week2.model import MoE  # noqa: E402


def run(goc, autocast, seed=0):
    torch.manual_seed(seed)
    m = MoE({"n_embd": 512, "moe": {"ffn_hidden": 768, "top_k": 2, "num_experts": 16, "num_shared": 1,
                                    "bias": False, "bias_gamma": 0.001, "gate_over_chosen": goc}}).train()
    T = 2048
    x = torch.randn(1, T, 512)
    with torch.no_grad():
        m.router_bias[3] = -10.0                       # never chosen
        m.router_bias[5] = -0.25                       # chosen only by the aligned token below
        x[0, :1] = 4.0 * m.router.weight[5] / m.router.weight[5].norm()
    target = torch.randn(1, T, 512)
    m.expert_load = torch.zeros(16, dtype=torch.long)
    ctx = torch.autocast("cpu", dtype=torch.bfloat16) if autocast else torch.autocast("cpu", enabled=False)
    with ctx:
        out = m(x, torch.ones(1, T, dtype=torch.bool))
        ((out.float() * target).sum() / T).backward()
    g = m.router.weight.grad
    rows = g.norm(dim=-1)
    return out.detach(), {"load": m.expert_load.tolist(), "row3_exactly_zero": bool((g[3] == 0).all()),
                          "row3_rel": (rows[3] / rows.max()).item(), "row5_rel": (rows[5] / rows.max()).item()}


if __name__ == "__main__":
    lines = []
    for autocast in (False, True):
        o_off, r_off = run(False, autocast)
        o_on, r_on = run(True, autocast)
        row = {"autocast_bf16": autocast, "output_max_rel_diff": ((o_on - o_off).abs().max() / o_off.abs().max()).item(),
               "load_expert3": r_on["load"][3], "load_expert5": r_on["load"][5],
               "off": {k: r_off[k] for k in ("row3_exactly_zero", "row3_rel", "row5_rel")},
               "on": {k: r_on[k] for k in ("row3_exactly_zero", "row3_rel", "row5_rel")}}
        print(json.dumps(row), flush=True)
        lines.append(json.dumps(row) + "\n")
    Path(__file__).with_name("exact_gate.jsonl").write_text("".join(lines))
