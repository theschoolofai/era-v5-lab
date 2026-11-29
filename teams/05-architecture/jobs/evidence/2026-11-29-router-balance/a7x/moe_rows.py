"""python moe_rows.py  (writes moe_rows.jsonl here; about 10 minutes on a laptop CPU)

A7 masks a row whose gradient norm is at most 1e-6 of its matrix's largest row. How far from that line are the router rows
of an idle expert and of a live expert with one token, at dry run 2's MoE shape (width 512, 16 experts, top-2, 1 shared,
expert width 768, main's fused forward)? One micro-step is 2,048 tokens; dry run 2's optimizer step is 8 micro-steps
(batch_size 8, micro_batch_size 1), each loss divided by the step's token count, as the trainer does.

Expert 3 is never chosen (bias -10). Expert 5 gets exactly one token: token 0 of micro-step 0 is aligned with its router
row (p about 0.4) and its bias (-0.45) keeps every other token away; the load is recorded to show it. Four target seeds.
The saturated case aligns that token so strongly that p = 1.0 in fp32: its gradient is rounding-level although the
expert is used, so A7 freezes that row and A7x (exact zeros only) does not.
"""
import json
import sys
from pathlib import Path

import torch

HARNESS = Path(__file__).resolve().parents[4] / "harness"   # teams/05-architecture/harness
sys.path.insert(0, str(HARNESS))
from week2.model import MoE  # noqa: E402

T = 2048


def run(target_seed, micro_steps, autocast, scale=7.0):
    torch.manual_seed(0)
    m = MoE({"n_embd": 512, "moe": {"ffn_hidden": 768, "top_k": 2, "num_experts": 16, "num_shared": 1,
                                    "bias": False, "bias_gamma": 0.001}}).train()
    with torch.no_grad():
        m.router_bias[3] = -10.0
        m.router_bias[5] = -0.45
    m.expert_load = torch.zeros(16, dtype=torch.long)
    ctx = torch.autocast("cpu", dtype=torch.bfloat16) if autocast else torch.autocast("cpu", enabled=False)
    p5 = None
    for i in range(micro_steps):
        x = torch.randn(1, T, 512, generator=torch.Generator().manual_seed(10 + i))
        if i == 0:
            with torch.no_grad():
                x[0, 0] = scale * m.router.weight[5] / m.router.weight[5].norm()
                p5 = torch.softmax(m.router.weight @ x[0, 0], 0)[5].item()
        target = torch.randn(1, T, 512, generator=torch.Generator().manual_seed(2000 + 10 * target_seed + i))
        with ctx:
            out = m(x, torch.ones(1, T, dtype=torch.bool))
            ((out.float() * target).sum() / (T * micro_steps)).backward()
    r = m.router.weight.grad.float().norm(dim=-1)
    return {"target_seed": target_seed, "micro_steps": micro_steps, "tokens": T * micro_steps,
            "autocast_bf16": autocast, "scale": scale, "p5_token0": round(p5, 4),
            "load_expert3": int(m.expert_load[3]), "load_expert5": int(m.expert_load[5]),
            "row3_rel": (r[3] / r.max()).item(), "row5_rel": (r[5] / r.max()).item(),
            "row3_exactly_zero": bool((m.router.weight.grad[3] == 0).all())}


if __name__ == "__main__":
    torch.set_num_threads(4)
    rows = []
    for autocast in (False, True):
        for seed in range(4):
            for micro in (1, 8):
                rows.append(run(seed, micro, autocast))
                print(json.dumps(rows[-1]), flush=True)
    for autocast in (False, True):
        rows.append(run(0, 1, autocast, scale=60.0))      # saturated: p5 = 1.0
        print(json.dumps(rows[-1]), flush=True)
    Path(__file__).with_name("moe_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
