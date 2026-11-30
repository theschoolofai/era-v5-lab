"""Stored parameters, layer applications and per-token MACs for the loop arms at the dryrun2 shape.

Read-only on the repo: imports Team 5's model.py from the given harness dir only to cross-check the block
parameter formula against a real Block. CPU only.

    python arm_arith.py <harness dir> [--gate-rank 16] [--experts 16] [--json out.json]

--experts changes moe.num_experts (dry run 2 has 16; 7 gives about 91M total parameters, inside the 49M to 100M
protocol range). Everything else is dry run 2's shape. All numbers are arithmetic, not measurements.
"""
import argparse
import json
import sys
from pathlib import Path

# dryrun2 shape (configs/arms/t2.yaml via exp2_muon.yaml -> dryrun2.yaml; runtime moe.bias false)
C, L, NH, NKV, V, T = 512, 8, 8, 2, 131072, 2048
E, TOPK, SHARED, H = 16, 2, 1, 768
D = C // NH
KV = NKV * D
# KAS head and input (harness/week2/kas_v2.py)
HEAD_PARAMS = 2048 * C + 33 + V + V * 64 + 64 * C        # W_out, beta, unigram, tok_u, tok_c
INPUT_PARAMS = 2048 * C                                 # KASInput.projection
NORM_PARAMS = L * 2 * C + C                             # n1, n2 per block + final norm


def block_params():
    attn = C * C + C * KV + C * KV + C * C
    router = E * C
    experts = (E + SHARED) * 3 * C * H
    norms = 2 * C
    return attn + router + experts + norms


def layer_macs():
    proj = C * C + 2 * C * KV + C * C
    router = C * E
    active_experts = (TOPK + SHARED) * 3 * C * H
    dense_experts = (E + SHARED) * 3 * C * H
    scores_causal = 2 * NH * D * (T + 1) / 2      # QK^T and AV, mean over positions of a causal row
    scores_eager = 2 * NH * D * T                # eager computes the full T x T then masks
    return dict(proj=proj, router=router, active_experts=active_experts, dense_experts=dense_experts,
                scores_causal=scores_causal, scores_eager=scores_eager)


def head_macs():
    # W_out; byte scores einsum (64 x 32 positions x 256 bytes); low-rank correction (tok_c then tok_u)
    return 2048 * C + 64 * 32 * 256 + 64 * C + 64 * V


def arms(rank):
    S = 2
    ar_params = (L - 1) * C + L * C + C                      # attn queries (layers 1..7), ffn queries, out query
    core = 4
    gate = 2 * C * rank + C * rank + C * rank               # down [r,2C], gain [C,r], forget [C,r]
    msg = C                                                 # one message query per gate
    im_params = ar_params + core * 4 * (gate + msg)
    mix = lambda n: (2 * n + 1) * C                         # N(p), n scores, n-term weighted sum (approx.)
    ctrl_macs = 4 * (2 * C * rank + 2 * rank * C)           # per core layer application in passes >= 1
    return {
        "R":  dict(stored_new=0, apps=8, extra_macs=0, looped_apps=0),
        "AR": dict(stored_new=ar_params, apps=8,
                   extra_macs=sum(mix(-(-i // S) + 1) for i in range(1, L)) + sum(mix(i // S + 2) for i in range(L)) + mix(-(-L // S) + 1),
                   looped_apps=0),
        "IM": dict(stored_new=im_params, apps=16, extra_macs=None, looped_apps=8),
        "IL": dict(stored_new=im_params, apps=16, extra_macs=None, looped_apps=8),
        "SM": dict(stored_new=0, apps=12, extra_macs=0, looped_apps=0),
    }, ctrl_macs, gate, msg, ar_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("harness", type=Path)
    ap.add_argument("--gate-rank", type=int, default=16)
    ap.add_argument("--experts", type=int, default=16, help="moe.num_experts (routed experts per layer)")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    global E
    E = a.experts

    sys.path.insert(0, str(a.harness))
    import torch
    from week2.model import Block
    m = {"n_embd": C, "n_head": NH, "n_kv_head": NKV, "n_layer": L, "rope_theta": 10000.0, "norm_eps": 1e-5,
         "moe": {"ffn_hidden": H, "top_k": TOPK, "num_experts": E, "num_shared": SHARED, "bias": False, "bias_gamma": 0.001}}
    real = sum(p.numel() for p in Block(m, 0).parameters())
    assert real == block_params(), (real, block_params())

    lm = layer_macs()
    act_layer = lm["proj"] + lm["router"] + lm["active_experts"]
    dense_layer = lm["proj"] + lm["router"] + lm["dense_experts"]
    hm = head_macs()
    base_stored = L * block_params() + HEAD_PARAMS + INPUT_PARAMS + C   # + final norm
    table, ctrl, gate, msg, ar_params = arms(a.gate_rank)
    out = {"shape": dict(experts_routed=E, C=C, L=L, n_head=NH, n_kv_head=NKV, vocab=V, T=T, experts=E, top_k=TOPK, shared=SHARED,
                         ffn_hidden=H, gate_rank=a.gate_rank),
           "block_params": block_params(), "block_params_checked_against_model_py": real,
           "total_params_R": base_stored, "layer_macs": lm, "active_layer_macs": act_layer,
           "dense_layer_macs": dense_layer, "head_macs_per_scored_token": hm,
           "control_macs_per_looped_layer_application": ctrl, "gate_params": gate, "ar_params": ar_params, "arms": {}}
    r_act = r_dense = None
    for name, t in table.items():
        apps = t["apps"]
        extra = t["extra_macs"]
        if extra is None:  # IM/IL: AR mixes on every application + controls on passes >= 1 (2 of 3 passes x 4 layers)
            extra = table["AR"]["extra_macs"] * apps / 8 + 8 * ctrl
        act = apps * act_layer + extra
        act_scores = act + apps * lm["scores_causal"]
        dense = apps * dense_layer + extra + apps * lm["scores_eager"]
        if name == "R":
            r_act, r_act_s, r_dense = act, act_scores, dense
        out["arms"][name] = {
            "stored_params": base_stored + t["stored_new"],
            "stored_vs_R": (base_stored + t["stored_new"]) / base_stored,
            "new_params": t["stored_new"],
            "layer_applications": apps,
            "active_block_macs_per_token": act,
            "active_block_macs_incl_attention_scores": act_scores,
            "executed_block_macs_dense_lab": dense,
            "active_vs_R": act / r_act,
            "active_incl_scores_vs_R": act_scores / r_act_s,
            "executed_vs_R": dense / r_dense,
            "active_with_head_vs_R": (act_scores + 0.418 * hm) / (r_act_s + 0.418 * hm),
            "executed_with_head_vs_R": (dense + 0.418 * hm) / (r_dense + 0.418 * hm),
        }
    text = json.dumps(out, indent=1)
    print(text)
    if a.json:
        a.json.write_text(text + "\n")


if __name__ == "__main__":
    main()
