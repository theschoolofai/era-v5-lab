"""V4 inference-state memory at 8k, 32k and 128k context: Gated DeltaNet state against the GSA and full-attention KV
cache (G12 lead item 8 with G6 lead item 7). Runs V4's own kernels at V4's pins (torch 2.7.1+cu128, triton 3.3.1,
flash-linear-attention d792da6, requirements/stable-cu128.txt of The-School-of-AI/LLM @ 2c18402e) on a Modal GPU.

V4 (Model1B) has no decode cache: DeltaNet calls chunk_gated_delta_rule with output_final_state=False and GSA keeps
no K/V. So this gives what a decoder would have to keep, per layer, B = 1, at V4's 2B shape:
  * DeltaNet, MEASURED on V4's kernels: the fla kernel's final state after a T-token prefill (output_final_state=True),
    and the state after one decode step from it (fused_recurrent_gated_delta_rule);
  * GSA and full attention, COMPUTED: K and V for T tokens plus GSA's indexer keys, allocated as plain tensors at the
    closed-form size (so memory_allocated returns the closed form by construction; no GSA kernel runs), and a
    one-token torch SDPA decode step against them. The GSA layout is ASSUMED from the config: 16 heads x 256, no
    GQA, from Model1B's ModelConfig defaults (V4_2B_SHAPE in teams/06-performance/models/v4_kas.py); the indexer key
    (one shared head, d_idx 128, bf16) is not in V4_2B_SHAPE and is an assumption.
Every number is torch.cuda.memory_allocated / max_memory_allocated, next to closed_form()'s bytes.

    modal run v4_state_memory.py --out results/v4_state_memory_a100.json \
        [--gpu A100-80GB] [--contexts 8192,32768,131072]
    python -m pytest test_v4_state_memory.py -q        # CPU, no modal
"""
from __future__ import annotations

import json

try:
    import modal
except ImportError:          # the CPU tests need only closed_form()
    modal = None

# V4 2B shape (Model1B ModelConfig defaults at 2c18402e; teams/06-performance/models/v4_kas.py V4_2B_SHAPE).
# d_idx (GSA indexer key width, one shared head) is assumed: V4_2B_SHAPE does not name it.
SHAPE = dict(hidden=4096, n_delta=6, n_gsa=2, n_layers=8, delta_heads=32, delta_dk=128, delta_dv=128, conv_size=4,
             gsa_heads=16, gsa_head_dim=256, d_idx=128)


def closed_form(T: int, s: dict = SHAPE) -> dict:
    MiB = 2 ** 20
    dn_state = s["delta_heads"] * s["delta_dk"] * s["delta_dv"] * 4          # fp32 S per head [dk, dv]
    dn_conv = 3 * s["hidden"] * (s["conv_size"] - 1) * 2                      # q, k, v short-conv tails, bf16
    kv_tok = 2 * s["gsa_heads"] * s["gsa_head_dim"] * 2                       # K + V, bf16
    idx_tok = s["d_idx"] * 2                                                  # GSA indexer key, bf16
    dn_layer = dn_state + dn_conv
    gsa_layer = T * (kv_tok + idx_tok)
    full_layer = T * kv_tok
    return {"T": T, "deltanet_layer_MiB": dn_layer / MiB, "gsa_layer_MiB": gsa_layer / MiB,
            "full_attn_layer_MiB": full_layer / MiB,
            "v4_total_MiB": (s["n_delta"] * dn_layer + s["n_gsa"] * gsa_layer) / MiB,
            "all_full_attn_total_MiB": s["n_layers"] * full_layer / MiB,
            "kv_bytes_per_token_per_layer": kv_tok, "indexer_bytes_per_token_per_layer": idx_tok}


def _measure(contexts: list[int]) -> dict:
    import subprocess

    import torch
    import torch.nn.functional as F
    import triton
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

    s, dev, bf = SHAPE, "cuda", torch.bfloat16
    MiB = 2 ** 20
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    torch.manual_seed(0)
    rows = []
    for T in contexts:
        torch.cuda.empty_cache()
        H, dk, dv = s["delta_heads"], s["delta_dk"], s["delta_dv"]
        # --- DeltaNet: prefill T tokens, keep the final state, then one decode step from it.
        q = F.normalize(torch.randn(1, T, H, dk, device=dev, dtype=bf), dim=-1)
        k = F.normalize(torch.randn(1, T, H, dk, device=dev, dtype=bf), dim=-1)
        v = torch.randn(1, T, H, dv, device=dev, dtype=bf)
        g = F.logsigmoid(torch.randn(1, T, H, device=dev, dtype=torch.float32)).to(bf)
        beta = torch.rand(1, T, H, device=dev, dtype=bf).sigmoid()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            o, S = chunk_gated_delta_rule(q, k, v, g, beta, scale=dk ** -0.5, output_final_state=True)
        torch.cuda.synchronize()
        dn_prefill_peak = torch.cuda.max_memory_allocated() - base
        del o
        torch.cuda.synchronize()
        state_bytes = S.numel() * S.element_size()
        q1, k1 = F.normalize(q[:, -1:].clone(), dim=-1), F.normalize(k[:, -1:].clone(), dim=-1)
        v1, g1, b1 = v[:, -1:].clone(), g[:, -1:].clone(), beta[:, -1:].clone()
        del q, k, v, g, beta
        with torch.no_grad():
            o1, S1 = fused_recurrent_gated_delta_rule(q1, k1, v1, g1, b1, scale=dk ** -0.5, initial_state=S,
                                                      output_final_state=True)
        torch.cuda.synchronize()
        dn = {"state_shape": list(S.shape), "state_dtype": str(S.dtype).replace("torch.", ""),
              "state_MiB": state_bytes / MiB, "after_decode_step_MiB": S1.numel() * S1.element_size() / MiB,
              "prefill_peak_extra_MiB": dn_prefill_peak / MiB}
        del S, S1, o1, q1, k1, v1, g1, b1
        torch.cuda.empty_cache()

        # --- GSA / full attention: the K/V (and GSA indexer-key) cache for T tokens, and one decode step on it.
        Hg, D = s["gsa_heads"], s["gsa_head_dim"]
        base = torch.cuda.memory_allocated()
        K = torch.randn(1, Hg, T, D, device=dev, dtype=bf)
        V = torch.randn(1, Hg, T, D, device=dev, dtype=bf)
        kv_alloc = torch.cuda.memory_allocated() - base
        Kidx = torch.randn(1, T, s["d_idx"], device=dev, dtype=bf)
        gsa_alloc = torch.cuda.memory_allocated() - base
        qd = torch.randn(1, Hg, 1, D, device=dev, dtype=bf)
        torch.cuda.reset_peak_memory_stats()
        pre = torch.cuda.memory_allocated()
        with torch.no_grad():
            od = F.scaled_dot_product_attention(qd, K, V)
        torch.cuda.synchronize()
        step_extra = torch.cuda.max_memory_allocated() - pre
        attn = {"kv_cache_MiB": kv_alloc / MiB, "gsa_cache_with_indexer_MiB": gsa_alloc / MiB,
                "decode_step_extra_MiB": step_extra / MiB}
        del K, V, Kidx, qd, od
        torch.cuda.empty_cache()
        rows.append({"T": T, "closed_form": closed_form(T), "deltanet_layer": dn, "attention_layer": attn})
    import fla
    return {"gpu": gpu, "torch": str(torch.__version__), "triton": str(triton.__version__),
            "fla": getattr(fla, "__version__", "?") + f" @ {FLA[:7]}", "shape": SHAPE, "rows": rows}


FLA = "d792da6dd544d28980205817b20535500c3f243e"
if modal is not None:
    image = (modal.Image.debian_slim(python_version="3.12").apt_install("git", "build-essential")
             .pip_install("torch==2.7.1", "triton==3.3.1", "numpy", "einops==0.8.2", "packaging",
                          "transformers==4.53.2",   # fla d792da6 imports it at package import
                          index_url="https://download.pytorch.org/whl/cu128",
                          extra_index_url="https://pypi.org/simple")
             .pip_install(f"flash-linear-attention @ git+https://github.com/fla-org/flash-linear-attention@{FLA}",
                          extra_options="--no-deps")
             .env({"PYTHONUNBUFFERED": "1"}))
    app = modal.App("g12-v4-state-memory", image=image)

    @app.function(gpu="A100-80GB", timeout=1800, retries=0, max_containers=1, scaledown_window=2)
    def measure(contexts: list[int]) -> dict:
        return _measure(contexts)

    @app.local_entrypoint()
    def main(contexts: str = "8192,32768,131072", gpu: str = "A100-80GB", out: str = "") -> None:
        r = measure.with_options(gpu=gpu).remote([int(x) for x in contexts.split(",")])
        text = json.dumps(r, indent=2)
        print(text)
        if out:
            with open(out, "w") as f:
                f.write(text + "\n")
