"""Design task 8 (bf16 vs fp8): the expert-matmul shapes our models actually run, and the tokens each expert sees.

Run:  python teams/05-architecture/lab5/precision/shapes.py
      python teams/05-architecture/lab5/precision/shapes.py --json shapes.json
      (stdlib only, no inputs, CPU)

Why this matters for fp8: an expert GEMM is [M, d] x [d, h]. fp8 adds a cast (and an amax read) before every GEMM,
which costs memory bandwidth; it saves arithmetic inside the GEMM. The saving only wins when the GEMM is large, and
for an expert the large dimension M is the number of tokens that expert receives:

    tokens per expert = micro-batch tokens per GPU x GPUs in the expert-parallel group x top_k / experts

Every number printed here is ARITHMETIC (an estimate of shapes), not a measurement. The measured speedup at each
shape comes from bench_expert_fp8.py.

Sources of the dimensions:
  dryrun2     jobs/2026-11-22-dryrun2.md and configs/arms/t2.yaml: width 512, 8 layers, 16 routed + 1 shared, top-2,
              batch 8 x context 2,048, expert width 768, one GPU.
  A1, B3      design examples from PR #906, not the production scale: A1 3072 / 32 L / 128 experts / top-8 / 768;
              B3 4096 / 40 L / 256 experts / top-6 / 768.
  qwen3_30b   Qwen3-30B-A3B reference shape: 2048 / 48 L / 128 / top-8 / 768.
  dsv3        DeepSeek-V3 reference shape: 7168 / 61 L / 256 / top-8 / 2048.
"""

from __future__ import annotations

import argparse
import json
import sys

DESIGNS = {
    # name: (d_model, expert_width, experts, top_k, layers, note)
    "dryrun2": (512, 768, 16, 2, 8, "dry run 2 / T2, #869"),
    "A1": (3072, 768, 128, 8, 32, "design example, PR #906"),
    "B3": (4096, 768, 256, 6, 40, "design example, PR #906"),
    "qwen3_30b": (2048, 768, 128, 8, 48, "Qwen3-30B-A3B reference"),
    "dsv3": (7168, 2048, 256, 8, 61, "DeepSeek-V3 reference"),
}

# Per-GPU micro-batch sizes in tokens that a run could use (dry run 2 uses 8 x 2,048 = 16,384 on one GPU).
MICRO_TOKENS = (4096, 8192, 16384, 32768)
EP_DEGREES = (1, 8)  # one GPU; one node of 8 GPUs (the brief's planning assumption)


def tokens_per_expert(micro_tokens: int, ep: int, top_k: int, experts: int) -> float:
    """Average rows of the expert GEMM when only routed tokens reach each expert (a routed / grouped path)."""
    return micro_tokens * ep * top_k / experts


def expert_flops(m: float, d: int, h: int) -> float:
    """Forward + backward FLOPs of one SwiGLU expert on m tokens.

    3 matrices (gate, up, down), each 2*m*d*h FLOPs, times 3 GEMMs per matrix (forward, input grad, weight grad).
    """
    return 18.0 * m * d * h


def gemm_shapes(m: int, d: int, h: int) -> list[dict]:
    """The 9 GEMMs of one expert's forward + backward, as (M, K, N). The weight-grad GEMMs have K = m."""
    out = []
    for name, (din, dout) in (("gate", (d, h)), ("up", (d, h)), ("down", (h, d))):
        out.append({"matrix": name, "pass": "forward", "M": m, "K": din, "N": dout})
        out.append({"matrix": name, "pass": "input_grad", "M": m, "K": dout, "N": din})
        out.append({"matrix": name, "pass": "weight_grad", "M": dout, "K": m, "N": din})
    return out


def table() -> list[dict]:
    rows = []
    for name, (d, h, e, k, layers, note) in DESIGNS.items():
        for ep in EP_DEGREES:
            for t in MICRO_TOKENS:
                tpe = tokens_per_expert(t, ep, k, e)
                rows.append({
                    "design": name, "d_model": d, "expert_width": h, "experts": e, "top_k": k, "layers": layers,
                    "ep": ep, "micro_tokens_per_gpu": t, "tokens_per_expert": tpe,
                    "experts_per_gpu": e / ep,
                    "expert_gflop_fwd_bwd": expert_flops(tpe, d, h) / 1e9,
                    "note": note, "kind": "estimate",
                })
    return rows


def dense_fast_path(micro_tokens: int = 8 * 2048, d: int = 512, h: int = 768, e: int = 16, k: int = 2) -> dict:
    """The execution-only fast path (#521; model.py, MoE.forward) runs every expert on every token in one batched einsum and keeps
    each token's top-k with a dense gate. Each expert GEMM therefore has M = all tokens, and the expert FLOPs are
    e / k times what a routed path needs. Defaults are dry run 2."""
    routed = tokens_per_expert(micro_tokens, 1, k, e)
    return {
        "micro_tokens": micro_tokens, "M_dense_path": micro_tokens, "M_routed_path": routed,
        "expert_flop_ratio_dense_over_routed": e / k, "kind": "estimate",
    }


def markdown(rows: list[dict]) -> str:
    lines = [
        "| design | d | h | E | k | EP | tokens/GPU | tokens per expert | expert GFLOP fwd+bwd |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['design']} | {r['d_model']} | {r['expert_width']} | {r['experts']} | {r['top_k']} | {r['ep']} "
            f"| {r['micro_tokens_per_gpu']:,} | {r['tokens_per_expert']:,.0f} | {r['expert_gflop_fwd_bwd']:.2f} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", help="also write the rows to this JSON file")
    args = ap.parse_args(argv)
    rows = table()
    print("All numbers are arithmetic estimates of shape, not measurements.\n")
    print(markdown(rows))
    dp = dense_fast_path()
    print(
        f"\nTrainer fast path (#521, dry run 2): every expert GEMM has M = {dp['M_dense_path']:,} tokens "
        f"(routed path would be {dp['M_routed_path']:,.0f}); expert FLOPs are {dp['expert_flop_ratio_dense_over_routed']:.0f}x "
        "a routed path."
    )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "dense_fast_path": dp}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
