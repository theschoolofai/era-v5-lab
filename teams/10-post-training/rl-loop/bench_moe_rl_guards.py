"""Before/after timing for the MoE RL guards (decode KV cache + experts pin in the HF samplers, GSPO ratio stats).

"before" is policy.py / rollout.py / grpo.py at --base (read with `git show`, imported under other names), "after" is
the working tree; both run in this process on the same tiny random OLMoE, alternating, and the median is reported.
Output identity is checked by SHA-256 of the sampled token ids (same seed on both sides).

Run:  python teams/10-post-training/rl-loop/bench_moe_rl_guards.py [--base 0a5e4dc8] [--reps 5]
CPU only, no network, about a minute.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import grpo  # noqa: E402
import policy  # noqa: E402
import rollout  # noqa: E402


def load_base(ref: str, name: str, tmp: Path):
    rel = f"teams/10-post-training/rl-loop/{name}.py"
    src = subprocess.run(["git", "-C", str(HERE), "show", f"{ref}:{rel}"], capture_output=True, text=True, check=True)
    path = tmp / f"{name}_base.py"
    path.write_text(src.stdout)
    spec = importlib.util.spec_from_file_location(f"{name}_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tiny_olmoe(use_cache: bool):
    from transformers import OlmoeConfig, OlmoeForCausalLM
    torch.manual_seed(0)
    return OlmoeForCausalLM(OlmoeConfig(vocab_size=256, hidden_size=64, intermediate_size=64, num_hidden_layers=4,
                                        num_attention_heads=4, num_key_value_heads=4, num_experts=8,
                                        num_experts_per_tok=2, max_position_embeddings=512, eos_token_id=None,
                                        bos_token_id=None, pad_token_id=None, use_cache=use_cache)).eval()


def sha(ts) -> str:
    h = hashlib.sha256()
    for t in ts:
        h.update(t.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def matched(before, after, reps):
    """Alternate before/after reps so drift hits both; returns (median_before, median_after, out_b, out_a)."""
    before(), after()  # warmup
    tb, ta, ob, oa = [], [], None, None
    for _ in range(reps):
        t0 = time.perf_counter(); ob = before(); tb.append(time.perf_counter() - t0)  # noqa: E702
        t0 = time.perf_counter(); oa = after(); ta.append(time.perf_counter() - t0)  # noqa: E702
    return statistics.median(tb), statistics.median(ta), ob, oa


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="0a5e4dc8")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    tmp = Path(tempfile.mkdtemp())
    pb, rb, gb = (load_base(a.base, n, tmp) for n in ("policy", "rollout", "grpo"))
    rows = []

    def row(name, tb, ta, ob, oa):
        same = sha(ob) == sha(oa)
        rows.append((name, tb, ta, same, sha(ob), sha(oa)))

    prompt = list(range(1, 33))  # 32 prompt tokens
    for use_cache in (False, True):
        m = tiny_olmoe(use_cache)
        before, after = pb.hf_policy(m, None, "cpu"), policy.hf_policy(m, None, "cpu")
        for temp in (0.0, 1.0):
            def run(pol, temp=temp):
                return pol.sample(prompt, 8, 128, temp, torch.Generator().manual_seed(1))[0]
            tb, ta, ob, oa = matched(lambda: run(before), lambda: run(after), a.reps)
            row(f"HFPolicy.sample k=8 P=32 new=128 T={temp:g}, config use_cache={use_cache}", tb, ta, [ob], [oa])
        prompts = [prompt, prompt[:20], prompt[:27], prompt[:9]]

        def run_b(sampler):
            return [r.seq for r in sampler.sample(prompts, 4, 64, 1.0, torch.Generator().manual_seed(2))]
        tb, ta, ob, oa = matched(lambda: run_b(rb.HFBatchSampler(before)), lambda: run_b(rollout.HFBatchSampler(after)),
                                 a.reps)
        row(f"HFBatchSampler 4 prompts x k=4 new=64 T=1, config use_cache={use_cache}", tb, ta, ob, oa)

    g = torch.Generator().manual_seed(0)
    k, T = 16, 2048
    new = -torch.rand(k, T, generator=g) * 3
    old = new + torch.randn(k, T, generator=g) * 1e-3
    mask = torch.rand(k, T, generator=g) < 0.8
    adv = torch.randn(k, generator=g)
    for algo, eps in (("gspo", 4e-4), ("gspo", 0.2), ("grpo", 0.2)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            def lb(algo=algo, eps=eps):
                return [gb.policy_loss(new, old, adv, mask, algo, eps)[0].detach()]

            def la(algo=algo, eps=eps):
                return [grpo.policy_loss(new, old, adv, mask, algo, eps)[0].detach()]
            n = 200
            tb, ta, ob, oa = matched(lambda: [x for _ in range(n) for x in lb()][-1:],
                                     lambda: [x for _ in range(n) for x in la()][-1:], a.reps)
        row(f"policy_loss {algo} clip {eps:g}, k={k} T={T}, x{n} calls", tb, ta, ob, oa)

    print(f"torch {torch.__version__}, threads {a.threads}, base {a.base}, median of {a.reps} alternating reps")
    print("| path | before | after | after/before | output |")
    print("|---|---|---|---|---|")
    for name, tb, ta, same, hb, ha in rows:
        out = f"identical sha256 {ha}" if same else f"differs {hb} vs {ha}"
        print(f"| {name} | {tb * 1e3:.1f} ms | {ta * 1e3:.1f} ms | {ta / tb:.2f}x | {out} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
