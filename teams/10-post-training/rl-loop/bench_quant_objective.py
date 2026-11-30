"""Matched CPU benchmark: stock objective_v1 (grpo.objective_v1_loss) vs quant_objective.decoupled_objective_v1_loss,
and audit_mask_starvation, at k=16, T=2048. Same tensors for every arm; forward+backward into a leaf new_lp.
On-policy (rollout_lp == old_lp, and rollout_lp None) the decoupled gradient must be byte-identical to the stock one:
SHA-256 of the gradient bytes is printed for each. The quantized arm uses a synthetic 4-bit-class mismatch (rare
tokens shifted by |log ratio| 0.25-1.5, confident tokens ~0) to report what each objective masks.
20 timed repeats after 3 warmups; median and min reported.

    python bench_quant_objective.py [threads=2]
"""
import hashlib, json, platform, statistics, sys, time, warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grpo  # noqa: E402
import quant_objective as qo  # noqa: E402

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
warnings.simplefilter("ignore", qo.QuantMaskStarvationWarning)
k, T, R, W = 16, 2048, 20, 3
g = torch.Generator().manual_seed(0)
u = torch.rand(k, T, generator=g)
p = torch.where(u < 0.2, 0.005 + 0.09 * torch.rand(k, T, generator=g),
                torch.where(u < 0.5, 0.1 + 0.79 * torch.rand(k, T, generator=g), 0.9 + 0.099 * torch.rand(k, T, generator=g)))
rollout_q = p.log()
rare = p < 0.1
shift = torch.where(torch.rand(k, T, generator=g) < 0.5, -1.0, 1.0) * (0.25 + 1.25 * torch.rand(k, T, generator=g))
old = (rollout_q + torch.where(rare & (torch.rand(k, T, generator=g) < 0.9), shift,
                               0.003 * torch.randn(k, T, generator=g))).clamp(max=-1e-6)
lengths = torch.randint(T // 4, T + 1, (k,), generator=g)
cm = torch.arange(T)[None] < lengths[:, None]
adv = grpo.advantages((torch.arange(k) % 4 == 0).float(), grpo.OBJECTIVE_V1)


def sha(x):
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


def fwd_bwd(fn):
    x = old.clone().requires_grad_(True)  # first update: new_lp == old_lp
    loss, st = fn(x)
    loss.backward()
    return float(loss.detach()), x.grad, st


def bench(fn):
    for _ in range(W):
        fwd_bwd(fn)
    ts = []
    for _ in range(R):
        t0 = time.perf_counter()
        v, grad, st = fwd_bwd(fn)
        ts.append(time.perf_counter() - t0)
    return {"median_ms": round(1e3 * statistics.median(ts), 3), "min_ms": round(1e3 * min(ts), 3), "loss": v}, grad, st


arms = {
    "stock_v1_onpolicy": lambda x: grpo.objective_v1_loss(x, old, adv, cm),
    "decoupled_rollout_none": lambda x: qo.decoupled_objective_v1_loss(x, old, None, adv, cm),
    "decoupled_rollout_eq_old": lambda x: qo.decoupled_objective_v1_loss(x, old, old, adv, cm),
    "stock_v1_quant": lambda x: grpo.objective_v1_loss(x, rollout_q, adv, cm),
    "decoupled_quant_tis2": lambda x: qo.decoupled_objective_v1_loss(x, old, rollout_q, adv, cm, tis_clip=2.0),
    "decoupled_quant_tis2_buckets": lambda x: qo.decoupled_objective_v1_loss(x, old, rollout_q, adv, cm, tis_clip=2.0,
                                                                             bucket_stats=True),
}
res = {"config": {"k": k, "T": T, "real_tokens": int(cm.sum()), "repeats": R, "warmup": W,
                  "dtype": "float32 log-probs (ratios in float64)", "threads": torch.get_num_threads(),
                  "torch": torch.__version__, "machine": platform.machine(), "platform": platform.platform()}}
grads = {}
for name, fn in arms.items():
    res[name], grads[name], st = bench(fn)
    res[name]["grad_sha256"] = sha(grads[name])[:16]
    if name.startswith("decoupled_quant"):
        res[name]["stats"] = {key: (round(v, 4) if isinstance(v, float) else v) for key, v in st.items()}
    if name == "stock_v1_quant":
        res[name]["masked_frac"] = round(1 - int(st["inside"]) / int(st["tokens"]), 4)
res["onpolicy_grad_identical"] = {n: torch.equal(grads["stock_v1_onpolicy"], grads[n]) and
                                  res[n]["grad_sha256"] == res["stock_v1_onpolicy"]["grad_sha256"]
                                  for n in ("decoupled_rollout_none", "decoupled_rollout_eq_old")}
nr = int((rare & cm).sum())
res["rare_tokens_zero_grad_frac"] = {n: round(int(((grads[n] == 0) & rare & cm).sum()) / nr, 4)
                                     for n in ("stock_v1_quant", "decoupled_quant_tis2")}
ts = []
for i in range(W + R):
    t0 = time.perf_counter()
    a = qo.audit_mask_starvation(old, rollout_q, cm, warn=False)
    if i >= W:
        ts.append(time.perf_counter() - t0)
res["audit_mask_starvation"] = {"median_ms": round(1e3 * statistics.median(ts), 3), "min_ms": round(1e3 * min(ts), 3),
                                "outside_band_frac": round(a["outside_band_frac"], 4), "k3": round(a["k3"], 4),
                                "lt_0.1_outside_frac": round(a["buckets"]["lt_0.1"]["outside_frac"], 4),
                                "ge_0.9_outside_frac": round(a["buckets"]["ge_0.9"]["outside_frac"], 4)}
print(json.dumps(res, indent=1))
