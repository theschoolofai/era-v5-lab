"""Build the V3-PT-010 profile of one rl_job_v1 run from its own files (rl/metrics.jsonl, step jsons, the run folder manifest), through
capstone/native_profile.build_profile; add p50/p95 step time, useful-token and trained-target rates, peak memory, and the start costs.

    python profile_report.py OUTDIR LABEL DECODER > profile_LABEL.json
"""
import json
import statistics
import sys
from pathlib import Path

HOME = Path.home()
REPO = HOME / "native3090"
sys.path.insert(0, str(REPO / "teams/10-post-training/capstone"))
import native_profile as npf  # noqa: E402

out, label, decoder = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in (out / "rl" / "metrics.jsonl").read_text().splitlines() if l.strip()]
steps = [r for r in rows if "times_s" in r]
cfg = json.loads(json.dumps(__import__("yaml").safe_load((out / "rl_config.yaml").read_text())))
man = json.loads((HOME / "native3090_work/run/manifest.json").read_text())
model = man["config"]["model"]
res = {n: json.loads((out / f"{n}.json").read_text()) for n in ("env", "guard", "pins", "pool", "tricks", "rl") if (out / f"{n}.json").exists()}
sys.path[:0] = [str(REPO / "teams/10-post-training/rl-loop"), str(REPO / "teams/10-post-training/rl-data"), str(REPO / "teams/10-post-training/sft")]
import rl_job_v1 as job  # noqa: E402
from native_protocol import NativeProtocol  # noqa: E402
nat = NativeProtocol.from_config(__import__("yaml").safe_load((HOME / "native3090_work/native.yaml").read_text()), Path("/"))
ids = (out / "train_ids.txt").read_text().split() + (out / "heldout_ids.txt").read_text().split()
plen = job.prompt_lengths(None, HOME / "native3090_work/fixture/cc.jsonl", ids, native=nat)
step_s = [r["step_s"] for r in steps]
q = lambda xs, p: sorted(xs)[min(len(xs) - 1, max(0, round(p * (len(xs) - 1))))]  # nearest rank over the measured steps
upd = [r for r in steps if r.get("optimizer_stepped")]
sampled = sum(r["sampled_tokens"] for r in steps)
trained = sum(r.get("tokens", 0) for r in steps)
sum_t = lambda k: round(sum(r["times_s"].get(k, 0.0) for r in steps), 3)
summary = json.loads((out / "rl" / "summary.json").read_text()) if (out / "rl" / "summary.json").exists() else {}
state_s = sum(json.loads(l)["state_saved"]["write_s"] for l in (out.parent / f"{out.name}.log").read_text().splitlines() if l.startswith('{"state_saved"')) \
    if (out.parent / f"{out.name}.log").exists() else 0.0
fixed = sum(res[n]["seconds"] for n in ("guard", "pins", "pool", "tricks") if n in res)
rl_total = res["rl"]["seconds"]
steps_total = sum(step_s)
profile_in = {
    "valid_vocab_size": 1287967, "head_vocab_size": model["vocab_size"],
    "model": {k: model[k] for k in ("n_layer", "n_embd", "n_head", "n_kv_head", "block_size", "ke_max_pos")} | {"moe": model["moe"], "params": 167593600},
    "compute_dtype": cfg["train"].get("autocast", "fp32"), "storage_dtype": "float32", "context": model["block_size"],
    "prompt_tokens": max(plen.values()), "action_tokens": cfg["train"]["max_new"], "groups": cfg["train"]["prompts_per_step"], "k": cfg["train"]["k"],
    "decoder": decoder, "verifier": "stand-in coin (docker stdio runner probed, not used for reward)", "optimizer": "adamw fp32 master, objective_v1",
    "device": "NVIDIA GeForce RTX 3090 24 GB",
    "phases_s": {"warmup": round(fixed + max(0.0, rl_total - steps_total - state_s), 3), "sample": sum_t("rollout"), "verify": sum_t("reward"),
                 "rescore": sum_t("old_logprobs"), "update": sum_t("train"), "restart": round(state_s, 3)},
    "accepted_target_tokens": max(trained, 1), "updates": max(len(upd), 1),
    "peak_memory_gib": max(r.get("peak_torch_gb", 0.0) for r in steps) or 0.01,
}
prof = npf.build_profile(profile_in)
extra = {"label": label, "prompt_tokens_min_max_mean": [min(plen.values()), max(plen.values()), round(statistics.mean(plen.values()), 1)], "steps": len(steps), "updates": len(upd), "step_s_p50": q(step_s, 0.5), "step_s_p95": q(step_s, 0.95), "step_s_first": step_s[0],
         "step_s_median_after_first": statistics.median(step_s[1:]) if len(step_s) > 1 else None,
         "useful_action_tokens": sampled, "trained_target_tokens": trained,
         "useful_action_tokens_per_s_of_steps": round(sampled / steps_total, 1), "trained_targets_per_s_of_steps": round(trained / steps_total, 1),
         "useful_action_tokens_per_paid_s": round(sampled / prof["paid_seconds"], 1), "trained_targets_per_paid_s": round(trained / prof["paid_seconds"], 1),
         "rollout_tokens_per_s_median": statistics.median(r["rollout_tokens_per_s"] for r in steps),
         "fixed_start_s": {n: res[n]["seconds"] for n in ("guard", "pins", "pool", "tricks") if n in res}, "rl_step_total_s": rl_total, "state_write_s": state_s,
         "peak_torch_gb": max(r.get("peak_torch_gb", 0) for r in steps), "gpu_used_gb_max": max(r.get("gpu_used_gb", 0) for r in steps)}
print(json.dumps({"profile": prof, "measured": extra}, indent=1, default=str))
