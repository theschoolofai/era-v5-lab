"""Replay the Study 33 decision rules on the public aggregate report."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

SHA = "ac42f100c45232adb8c7e26ec50c82ec31da52b40b2b7f866c2c9000b8aa45f5"
SEEDS = (1234, 4242)
FAMILIES = ("MLP_Keller_4e3", "MLP_Keller_4p6e3", "MLP_DSv4_4e3",
            "AttnUnpart_MLP_4e3", "AttnHeadwise_MLP_4e3")


def require(ok, name):
    if not ok:
        raise ValueError(name)


def load():
    raw = Path(__file__).with_name("summary.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SHA, "public summary digest")
    return json.loads(raw)


def check(s):
    require(s["status"] == "DONE" and s["training_mbpp_rows"] == 0, "run status or training split")
    require(s["replay_stats"]["seed"] != s["probe_stats"]["seed"] and
            all(s[k]["chat_marker_hits"] == 0 for k in ("replay_stats", "probe_stats")), "replay or probe")
    for field in ("replay_stats", "probe_stats"):
        require((s[field]["bos_id"], s[field]["eos_id"]) == (130725, 36), f"{field} historical prefix")
    mix = s["mix_metadata"]["t10_5pct"]
    require(mix["total_rows"] == mix["chat_rows"] + mix["replay_rows"] == 4108 and
            mix["replay_rows"] == 205, "mixture")
    dose = mix["replay_sup_tokens"] / (mix["chat_sup_tokens"] + mix["replay_sup_tokens"])
    require(abs(dose - mix["actual_replay_tok_frac"]) < 1e-6, "token fraction")
    require(len(s["arms"]) == 11 and s["arms"]["Base"]["status"] == "COMPLETE", "arm set")
    rows = {}
    for family in FAMILIES:
        rows[family] = []
        for seed in SEEDS:
            key = f"{family}_5pct_s{seed}"
            arm = s["arms"][key]
            plan = arm["plan"]
            route = arm["optimizer_routing"]
            meta = route["before"]
            require(arm["status"] == "COMPLETE" and arm["mix_meta"] == mix and
                    plan["seed"] == seed and plan["name"] == key, key)
            for field in ("frozen_sha256", "router_checksum", "router_bias_checksum"):
                gate = arm[field]
                require(gate["pass"] and gate["before"] == gate["after"], field)
            attention = family.startswith("Attn")
            lr = 0.0046 if "4p6" in family else 0.004
            require(meta == route["after"] and meta["muon_matrices"] == (440 if attention else 408)
                    and meta["muon_lr"] == lr and math.isclose(meta["shared_lr"], lr / 10)
                    and meta["ns_schedule"] == ("deepseek_v4" if "DSv4" in family else "keller")
                    and meta["headwise_attn"] == ("Headwise" in family)
                    and meta["attn_lr"] == (0.0004 if attention else None), "optimizer routing")
            c, = arm["checkpoints"]
            require(arm["optimizer_steps"] == c["step"] == c["optimizer_steps"] == 243 and
                    c["eval_rows"] == 147 and c["generation_prompts"] == 32, "exposure")
            slices = c["delta_bpb_by_slice"]
            require(len(slices) == 15 and max(slices.values()) == c["max_slice"] and
                    sum(x > 0.05 for x in slices.values()) == c["slices_over_0.05"], "slice counts")
            rows[family].append(c)
    _, keller, pin, _, _ = rows.values()
    for seed, k, p in zip(SEEDS, keller, pin):
        pair = s["norm_matching_summary"][f"dsv4_vs_keller_4p6e3_s{seed}"]["alignment_all"]
        require(abs(p["weight_fro"] / k["weight_fro"] - pair["norm_ratio"]) < 0.0001, "displacement ratio")
    return rows, dose


def attention_gate(control, variant):
    gain = [c["eval_nll"] - v["eval_nll"] for c, v in zip(control, variant)]
    return (min(gain) > 0 and mean(gain) >= 0.005 and
            sum(v["closed"] for v in variant) >= sum(c["closed"] for c in control) and
            mean(v["delta_bpb_all"] for v in variant) <= mean(c["delta_bpb_all"] for c in control) and
            all(v["slices_over_0.05"] <= 1 and
                max(v["delta_bpb_by_slice"][k] for k in ("math", "en", "sci")) <= 0.055 for v in variant))


def decisions(rows):
    mlp, keller, pin, unpart, heads = (rows[f] for f in FAMILIES)
    h1 = all(k["eval_nll"] - p["eval_nll"] >= 0.004 and
             all(p[m] - k[m] <= 0.005 for m in ("max_slice", "base_probe_kl_nats"))
             for k, p in zip(keller, pin))
    h3 = all(h["eval_nll"] < u["eval_nll"] and
             (h["closed"] > u["closed"] or h["delta_bpb_all"] < u["delta_bpb_all"])
             for h, u in zip(heads, unpart))
    return h1, attention_gate(mlp, unpart), attention_gate(mlp, heads), h3


if __name__ == "__main__":
    rows, dose = check(load())
    for family, pair in rows.items():
        for seed, c in zip(SEEDS, pair):
            print(f"{family} {seed} nll={c['eval_nll']:.6f} closed={c['closed']} "
                  f"delta_bpb={c['delta_bpb_all']:+.6f} over={c['slices_over_0.05']} norm={c['weight_fro']:.4f}")
    print(f"STUDY_33_VERIFY_PASS replay_target_share={dose:.6f} H1,H2u,H2h,H3={decisions(rows)}")
