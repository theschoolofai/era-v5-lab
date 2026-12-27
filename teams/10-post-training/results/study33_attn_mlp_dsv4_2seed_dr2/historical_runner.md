# Study 33 training source for review

The archived runner used an optional provider SDK shim. This listing omits that shim, gives the two infrastructure modules generic names, uses a local alias for the no-grad decorator and replaces the hardware label with a generic one. The training, generation and measurement logic is unchanged. The signature in summary.json refers to the original runner. The listing retains the historical prefix lookup that selected 36. Do not use it for a new run.

This historical source listing is for inspection. The offline verifier in the README runs from this checkout. Full training requires the separately staged runtime, pinned model and authorised inputs. Reviewers can request the code dependencies from the PR author on this pull request. Keep model weights, data and credentials out of public comments.

```python
"""Study 33: 2-seed LR-matched confirmation of Attention+MLP (0.1x LR, Unpartitioned vs Headwise) and deepseek_v4 pinning NS under 5% T=1.0 Base Self-Replay on dryrun2-1234."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
from unittest.mock import patch

import torch
import torch.nn.functional as F

# Optional SDK shim omitted from this listing.

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study32_headwise_muon_dsv4_mechanism_dr2",
    STUDIES / "study29_base_self_replay_muon_dr2",
    STUDIES / "study26_muonh_polar_express_dr2",
    STUDIES / "study18_muon_vs_adamw_fullft_mlp_dr2",
    STUDIES / "study16_sst_vs_dt_dr2",
    STUDIES / "study12_dr2_pareto",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from muon_s32 import (  # noqa: E402
    attn_head_partition,
    compute_mechanism_diagnostics,
    make_study32_muon,
)
from self_replay_s29 import (  # noqa: E402
    build_mixed_train_file,
    generate_base_self_replay,
    write_jsonl,
)
import study_s29 as s29  # noqa: E402

SEQ_LEN = 512
REPLAY_SEED_T10 = 29000
PROBE_SEED = 32999
SOFT_STOP_SECONDS = 8400
REPLAY_RATIO = 0.05


def attn_weights(lm: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return {
        name: p for name, p in lm.named_parameters()
        if p.ndim == 2 and ".attn." in name and name.endswith((".q.weight", ".k.weight", ".v.weight", ".o.weight"))
    }


def matrix_group_key(name: str, headwise: bool, n_head: int = 8, n_kv_head: int = 2) -> str:
    if ".moe.experts." in name:
        return "routed_only"
    if ".moe.shared." in name:
        return "shared_only"
    if ".attn." in name:
        if not headwise:
            return "attn_unpart"
        part = attn_head_partition(name, n_head, n_kv_head)
        if part == (n_head, 0):
            return "attn_q"
        if part == (n_kv_head, 0):
            return "attn_kv"
        if part == (n_head, 1):
            return "attn_o"
    raise ValueError(f"unexpected parameter name in Study 33 scope: {name}")


def compute_norm_and_cosine(
    deltas_a: dict[str, torch.Tensor],
    deltas_b: dict[str, torch.Tensor],
) -> dict:
    """Compute global, routed, and shared norm-ratio and cosine alignment between two delta dicts."""
    raw = compute_mechanism_diagnostics(deltas_a, deltas_b, [])
    out: dict = {}
    for key in ("alignment_all", "alignment_routed", "alignment_shared"):
        stats = raw.get(key, {})
        if not stats:
            out[key] = {}
        else:
            out[key] = {
                "matrices": stats["matrices"],
                "norm_a": stats["norm_0pct"],
                "norm_b": stats["norm_replay"],
                "norm_ratio": stats["norm_ratio"],
                "cosine_global": stats["cosine_global"],
                "cosine_mean_per_matrix": stats["cosine_mean_per_matrix"],
                "cosine_min_per_matrix": stats["cosine_min_per_matrix"],
                "rel_l2_diff": stats["rel_l2_diff"],
            }
    return out


@dataclass(frozen=True)
class Plan33:
    name: str
    seed: int
    muon_lr: float
    muon_wd: float = 0.1
    ns_steps: int = 5
    scope: str = "all"
    shared_lr: float = 0.0004
    attn_lr: float = 0.0004
    ns_schedule: str = "keller"
    headwise_attn: bool = False
    mix_key: str = "t10_5pct"
    steps: int = 243
    checkpoints: tuple[int, ...] = (243,)
    capture_deltas: bool = False
    lr: float = 1e-4
    kind: str = "hybrid_muon"
    muon_mode: str = "standard"

    def config(self) -> dict:
        return {
            "muon_lr": self.muon_lr,
            "muon_wd": self.muon_wd,
            "ns_steps": self.ns_steps,
            "scope": self.scope,
            "shared_lr": self.shared_lr,
            "attn_lr": self.attn_lr if self.scope == "attn_plus_mlp" else None,
            "ns_schedule": self.ns_schedule,
            "headwise_attn": self.headwise_attn,
            "mix_key": self.mix_key,
            "steps": self.steps,
            "checkpoints": self.checkpoints,
        }


ARMS: tuple[Plan33, ...] = (
    Plan33("MLP_Keller_4e3_5pct_s1234", 1234, 0.004, shared_lr=0.0004, scope="all",
           ns_schedule="keller", headwise_attn=False, capture_deltas=False),
    Plan33("MLP_Keller_4e3_5pct_s4242", 4242, 0.004, shared_lr=0.0004, scope="all",
           ns_schedule="keller", headwise_attn=False, capture_deltas=False),
    Plan33("MLP_Keller_4p6e3_5pct_s1234", 1234, 0.0046, shared_lr=0.00046, scope="all",
           ns_schedule="keller", headwise_attn=False, capture_deltas=True),
    Plan33("MLP_Keller_4p6e3_5pct_s4242", 4242, 0.0046, shared_lr=0.00046, scope="all",
           ns_schedule="keller", headwise_attn=False, capture_deltas=True),
    Plan33("MLP_DSv4_4e3_5pct_s1234", 1234, 0.004, shared_lr=0.0004, scope="all",
           ns_schedule="deepseek_v4", headwise_attn=False, capture_deltas=True),
    Plan33("MLP_DSv4_4e3_5pct_s4242", 4242, 0.004, shared_lr=0.0004, scope="all",
           ns_schedule="deepseek_v4", headwise_attn=False, capture_deltas=True),
    Plan33("AttnUnpart_MLP_4e3_5pct_s1234", 1234, 0.004, shared_lr=0.0004, attn_lr=0.0004,
           scope="attn_plus_mlp", ns_schedule="keller", headwise_attn=False, capture_deltas=False),
    Plan33("AttnUnpart_MLP_4e3_5pct_s4242", 4242, 0.004, shared_lr=0.0004, attn_lr=0.0004,
           scope="attn_plus_mlp", ns_schedule="keller", headwise_attn=False, capture_deltas=False),
    Plan33("AttnHeadwise_MLP_4e3_5pct_s1234", 1234, 0.004, shared_lr=0.0004, attn_lr=0.0004,
           scope="attn_plus_mlp", ns_schedule="keller", headwise_attn=True, capture_deltas=False),
    Plan33("AttnHeadwise_MLP_4e3_5pct_s4242", 4242, 0.004, shared_lr=0.0004, attn_lr=0.0004,
           scope="attn_plus_mlp", ns_schedule="keller", headwise_attn=True, capture_deltas=False),
)
ARM_NAMES = ("Base", *(p.name for p in ARMS))
REPORTS = frozenset({"summary.json", "norm_matching.json", *(f"{name}.json" for name in ARM_NAMES)})
MANIFEST = "SHA256SUMS.txt"


_no_grad = torch.no_grad


@_no_grad()
def eval_probe_nll(lm: torch.nn.Module, probe_rows: list[dict], device: str, batch_size: int = 2) -> float:
    """Mean causal NLL on disjoint T=1.0 base continuations; NLL(theta) - NLL(base) == empirical KL(p_base || p_theta)."""
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    lm.eval()
    total_nll = 0.0
    total_tok = 0
    amp = device.startswith("cuda")
    for i in range(0, len(probe_rows), batch_size):
        chunk = probe_rows[i : i + batch_size]
        ids = torch.tensor([r["input_ids"] for r in chunk], dtype=torch.long, device=device)
        valid = torch.ones_like(ids, dtype=torch.bool)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = lm(ids, valid)
            logits = out[0] if isinstance(out, tuple) else out
        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), reduction="sum")
        total_nll += float(loss.item())
        total_tok += int(shift_labels.numel())
        del out, logits, shift_logits
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return total_nll / max(total_tok, 1)


def run_gpu_study(mount: Path, repo: Path, base_source: Path, *, max_seconds: int = SOFT_STOP_SECONDS,
                  device: str = "cuda", smoke: bool = False) -> dict:
    import study_s26 as s26
    import study_s18 as s18
    import runtime_s16 as s16
    import runtime_s12 as s12

    started = time.monotonic()
    deadline = started + max_seconds
    if device == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("native CUDA BF16 required")
        torch.set_float32_matmul_precision("highest")

    out_dir = mount / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = mount / "_work"
    work.mkdir(parents=True, exist_ok=True)
    s16.REPO = repo

    class Journal33(s26.Journal):
        def save(self, **fields):
            self.state.update(fields)
            s12.write_json(self.path, self.state)
            paths = sorted(p for p in self.root.iterdir() if p.name != MANIFEST)
            if any(p.name not in REPORTS or p.is_symlink() or not p.is_file() for p in paths):
                raise ValueError(f"unexpected report file in {self.root}: {[p.name for p in paths]}")
            tmp = self.root / ".manifest.tmp"
            tmp.write_text("".join(f"{s12.sha256(p)}  {p.name}\n" for p in paths))
            tmp.replace(self.root / MANIFEST)

        def update_arm(self, name, report, **fields):
            if name not in ARM_NAMES:
                raise ValueError(f"unknown arm {name}")
            s12.write_json(self.root / f"{name}.json", report)
            self.state["arms"][name] = report
            self.save(**fields)

    sig = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    journal = Journal33(out_dir, lambda: None, sig)
    journal.state.update(
        study="study33_attn_mlp_dsv4_2seed_dr2",
        hardware="GPU" if device == "cuda" else "CPU",
        seq_len=SEQ_LEN,
    )
    journal.save(status="RUNNING", phase="staging")

    inp, adapter, staged = s29.stage_compact_inputs(work, mount, repo, device)
    sft = s26.load_harness(repo)
    counts = s18.audit_staged(sft, staged)

    bundle, mlp_weights, marker, marker_ids, checks = s26.base_model(sft, adapter, device, s12.INPUT_ARCHIVE_SHA256)
    s26.import_base(base_source, journal, checks)
    lm = bundle.model
    tok = bundle.artifacts.tokenizer
    n_head = int(bundle.spec.get("n_head", 8))
    n_kv_head = int(bundle.spec.get("n_kv_head", 2))
    att_w = attn_weights(lm)
    if len(att_w) != 32:
        raise RuntimeError(f"Expected 32 attention matrices on dryrun2-1234, got {len(att_w)}")

    scopes = s26.partition(mlp_weights)
    scopes["attn_plus_mlp"] = {**mlp_weights, **att_w}
    scoped_frozen = s26.scoped_frozen(lm, scopes, marker, marker_ids)
    if scoped_frozen["all"] != checks["frozen_sha256"]:
        raise s26.RoutingError("all-MLP freeze digest differs from step-zero Base")

    # Save step-zero MLP weights in FP16 on CPU for exact delta capture
    base_mlp_cpu = {name: w.detach().cpu().to(torch.float16) for name, w in mlp_weights.items()}

    geom_mlp = s26.SpectralReference(mlp_weights)
    geom_attn = s26.SpectralReference(att_w)
    geom_all = copy(geom_mlp)
    geom_all.groups = geom_mlp.groups + geom_attn.groups
    geometry = {"all": geom_mlp, "attn_plus_mlp": geom_all}

    vocab_size = int(bundle.spec.get("vocab_size", tok.get_vocab_size()))
    bos_id = tok.token_to_id("<|begin_of_text|>") or int(bundle.special["bos_id"])
    eos_id = tok.token_to_id("<|end_of_text|>") or int(bundle.special["eos_id"])

    n_gen = 4 if smoke else 240
    n_probe = 4 if smoke else 64
    gen_len = 16 if smoke else SEQ_LEN
    print(f"[S33] Generating T=1.0 replay buffer (n={n_gen}) + disjoint probe (n={n_probe})...", flush=True)
    t10_rows, t10_stats = generate_base_self_replay(
        lm, bos_id, eos_id, vocab_size, forbidden_ids=marker_ids,
        n_rows=n_gen, seq_len=gen_len, seed=REPLAY_SEED_T10, batch_size=min(64, n_gen),
        device=device, use_bf16=(device == "cuda"),
    )
    t10_stats["sha256"] = write_jsonl(work / "replay_t10.jsonl", t10_rows)
    probe_rows, probe_stats = generate_base_self_replay(
        lm, bos_id, eos_id, vocab_size, forbidden_ids=marker_ids,
        n_rows=n_probe, seq_len=gen_len, seed=PROBE_SEED, batch_size=min(64, n_probe),
        device=device, use_bf16=(device == "cuda"),
    )
    probe_stats["sha256"] = write_jsonl(work / "probe_t10.jsonl", probe_rows)

    base_probe_nll = eval_probe_nll(lm, probe_rows, device, batch_size=2)
    print(f"[S33] Base probe NLL={base_probe_nll:.4f}", flush=True)

    del lm, bundle, mlp_weights, att_w, marker, scopes
    if device == "cuda":
        torch.cuda.empty_cache()

    if smoke:
        journal.save(status="SMOKE_PASS", base_probe_nll=base_probe_nll, t10_stats=t10_stats)
        print("STUDY33_SMOKE_PASS", flush=True)
        return journal.state

    chat_path = staged / "a4_train.jsonl"
    eval_path = staged / "dev.jsonl"
    p05 = work / "train_t10_5pct.jsonl"
    mix_meta = {"t10_5pct": build_mixed_train_file(chat_path, t10_rows, p05, REPLAY_RATIO)}
    mix_paths = {"t10_5pct": p05}

    journal.save(
        staged_rows=counts,
        scoped_frozen_sha256=scoped_frozen,
        replay_stats=t10_stats,
        probe_stats={**probe_stats, "base_probe_nll": round(base_probe_nll, 6)},
        mix_metadata=mix_meta,
    )

    captured_deltas: dict[str, dict[str, torch.Tensor]] = {}
    arm_probe_kl: dict[str, dict] = {}

    class Arm33(s26.Arm):
        def enable_mlp(self, lm, dtmask):
            mlp_w = s26.target_weights(lm, dtmask, self.target_count)
            if self.plan.scope == "attn_plus_mlp":
                self.weights = {**mlp_w, **attn_weights(lm)}
            else:
                self.weights = mlp_w
            s26.set_scope(lm, self.weights)
            self.initial_norms = {name: float(w.detach().double().norm().item()) for name, w in self.weights.items()}
            self.all_experts_banks = None
            return {"method": self.plan.scope, "targets": len(self.weights)}

        def build_optimizer(self, native, params, **kwargs):
            params = list(params)
            muon_cls = make_study32_muon(native)
            with patch.object(native, "Muon", muon_cls):
                optimizer = native.build_optimizer(params, **kwargs)
            muon = dict(optimizer.named)["muon"]
            name_by_id = {id(p): name for name, p in params
                          if p.requires_grad and p is not kwargs["marker_param"]}
            original, = muon.param_groups
            muon.param_groups.clear()

            grouped: dict[str, list[torch.nn.Parameter]] = {}
            for p in original["params"]:
                gkey = matrix_group_key(name_by_id[id(p)], self.plan.headwise_attn, n_head, n_kv_head)
                grouped.setdefault(gkey, []).append(p)

            spec_map = {
                "routed_only": (self.plan.muon_lr, self.plan.ns_schedule, None),
                "shared_only": (self.plan.shared_lr, self.plan.ns_schedule, None),
                "attn_unpart": (self.plan.attn_lr, "keller", None),
                "attn_q": (self.plan.attn_lr, "keller", (n_head, 0)),
                "attn_kv": (self.plan.attn_lr, "keller", (n_kv_head, 0)),
                "attn_o": (self.plan.attn_lr, "keller", (n_head, 1)),
            }
            for gkey in ("routed_only", "shared_only", "attn_unpart", "attn_q", "attn_kv", "attn_o"):
                if gkey not in grouped:
                    continue
                glr, gns, ghp = spec_map[gkey]
                muon.add_param_group({
                    **original,
                    "params": grouped[gkey],
                    "lr": glr,
                    "base_lr": glr,
                    "weight_decay": self.plan.muon_wd,
                    "ns_steps": self.plan.ns_steps,
                    "ns_schedule": gns,
                    "head_partition": ghp,
                    "moe_scope": gkey,
                })
            optimizer.meta.update(rule="Study33 Muon-only (MLP + optional Headwise Attention)", **self.plan.config())
            return optimizer

        def routing_check(self):
            optimizers = dict(self.opt.named)
            if set(optimizers) != {"muon", "adamw"}:
                raise s26.RoutingError("native hybrid optimizer inventory differs")
            muon = optimizers["muon"]
            routed_ids = {id(p) for g in muon.param_groups for p in g["params"]}
            expected_ids = {id(w) for w in self.weights.values()}
            if routed_ids != expected_ids:
                raise s26.RoutingError(f"Muon param set mismatch: {len(routed_ids)} vs {len(expected_ids)}")
            if any(set(st) != {"buf"} for st in muon.state.values()):
                raise s26.RoutingError("Non-Muon optimizer state detected")
            return {
                "muon_matrices": len(expected_ids),
                "muon_params": sum(w.numel() for w in self.weights.values()),
                "param_groups": [
                    {"scope": g["moe_scope"], "count": len(g["params"]), "base_lr": g["base_lr"],
                     "ns_schedule": g["ns_schedule"], "head_partition": g["head_partition"]}
                    for g in muon.param_groups
                ],
                **self.plan.config(),
            }

        def evaluate(self, step, bundle, wrapper, rows, micro_tokens, opt, train_seconds):
            super().evaluate(step, bundle, wrapper, rows, micro_tokens, opt, train_seconds)
            probe_nll = eval_probe_nll(bundle.model, probe_rows, self.device, batch_size=2)
            kl_est = probe_nll - base_probe_nll
            self.checkpoints[-1]["base_probe_nll"] = round(probe_nll, 6)
            self.checkpoints[-1]["base_probe_kl_nats"] = round(kl_est, 6)
            arm_probe_kl[self.plan.name] = {"base_probe_nll": round(probe_nll, 6), "base_probe_kl_nats": round(kl_est, 6)}
            if self.plan.capture_deltas:
                captured_deltas[self.plan.name] = {
                    name: (w.detach().cpu().float() - base_mlp_cpu[name].float()).to(torch.float16)
                    for name, w in self.weights.items()
                    if name in base_mlp_cpu
                }
            self.journal.update_arm(self.plan.name, self.report("RUNNING"))
            bundle.model.train()

    def run_one(plan: Plan33):
        if journal.state["arms"].get(plan.name, {}).get("status") in {"COMPLETE", "NONFINITE"}:
            return
        if time.monotonic() >= deadline:
            raise s26.StopStudy("WALL_DEADLINE")
        rdir = work / "_resume" / plan.name
        if rdir.exists():
            shutil.rmtree(rdir)
        rdir.mkdir(parents=True, exist_ok=True)
        journal.save(phase=plan.name)
        print(
            f"[S33] === BEGIN {plan.name} (seed={plan.seed}, lr={plan.muon_lr}/{plan.shared_lr}, "
            f"scope={plan.scope}, ns={plan.ns_schedule}, headwise={plan.headwise_attn}, mix={plan.mix_key}) ===",
            flush=True,
        )
        t0 = time.monotonic()
        arm = Arm33(plan, sft, inp, geometry[plan.scope], journal, device, rdir, deadline, checkpoints=plan.checkpoints)
        args = sft.parse_args(s29.arm_args_29(plan, adapter, mix_paths[plan.mix_key], eval_path, rdir, device))
        res = s26.run_arm(arm, args)
        res["arm_wall_seconds"] = round(time.monotonic() - t0, 2)
        res["mix_meta"] = mix_meta[plan.mix_key]
        journal.update_arm(plan.name, res)
        cp = res["checkpoints"][-1]
        sl = cp["delta_bpb_by_slice"]
        print(
            f"[S33] DONE {plan.name}: nll={cp['eval_nll']:.4f} closed={cp['closed']}/32 rep={cp['rep_rate']*100:.1f}% "
            f"dbpb={cp['delta_bpb_all']:+.4f} max={cp['max_slice']:+.4f} >0.05={cp['slices_over_0.05']} "
            f"math={sl['math']:+.4f} en={sl['en']:+.4f} sci={sl['sci']:+.4f} te={sl['te']:+.4f} "
            f"base_kl={cp.get('base_probe_kl_nats', 0.0):+.4f} wall={res['arm_wall_seconds']}s",
            flush=True,
        )
        del sft.study, arm
        shutil.rmtree(rdir, ignore_errors=True)
        if device == "cuda":
            torch.cuda.empty_cache()

    status, stop_reason = "DONE", None
    try:
        for plan in ARMS:
            run_one(plan)
    except s26.StopStudy as exc:
        status, stop_reason = "STOPPED", str(exc)
        print(f"[S33] STOPPED: {stop_reason}", flush=True)
    except Exception:
        status, stop_reason = "ERROR", traceback.format_exc()
        print(f"[S33] ERROR:\n{stop_reason}", flush=True)
        raise
    finally:
        norm_matching: dict = {
            "base_probe_nll": round(base_probe_nll, 6),
            "arm_probe_kl": arm_probe_kl,
        }
        for seed in (1234, 4242):
            k_name = f"MLP_Keller_4p6e3_5pct_s{seed}"
            d_name = f"MLP_DSv4_4e3_5pct_s{seed}"
            if k_name in captured_deltas and d_name in captured_deltas:
                norm_matching[f"dsv4_vs_keller_4p6e3_s{seed}"] = compute_norm_and_cosine(
                    captured_deltas[k_name],
                    captured_deltas[d_name],
                )
        s12.write_json(out_dir / "norm_matching.json", norm_matching)
        print("[S33] NORM_MATCHING:", json.dumps(norm_matching), flush=True)
        captured_deltas.clear()
        journal.save(
            status=status,
            stop_reason=stop_reason,
            norm_matching_summary=norm_matching,
            total_wall_seconds=round(time.monotonic() - started, 2),
        )
    return journal.state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mount", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--base-source", type=Path, required=True)
    ap.add_argument("--max-seconds", type=int, default=SOFT_STOP_SECONDS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    state = run_gpu_study(args.mount, args.repo, args.base_source, max_seconds=args.max_seconds,
                          device=args.device, smoke=args.smoke)
    print("STUDY33_EXIT", json.dumps({"status": state["status"], "arms": list(state["arms"].keys())}), flush=True)


if __name__ == "__main__":
    main()
```
