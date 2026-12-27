"""Study 46: Sequential Stage 2 (Muon SimPO) -> Stage 3 (Muon RLVR) Composition & Reference-Anchor Law
on 3:1 Gated DeltaNet + 256E MoE (Qwen/Qwen3.6-35B-A3B, 100% Muon-only, FreezeShared)."""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study43_deltanet_rlvr_seed2_lowlr_cfa",
    STUDIES / "study42_deltanet_rlvr_hiddencfa_qrestore",
    STUDIES / "study40_deltanet_echo_amnesia_hiddencfa",
    STUDIES / "study38_deltanet_35b_muon_pref_cfa",
    STUDIES / "study28_qwen36_35b_deltanet_muon_rlvr",
    STUDIES / "study19_esrl_moe_rlvr",
    STUDIES / "study17_rdc_moe_rlvr",
    STUDIES / "study15_qwen15moe_rlvr",
    STUDIES / "study11_moe_transfer" / "exec",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

SEED = 7777
CODE_EVAL_SEED = 7777
S2_STEPS = 24
S2_BATCH_PAIRS = 8
S2_TRAIN_PAIRS = S2_STEPS * S2_BATCH_PAIRS  # 192 pairs
S3_STEPS = 4
S3_PPS = 8
S3_K = 4
S3_MAX_NEW = 768
CFA_POOL_N = 64
CFA_SEQ_LEN = 128
CFA_BATCH = 4
CFA_SEED = 46000
ECHO_PROBE_PAIRS = 16
ECHO_SEQ_LEN = 128
MANIFEST = "SHA256SUMS.txt"


@dataclass(frozen=True)
class ArmPlan46:
    name: str
    stage2: str          # none | plain_simpo | hcfa4_simpo
    stage3: str          # none | plain_rlvr | rlvr_hcfa2_base | rlvr_hcfa2_stage2
    s2_lr: float = 1e-4
    s2_cfa_lambda: float = 0.0
    s3_lr: float = 1e-4
    s3_cfa_lambda: float = 0.0
    s3_anchor_ref: str = "none"  # none | base | stage2
    freeze_shared: bool = True
    partition_qkv: bool = True


ARMS_46: tuple[ArmPlan46, ...] = (
    ArmPlan46("Base_36B", "none", "none", s2_lr=0.0, s3_lr=0.0),
    ArmPlan46("S2_PlainSimPO", "plain_simpo", "none", s2_lr=1e-4, s2_cfa_lambda=0.0, s3_lr=0.0),
    ArmPlan46("S2_PlainSimPO_to_S3_PlainRLVR", "plain_simpo", "plain_rlvr", s2_lr=1e-4, s2_cfa_lambda=0.0, s3_lr=1e-4, s3_cfa_lambda=0.0, s3_anchor_ref="none"),
    ArmPlan46("S2_HCFA4_to_S3_HCFA2_AnchorBase", "hcfa4_simpo", "rlvr_hcfa2_base", s2_lr=1e-4, s2_cfa_lambda=4.0, s3_lr=1e-4, s3_cfa_lambda=2.0, s3_anchor_ref="base"),
    ArmPlan46("S2_HCFA4_to_S3_HCFA2_AnchorStage2", "hcfa4_simpo", "rlvr_hcfa2_stage2", s2_lr=1e-4, s2_cfa_lambda=4.0, s3_lr=1e-4, s3_cfa_lambda=2.0, s3_anchor_ref="stage2"),
)
ALL_ARM_NAMES = tuple(p.name for p in ARMS_46)


@torch.no_grad()
def snapshot_active_weights(learner) -> dict[str, torch.Tensor]:
    """Snapshot FP32 master weights on CPU so Stage 3 arms share a bit-identical Stage 2 starting point."""
    return {
        name: master.detach().cpu().clone()
        for name, master in zip(learner.active_names, learner.masters, strict=True)
    }


@torch.no_grad()
def load_stage2_weights_and_fresh_muon(
    learner,
    snap: dict[str, torch.Tensor],
    *,
    muon_lr: float,
    freeze_shared: bool = True,
    partition_qkv: bool = True,
    ns_steps: int = 5,
) -> dict[str, Any]:
    """Configure a fresh Stage 3 Muon optimizer starting from Stage 2 weights while preserving Base `learner.initial`."""
    routing = learner.configure(
        muon_lr=muon_lr,
        use_muonh=False,
        freeze_shared=freeze_shared,
        partition_qkv=partition_qkv,
        muon_wd=0.0,
        ns_steps=ns_steps,
    )
    assert set(snap.keys()) == set(learner.active_names), "Stage 2 snapshot key mismatch"
    for name, param, master in zip(learner.active_names, learner.params, learner.masters, strict=True):
        w = snap[name]
        master.copy_(w.to(device=master.device, dtype=master.dtype))
        param.copy_(w.to(device=param.device, dtype=param.dtype))
        param.grad = None
    return routing


@torch.no_grad()
def stage_delta_frobenius(learner, snap: dict[str, torch.Tensor]) -> float:
    """Exact Frobenius norm ||W_stage3 - W_stage2||_F across active Stage 3 matrices."""
    sq = 0.0
    for name, master in zip(learner.active_names, learner.masters, strict=True):
        diff = master.detach().double() - snap[name].to(device=master.device, dtype=torch.float64)
        sq += float((diff * diff).sum().item())
    return round(math.sqrt(max(sq, 0.0)), 6)


def run_study46(
    mount: Path,
    model_dir: Path,
    *,
    max_seconds: int = 3600,
    hourly_usd: float = 4.54,
    cap_usd: float = 6.00,
    commit_fn=None,
) -> dict[str, Any]:
    from muon_learner_s28 import MuonLearner36B
    from pref_s38 import (
        MAX_SEQ_LEN,
        branch_logp,
        build_hidden_cfa_cache_36b,
        deltanet_vs_fullattn_displacement,
        encode_pref_pair,
        eval_pref_split,
        hidden_cfa_loss_36b,
        paired_bootstrap_ci,
        sha256_file,
        simpo_pair_loss,
        strong_base_forgetting_breakdown,
        text_vocab_size,
        verify_pref_inputs,
    )
    from pref_s40 import build_echo_probe_tensors, compute_echo_metrics, extract_hidden_probe
    from rlvr_s43 import summarize_grad_geometry, train_rlvr_step_s43
    from study_io import verify as verify_rl
    from train_s28 import DetailedVerifier, eval_policy_36b, make_policy_36b, tokenize

    started = time.monotonic()
    deadline = started + max_seconds
    source = mount / "inputs"
    out = mount / "reports"
    out.mkdir(parents=True, exist_ok=True)
    commit = commit_fn or (lambda: None)

    def save_manifest():
        paths = sorted(p for p in out.iterdir() if p.name != MANIFEST and p.is_file())
        tmp = out / ".manifest.tmp"
        tmp.write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in paths))
        tmp.replace(out / MANIFEST)
        commit()

    def write_json(name: str, obj: dict):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        save_manifest()

    with tempfile.TemporaryDirectory(prefix="s46-work-") as td:
        inputs = Path(td) / "inputs"
        shutil.copytree(source, inputs)
        train_rl, held_rl = verify_rl(inputs)
        held_64 = held_rl[:64]
        pref_train_raw, pref_eval_raw = verify_pref_inputs(inputs)

        print("[S46] Loading Qwen/Qwen3.6-35B-A3B (3:1 Gated DeltaNet + 256E MoE, Stage 2 -> Stage 3)...", flush=True)
        model, tok, routers = make_policy_36b(model_dir, dry=False)
        model.config.use_cache = False
        device = next(model.parameters()).device
        learner = MuonLearner36B(model)

        # Deterministic Stage 2 preference & Stage 3 RLVR splits
        pref_train_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_train_raw[:S2_TRAIN_PAIRS]]
        pref_eval_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_eval_raw]
        rng_rl = random.Random(SEED)
        train_shuffled = list(train_rl)
        rng_rl.shuffle(train_shuffled)
        rl_batches = [tokenize(tok, train_shuffled[s * S3_PPS : (s + 1) * S3_PPS]) for s in range(S3_STEPS)]
        held_64_tok = tokenize(tok, held_64)

        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        echo_ids, echo_mask = build_echo_probe_tensors(pref_eval_enc, n_pairs=ECHO_PROBE_PAIRS, seq_len=ECHO_SEQ_LEN, pad_id=pad_id)

        print("[S46] Caching Base pref ref log-probs, ECHO hidden states, & Base Rand Hidden-CFA anchors...", flush=True)
        t_ref = time.monotonic()
        ref_eval_summary, ref_eval_rows = eval_pref_split(model, pref_eval_enc, device, ref_scores=None)
        h_base_echo = extract_hidden_probe(model, echo_ids, device, batch_size=8)
        cfa_base = build_hidden_cfa_cache_36b(
            model, text_vocab_size(model), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
            seed=CFA_SEED, device=device, batch_size=4,
        )
        print(
            f"[S46] Base caches built in {time.monotonic()-t_ref:.1f}s | base pref={ref_eval_summary['pref_acc_mean']*100:.2f}% | cfa={cfa_base['stats']}",
            flush=True,
        )

        arms_done: dict[str, dict] = {}
        for name in ALL_ARM_NAMES:
            p = out / f"{name}.json"
            if p.is_file():
                arms_done[name] = json.loads(p.read_text())

        stage2_snaps: dict[str, dict[str, torch.Tensor]] = {}
        stage2_logs: dict[str, list[dict[str, Any]]] = {}
        stage2_times: dict[str, float] = {}
        stage2_intermediate_eval: dict[str, dict[str, Any]] = {}
        cfa_stage2_hcfa4: dict[str, Any] | None = None

        def ensure_stage2(tag: str, cfa_lambda: float) -> dict[str, torch.Tensor]:
            nonlocal cfa_stage2_hcfa4
            if tag in stage2_snaps:
                return stage2_snaps[tag]
            t0 = time.monotonic()
            learner.configure(
                muon_lr=1e-4,
                use_muonh=False,
                freeze_shared=True,
                partition_qkv=True,
                muon_wd=0.0,
                ns_steps=5,
            )
            step_logs: list[dict[str, Any]] = []
            model.train()
            idx_pool = list(range(S2_TRAIN_PAIRS))
            rng = random.Random(SEED)
            rng.shuffle(idx_pool)
            for step in range(1, S2_STEPS + 1):
                batch_idxs = idx_pool[(step - 1) * S2_BATCH_PAIRS : step * S2_BATCH_PAIRS]
                loss_sum, margin_sum, cfa_val = 0.0, 0.0, 0.0
                for bi in batch_idxs:
                    item = pref_train_enc[bi]
                    _, c_mean, _ = branch_logp(model, item["chosen_ids"], item["chosen_plen"], device)
                    _, r_mean, _ = branch_logp(model, item["rejected_ids"], item["rejected_plen"], device)
                    lp, mg = simpo_pair_loss(c_mean, r_mean)
                    (lp / float(S2_BATCH_PAIRS)).backward()
                    loss_sum += float(lp.detach().item()) / float(S2_BATCH_PAIRS)
                    margin_sum += mg / float(S2_BATCH_PAIRS)
                if cfa_lambda > 0.0:
                    g_anc = torch.Generator().manual_seed(SEED * 1000 + step)
                    a_idx = torch.randint(0, CFA_POOL_N, (CFA_BATCH,), generator=g_anc)
                    lcfa = hidden_cfa_loss_36b(
                        model,
                        cfa_base["anchor_ids"][a_idx].to(device),
                        cfa_base["h_star"][a_idx].to(device),
                        cfa_base["w_tilde"][a_idx].to(device),
                    )
                    (cfa_lambda * lcfa).backward()
                    cfa_val = float(lcfa.detach().item())
                gn, skipped = learner.update()
                if not math.isfinite(loss_sum) or not math.isfinite(gn):
                    raise RuntimeError(f"Non-finite in Stage2 {tag} step {step}: loss={loss_sum} gn={gn}")
                step_logs.append({
                    "step": step, "loss": round(loss_sum, 5), "margin": round(margin_sum, 5),
                    "cfa_loss": round(cfa_val, 5), "grad_norm": round(gn, 4), "zero_grad_skipped": skipped,
                })
            dt = round(time.monotonic() - t0, 2)
            stage2_snaps[tag] = snapshot_active_weights(learner)
            stage2_logs[tag] = step_logs
            stage2_times[tag] = dt

            # Fast 15s intermediate Stage-2 pref + ECHO eval (and Stage-2 Hidden-CFA cache for hcfa4_simpo)
            pref_mid, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
            h_mid = extract_hidden_probe(model, echo_ids, device, batch_size=8)
            echo_mid = compute_echo_metrics(h_mid, h_base_echo, echo_mask, model.lm_head.weight)
            disp_mid = learner.displacement_and_freeze_report()
            stage2_intermediate_eval[tag] = {
                "pref": pref_mid,
                "echo": echo_mid,
                "delta_frobenius_from_base": disp_mid["delta_frobenius_total"],
                "train_seconds": dt,
            }
            print(
                f"[S46] Stage2 {tag} ready ({dt}s): pref={pref_mid['pref_acc_mean']*100:.2f}% "
                f"ECHO cm={echo_mid['common_mode_norm']:.4f} z={echo_mid['vocab_well_z']:.2f} "
                f"dW={disp_mid['delta_frobenius_total']:.4f}",
                flush=True,
            )
            if tag == "hcfa4_simpo":
                t_c2 = time.monotonic()
                cfa_stage2_hcfa4 = build_hidden_cfa_cache_36b(
                    model, text_vocab_size(model), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
                    seed=CFA_SEED, device=device, batch_size=4,
                )
                # Confirm exact anchor_ids identity and nonzero h_star shift from Base
                assert torch.equal(cfa_stage2_hcfa4["anchor_ids"], cfa_base["anchor_ids"])
                h_shift = float((cfa_stage2_hcfa4["h_star"].float() - cfa_base["h_star"].float()).pow(2).mean().sqrt().item())
                cfa_stage2_hcfa4["stats"]["rms_shift_from_base_h_star"] = round(h_shift, 6)
                print(
                    f"[S46] Stage2 Hidden-CFA cache built in {time.monotonic()-t_c2:.1f}s | h_star_rms_shift={h_shift:.5f}",
                    flush=True,
                )
            torch.cuda.empty_cache()
            return stage2_snaps[tag]

        with closing(DetailedVerifier(inputs, (source, inputs))) as scorer:
            def run_stage3(plan: ArmPlan46, snap: dict[str, torch.Tensor]):
                t0 = time.monotonic()
                routing = load_stage2_weights_and_fresh_muon(
                    learner, snap, muon_lr=plan.s3_lr,
                    freeze_shared=plan.freeze_shared, partition_qkv=plan.partition_qkv, ns_steps=5,
                )
                if plan.s3_anchor_ref == "base":
                    active_cfa = cfa_base
                elif plan.s3_anchor_ref == "stage2":
                    assert cfa_stage2_hcfa4 is not None
                    active_cfa = cfa_stage2_hcfa4
                else:
                    active_cfa = None

                s3_logs = []
                for step in range(S3_STEPS):
                    st = train_rlvr_step_s43(
                        model, routers, tok, scorer, learner, rl_batches[step], step,
                        cfa_cache=active_cfa if plan.s3_cfa_lambda > 0.0 else None,
                        cfa_lambda=plan.s3_cfa_lambda,
                        horizon=S3_MAX_NEW,
                        seed=SEED,
                    )
                    s3_logs.append(st)
                    gstr = ""
                    if st["epochs"] and "grad_geometry" in st["epochs"][-1]:
                        gg = st["epochs"][-1]["grad_geometry"]
                        gstr = f" ratio={gg['cfa_to_rl_grad_ratio']:.3f} cos_rc={gg['cos_rl_cfa']:.3f}"
                    print(
                        f"[S46] {plan.name} S3 step {step+1}/{S3_STEPS}: mixed={st['mixed_groups']} "
                        f"upd={st['optimizer_updates']} pass={st['rollout_pass_rate']:.3f} sec={st['seconds']}{gstr}",
                        flush=True,
                    )
                torch.cuda.empty_cache()
                return routing, s3_logs, round(time.monotonic() - t0, 2)

            def eval_and_save(
                plan: ArmPlan46,
                routing: dict,
                s2_logs: list,
                s3_logs: list,
                t_s2: float,
                t_s3: float,
                t_start: float,
                s2_snap: dict[str, torch.Tensor] | None,
            ):
                disp = learner.displacement_and_freeze_report()
                arch_disp = deltanet_vs_fullattn_displacement(learner)
                assert disp["frozen_routed_digest"]["pass"], "Routed freeze violated!"
                assert disp["frozen_shared_digest"]["pass"], "Shared freeze violated!"
                s2_to_s3_dw = stage_delta_frobenius(learner, s2_snap) if s2_snap is not None else 0.0

                pref_res, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
                h_arm = extract_hidden_probe(model, echo_ids, device, batch_size=8)
                echo_res = compute_echo_metrics(h_arm, h_base_echo, echo_mask, model.lm_head.weight)
                model.eval()
                code_res = eval_policy_36b(model, routers, tok, scorer, held_64_tok, seed=CODE_EVAL_SEED)

                arm_report = {
                    "plan": asdict(plan),
                    "hardware": "one cloud GPU",
                    "seed": SEED,
                    "code_eval_seed": CODE_EVAL_SEED,
                    "routing": routing,
                    "displacement_from_base": disp,
                    "arch_displacement_from_base": arch_disp,
                    "stage2_to_stage3_delta_frobenius": s2_to_s3_dw,
                    "s3_grad_geometry_summary": summarize_grad_geometry(s3_logs),
                    "pref": pref_res,
                    "echo": echo_res,
                    "code": code_res,
                    "s3_optimizer_updates": sum(s.get("optimizer_updates", 0) for s in s3_logs),
                    "s2_train_seconds": t_s2,
                    "s3_train_seconds": t_s3,
                    "total_seconds": round(time.monotonic() - t_start, 2),
                    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
                    "s2_step_logs": s2_logs,
                    "s3_step_logs": s3_logs,
                }
                arms_done[plan.name] = arm_report
                write_json(plan.name, arm_report)
                print(
                    f"[S46] DONE {plan.name}: pref={pref_res['pref_acc_mean']*100:.2f}% "
                    f"(d_ch={pref_res['delta_chosen_lp']:+.3f} d_rj={pref_res['delta_rejected_lp']:+.3f}) | "
                    f"code p@1={code_res['pass1']*100:.2f}% ({code_res['outcomes'].get('pass',0)}/256) p@4={code_res['pass4']*100:.2f}% | "
                    f"ECHO cm={echo_res['common_mode_norm']:.4f} z={echo_res['vocab_well_z']:.2f} | "
                    f"dW_base={disp['delta_frobenius_total']:.4f} dW_s2s3={s2_to_s3_dw:.4f} wall={arm_report['total_seconds']}s",
                    flush=True,
                )

            status, stop_reason = "DONE", None
            try:
                for plan in ARMS_46:
                    if plan.name in arms_done:
                        print(f"[S46] Skipping completed arm {plan.name}", flush=True)
                        continue
                    if time.monotonic() >= deadline:
                        raise TimeoutError("SOFT_STOP_DEADLINE")
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t_start = time.monotonic()

                    if plan.stage2 == "none" and plan.stage3 == "none":
                        routing = learner.configure(muon_lr=1e-4, use_muonh=False, freeze_shared=True, partition_qkv=True, muon_wd=0.0, ns_steps=5)
                        eval_and_save(plan, routing, [], [], 0.0, 0.0, t_start, None)
                    elif plan.stage3 == "none":
                        snap = ensure_stage2(plan.stage2, plan.s2_cfa_lambda)
                        routing = load_stage2_weights_and_fresh_muon(learner, snap, muon_lr=plan.s2_lr, freeze_shared=True, partition_qkv=True, ns_steps=5)
                        eval_and_save(plan, routing, stage2_logs[plan.stage2], [], stage2_times[plan.stage2], 0.0, t_start, snap)
                    else:
                        snap = ensure_stage2(plan.stage2, plan.s2_cfa_lambda)
                        routing, s3_logs, t_s3 = run_stage3(plan, snap)
                        eval_and_save(plan, routing, stage2_logs[plan.stage2], s3_logs, stage2_times[plan.stage2], t_s3, t_start, snap)
            except TimeoutError as exc:
                status, stop_reason = "STOPPED", str(exc)

        paired: dict[str, Any] = {"pref_vs_base": {}, "code_vs_base": {}, "forgetting_vs_base": {}, "pairwise": {}}
        if "Base_36B" in arms_done:
            b_pref = arms_done["Base_36B"]["pref"]["per_pair_wins_mean"]
            bw_code = [c / 4.0 for c in arms_done["Base_36B"]["code"]["success_counts"]]
            b_sc = arms_done["Base_36B"]["code"]["success_counts"]
            for name in ALL_ARM_NAMES[1:]:
                if name in arms_done:
                    paired["pref_vs_base"][name] = paired_bootstrap_ci(arms_done[name]["pref"]["per_pair_wins_mean"], b_pref, seed=46001)
                    ac = [c / 4.0 for c in arms_done[name]["code"]["success_counts"]]
                    paired["code_vs_base"][name] = paired_bootstrap_ci(ac, bw_code, seed=46002)
                    paired["forgetting_vs_base"][name] = strong_base_forgetting_breakdown(arms_done[name]["code"]["success_counts"], b_sc)
            for a, b in combinations([n for n in ALL_ARM_NAMES[1:] if n in arms_done], 2):
                paired["pairwise"][f"{a}__vs__{b}"] = {
                    "pref": paired_bootstrap_ci(arms_done[a]["pref"]["per_pair_wins_mean"], arms_done[b]["pref"]["per_pair_wins_mean"], seed=46003),
                    "code": paired_bootstrap_ci([c / 4.0 for c in arms_done[a]["code"]["success_counts"]], [c / 4.0 for c in arms_done[b]["code"]["success_counts"]], seed=46004),
                }
        write_json("paired", paired)

        wall = round(time.monotonic() - started, 2)
        run_meta = {
            "study": "study46_deltanet_s2_to_s3_composition",
            "hardware": "one cloud GPU",
            "seed": SEED,
            "code_eval_seed": CODE_EVAL_SEED,
            "status": status,
            "stop_reason": stop_reason,
            "arms_completed": [n for n in ALL_ARM_NAMES if n in arms_done],
            "stage2_intermediate_eval": stage2_intermediate_eval,
            "cfa_base_stats": cfa_base["stats"],
            "cfa_stage2_stats": cfa_stage2_hcfa4["stats"] if cfa_stage2_hcfa4 else None,
            "total_wall_seconds": wall,
            "projected_usd": round(wall / 3600.0 * hourly_usd, 4),
        }
        write_json("run", run_meta)
        return run_meta
