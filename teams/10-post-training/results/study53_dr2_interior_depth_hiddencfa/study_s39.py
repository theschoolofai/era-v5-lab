"""Study 39: Zero-softmax Hidden-CFA (Rand) lambda frontier (4, 10) & Causal Warmup-Gated ExpertMuon-Compass on real dryrun2-1234."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study36_cfa_vs_selfreplay_muon_dr2",
    STUDIES / "study29_base_self_replay_muon_dr2",
    STUDIES / "study26_muonh_polar_express_dr2",
    STUDIES / "study18_muon_vs_adamw_fullft_mlp_dr2",
    STUDIES / "study16_sst_vs_dt_dr2",
    STUDIES / "study12_dr2_pareto",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cfa_s36 import (  # noqa: E402
    build_cfa_anchor_cache,
    build_random_anchor_ids,
    cfa_anchor_loss,
    cluster_dev_prompts,
    extract_kas_unembedding,
    forward_hidden_and_logits,
    worst_k_forgetting_curve,
)
from compass_s39 import make_compass_muon_cls  # noqa: E402
from study_s36 import (  # noqa: E402
    ANCHOR_BATCH,
    ANCHOR_MICRO,
    ANCHOR_POOL_N,
    ANCHOR_SEQ_LEN,
    BATCH,
    CFA_RAND_SEED,
    final_row,
    load_harness_s36,
)

STEPS = (61, 122, 183, 243)
FINAL_STEP = 243
SOFT_STOP_SECONDS = 2200
MANIFEST = "SHA256SUMS.txt"


@dataclass(frozen=True)
class Plan39:
    name: str
    seed: int
    muon_lr: float = 0.004
    muon_wd: float = 0.1
    ns_steps: int = 5
    scope: str = "all"
    shared_lr: float | None = 0.0004
    muon_mode: str = "standard"
    ns_schedule: str = "keller"
    anchor_mode: str = "none"   # none | hidden
    anchor_lambda: float = 0.0
    compass_start_step: int = 999999  # 1=naive, 61=warmup-gated, 999999=off
    steps: int = FINAL_STEP
    checkpoints: tuple[int, ...] = STEPS
    kind: str = "hybrid_muon"
    lr: float = 1e-4

    def config(self) -> dict[str, Any]:
        return {
            "muon_lr": self.muon_lr,
            "muon_wd": self.muon_wd,
            "ns_steps": self.ns_steps,
            "scope": self.scope,
            "shared_lr": self.shared_lr,
            "anchor_mode": self.anchor_mode,
            "anchor_lambda": self.anchor_lambda,
            "compass_start_step": self.compass_start_step,
            "steps": self.steps,
            "checkpoints": self.checkpoints,
        }


PHASE1_39: tuple[Plan39, ...] = (
    Plan39("Muon_HiddenCFA_Rand_lam4_s1234", 1234, muon_lr=0.004, shared_lr=0.0004, anchor_mode="hidden", anchor_lambda=4.0),
    Plan39("Muon_HiddenCFA_Rand_lam10_s1234", 1234, muon_lr=0.004, shared_lr=0.0004, anchor_mode="hidden", anchor_lambda=10.0),
    Plan39("Muon_Compass_Naive_4e3_s1234", 1234, muon_lr=0.004, shared_lr=0.0004, compass_start_step=1),
    Plan39("Muon_Compass_Warmup61_4p25e3_s1234", 1234, muon_lr=0.00425, shared_lr=0.000425, compass_start_step=61),
    Plan39("Muon_Plain_4p25e3_ctrl_s1234", 1234, muon_lr=0.00425, shared_lr=0.000425, compass_start_step=999999),
)
PHASE2_NAME = "Muon_s39_winner_s4242"
ARM_NAMES = ("Base", *(p.name for p in PHASE1_39), PHASE2_NAME)
REPORTS = frozenset({"summary.json", *(f"{n}.json" for n in ARM_NAMES)})


def select_s39_winner(arms: dict[str, dict]) -> dict[str, Any]:
    """Deterministic Tier-1 winner across Phase-1 HiddenCFA-Rand (lam 4, 10) and Compass arms."""
    finite = []
    for plan in PHASE1_39[:4]:
        row = final_row(arms.get(plan.name, {}))
        if row and all(math.isfinite(row[k]) for k in ("eval_nll", "closed", "max_slice")):
            finite.append((plan, row))
    tier1 = [it for it in finite if it[1]["closed"] >= 20 and it[1]["eval_nll"] <= 5.235]
    if tier1:
        plan, _ = min(tier1, key=lambda x: (x[1]["max_slice"], x[1]["eval_nll"]))
        reason = "tier1_closed_ge_20_nll_le_5.235_min_max_slice"
    elif finite:
        plan, _ = min(finite, key=lambda x: (x[1]["max_slice"], x[1]["eval_nll"]))
        reason = "tier2_fallback_min_max_slice"
    else:
        return {"selected_source_arm": None, "selected_config": None, "selected_reason": "no_finite_candidate"}
    return {"selected_source_arm": plan.name, "selected_config": plan.config(), "selected_reason": reason}


def arm_args_39(plan: Plan39, adapter: Path, train_jsonl: Path, eval_jsonl: Path, out_dir: Path, device: str) -> list[str]:
    return [
        "--adapter-config", str(adapter),
        "--train", str(train_jsonl),
        "--eval", str(eval_jsonl),
        "--method", "mlp",
        "--optimizer", plan.kind,
        "--lr", str(plan.lr),
        "--wd", "0",
        "--muon-lr", str(plan.muon_lr),
        "--marker-rows", "--marker-lr", "0.01",
        "--steps", str(plan.steps),
        "--batch", str(BATCH),
        "--seed", str(plan.seed),
        "--device", device,
        "--save-every", str(plan.steps),
        "--no-before",
        "--out", str(out_dir),
    ]


def _make_arm39_class():
    import study_s26 as s26
    import study_s18 as s18
    import modal_s16 as s16
    import modal_s12 as s12

    class Arm39(s26.Arm):
        def __init__(self, plan: Plan39, sft, inp, geometry, journal, device, resume_dir, deadline, *,
                     checkpoints, cfa_cache=None, dev_clusters=None, anchor_batch=ANCHOR_BATCH, anchor_micro=ANCHOR_MICRO):
            super().__init__(plan, sft, inp, geometry, journal, device, resume_dir, deadline, checkpoints=checkpoints)
            self.cfa_cache = cfa_cache
            self.dev_clusters = dev_clusters
            self.anchor_batch = int(anchor_batch)
            self.anchor_micro = int(anchor_micro)
            self.anchor_wall_seconds = 0.0
            self.anchor_loss_sum = 0.0
            self.anchor_steps = 0
            self.chat_gn_sum = 0.0
            self.anchor_gn_sum = 0.0
            self._compass_opt = None

        def bind(self, lm, dtmask, marker, marker_ids, params, opt, router, frozen, route, bias, spec):
            super().bind(lm, dtmask, marker, marker_ids, params, opt, router, frozen, route, bias, spec)
            # Upgrade opt.named["muon"] IN-PLACE to zero-extra-state CompassMuon so opt.step() invokes it directly!
            if self.plan.compass_start_step <= self.plan.steps:
                named = dict(opt.named)
                if "muon" not in named or named["muon"] is None:
                    raise RuntimeError("Compass arm expected 'muon' in opt.named")
                muon = named["muon"]
                CompassCls = make_compass_muon_cls(type(muon))
                muon.__class__ = CompassCls
                muon._param_names = {id(p): n for n, p in self.weights.items()}
                muon.compass_start_step = int(self.plan.compass_start_step)
                muon.compass_lr_ratio = 1.0
                muon.compass_step_count = 0
                muon.compass_applied_steps = 0
                muon.last_compass_stats = {}
                self._compass_opt = muon

        def before_clip(self, step: int, lm: torch.nn.Module, opt):
            if self.plan.anchor_mode == "hidden" and self.plan.anchor_lambda > 0.0 and self.cfa_cache is not None:
                t0 = time.perf_counter()
                chat_sq = 0.0
                for p in self.weights.values():
                    if p.grad is not None:
                        chat_sq += float(p.grad.detach().float().pow(2).sum().item())
                chat_gn = math.sqrt(chat_sq)
                g_step = torch.Generator().manual_seed(self.plan.seed * 10000 + step)
                n_pool = int(self.cfa_cache["anchor_ids"].shape[0])
                idxs = torch.randint(0, n_pool, (self.anchor_batch,), generator=g_step)
                n_micro = max(1, (self.anchor_batch + self.anchor_micro - 1) // self.anchor_micro)
                step_loss = 0.0
                for m_i in range(0, self.anchor_batch, self.anchor_micro):
                    sub = idxs[m_i : m_i + self.anchor_micro]
                    a_ids = self.cfa_cache["anchor_ids"][sub].to(self.device)
                    h_star = self.cfa_cache["h_star"][sub].to(self.device)
                    w_tilde = self.cfa_cache["w_tilde"][sub].to(self.device)
                    with torch.autocast(device_type=torch.device(self.device).type, dtype=torch.bfloat16, enabled=(self.device == "cuda")):
                        l_anc = cfa_anchor_loss(
                            lm, a_ids, mode="hidden", E_norm=None, mu_star=None, h_star=h_star,
                            w_tilde=w_tilde, use_varentropy=True,
                        )
                    scaled = (self.plan.anchor_lambda / float(n_micro)) * l_anc
                    scaled.backward()
                    step_loss += float(l_anc.detach().item()) / float(n_micro)
                tot_sq = 0.0
                for p in self.weights.values():
                    if p.grad is not None:
                        tot_sq += float(p.grad.detach().float().pow(2).sum().item())
                anc_gn = math.sqrt(max(0.0, tot_sq - chat_sq))
                self.anchor_wall_seconds += time.perf_counter() - t0
                self.anchor_loss_sum += step_loss
                self.anchor_steps += 1
                self.chat_gn_sum += chat_gn
                self.anchor_gn_sum += anc_gn

        def evaluate(self, step, bundle, wrapper, rows, micro_tokens, opt, train_seconds):
            if any(row["step"] == step for row in self.checkpoints):
                return
            row, _retained = s18.evaluate(
                self.sft, step, bundle, wrapper, rows, micro_tokens, self.inp, self.device,
                self.journal.state["base_heldout"], self.geometry, self.weights,
                self.telemetry(train_seconds), self.check_deadline,
            )
            sdeltas = row.get("delta_bpb_by_slice") or {}
            row["worst_k"] = worst_k_forgetting_curve(sdeltas)
            for sname in ("math", "code", "en", "sci", "te", "hi", "ta", "bn"):
                if sname in sdeltas:
                    row[f"slice_{sname}_bpb"] = float(sdeltas[sname])
            if self.dev_clusters and step == self.plan.steps:
                cl = self.dev_clusters["clusters"]
                rep_rows = [rows[idxs[0]] for idxs in cl.values() if idxs[0] < len(rows)]
                if rep_rows:
                    u_prompts = s16.ids_for_probe(rep_rows, len(rep_rows))
                    with torch.no_grad():
                        u_gens = s16.greedy_many(bundle, u_prompts, s16.CONFIG["max_new"])
                    u_recs = [self.sft.judge(bundle, p, g) for p, g in zip(u_prompts, u_gens, strict=True)]
                    u_closed = sum(1 for r in u_recs if r["closed_im_end"])
                    u_rep = sum(1 for r in u_recs if r["rep_loop"])
                    row["distinct_prompt_clusters"] = len(u_recs)
                    row["clusters_any_closed"] = u_closed
                    row["cluster_mean_closure"] = u_closed / len(u_recs)
                    row["cluster_rep_rate"] = u_rep / len(u_recs)
            row["anchor_wall_seconds"] = round(self.anchor_wall_seconds, 3)
            row["anchor_loss_mean"] = round(self.anchor_loss_sum / max(self.anchor_steps, 1), 6) if self.anchor_steps else 0.0
            row["anchor_to_chat_gn_ratio"] = round(self.anchor_gn_sum / max(self.chat_gn_sum, 1e-12), 4) if self.chat_gn_sum > 0 else 0.0
            if self._compass_opt is not None:
                row["compass_stats"] = dict(self._compass_opt.last_compass_stats)
                row["compass_applied_steps"] = int(self._compass_opt.compass_applied_steps)
            bundle.model.train()
            self.checkpoints.append(row)
            s12.write_json(self.partial, self.checkpoints)
            self.journal.update_arm(self.plan.name, self.report("RUNNING"))
            s26.event("CHECKPOINT", arm=self.plan.name, step=step, eval_nll=row["eval_nll"],
                      closed=row["closed"], max_slice=row["max_slice"], worst_k=row["worst_k"])

    return Arm39


def run_study39(mount: Path, repo: Path, base_source: Path, *, max_seconds: int = SOFT_STOP_SECONDS,
                device: str = "cuda", smoke: bool = False, commit_fn=None, work_dir: Path | None = None,
                out_dir_override: Path | None = None) -> dict[str, Any]:
    import hashlib
    import study_s29 as s29
    import study_s26 as s26
    import study_s18 as s18
    import modal_s16 as s16
    import modal_s12 as s12

    started = time.monotonic()
    deadline = started + max_seconds
    if device == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("native CUDA BF16 required")
        torch.set_float32_matmul_precision("highest")

    out_dir = out_dir_override if out_dir_override is not None else (mount / "out")
    out_dir.mkdir(parents=True, exist_ok=True)
    work = work_dir if work_dir is not None else (mount / "_work")
    work.mkdir(parents=True, exist_ok=True)
    s16.REPO = repo

    class Journal39(s26.Journal):
        def save(self, **fields):
            self.state.update(fields)
            s12.write_json(self.path, self.state)
            paths = sorted(p for p in self.root.iterdir() if p.name != MANIFEST)
            if any(p.name not in REPORTS or p.is_symlink() or not p.is_file() for p in paths):
                raise ValueError(f"unexpected report file in {self.root}: {[p.name for p in paths]}")
            tmp = self.root / ".manifest.tmp"
            tmp.write_text("".join(f"{s12.sha256(p)}  {p.name}\n" for p in paths))
            tmp.replace(self.root / MANIFEST)
            self.commit()

        def update_arm(self, name, report, **fields):
            if name not in ARM_NAMES:
                raise ValueError(f"unknown arm {name}")
            s12.write_json(self.root / f"{name}.json", report)
            self.state["arms"][name] = report
            self.save(**fields)

    sig = hashlib.sha256(
        (Path(__file__).read_bytes() + (HERE / "compass_s39.py").read_bytes())
    ).hexdigest()
    journal = Journal39(out_dir, commit_fn or (lambda: None), sig)
    journal.state.update(
        study="study39_hiddencfa_frontier_compass_dr2",
        hardware=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    )
    journal.save(status="RUNNING", phase="staging")

    inp, adapter, staged = s29.stage_compact_inputs(work, mount, repo, device)
    sft = load_harness_s36(repo)
    counts = s18.audit_staged(sft, staged)

    bundle, weights, marker, marker_ids, checks = s26.base_model(sft, adapter, device, s12.INPUT_ARCHIVE_SHA256)
    s26.import_base(base_source, journal, checks)
    lm = bundle.model
    tok = bundle.artifacts.tokenizer
    from copy import copy
    scopes = s26.partition(weights)
    scoped_frozen = s26.scoped_frozen(lm, scopes, marker, marker_ids)
    if scoped_frozen["all"] != checks["frozen_sha256"]:
        raise s26.RoutingError("all-MLP freeze digest differs from step-zero Base")
    geometry = {key: s26.SpectralReference(scopes[key]) for key in ("routed_only", "shared_only")}
    geometry["all"] = copy(geometry["routed_only"])
    geometry["all"].groups = geometry["routed_only"].groups + geometry["shared_only"].groups

    vocab_size = int(bundle.spec.get("vocab_size", tok.get_vocab_size()))
    marker_id_set = set(int(x) for x in marker_ids)
    E_kas, _ = extract_kas_unembedding(lm, device)
    E_norm = (E_kas / max(float(E_kas.norm(dim=-1).mean().item()), 1e-8)).detach()
    n_anc = 4 if smoke else ANCHOR_POOL_N
    t_anc = 16 if smoke else ANCHOR_SEQ_LEN
    rand_ids = build_random_anchor_ids(vocab_size, forbidden_ids=marker_id_set, n_rows=n_anc, seq_len=t_anc, seed=CFA_RAND_SEED)
    t_c0 = time.monotonic()
    cfa_rand = build_cfa_anchor_cache(lm, rand_ids, E_norm, device=device, batch_size=min(8, n_anc), use_bf16=(device == "cuda"))
    print(f"[S39] Offline Rand Hidden-CFA cache built in {time.monotonic()-t_c0:.2f}s | {cfa_rand['stats']}", flush=True)

    del lm, bundle, weights, marker, scopes, E_kas, E_norm
    if device == "cuda":
        torch.cuda.empty_cache()

    Arm39 = _make_arm39_class()
    dev_rows = [json.loads(l) for l in (staged / "dev.jsonl").read_text().splitlines() if l.strip()]
    dev_clusters = cluster_dev_prompts(dev_rows)
    chat_path = staged / "a4_train.jsonl"
    eval_path = staged / "dev.jsonl"

    journal.save(staged_rows=counts, scoped_frozen_sha256=scoped_frozen, cfa_rand_stats=cfa_rand["stats"],
                 dev_prompt_clusters={"n_rows": dev_clusters["n_rows"], "n_unique_prompts": dev_clusters["n_unique_prompts"]})

    if smoke:
        smoke_chat = work / "smoke_chat.jsonl"
        smoke_eval = work / "smoke_eval.jsonl"
        def _trim(row, max_len=24):
            ids = row["input_ids"][:max_len]
            lm_m = row["loss_mask"][:max_len]
            if sum(lm_m) == 0:
                lm_m[-1] = 1
            return {**row, "input_ids": ids, "loss_mask": lm_m, "n_tokens": len(ids), "n_trained": sum(lm_m),
                    "prompt_len": min(row.get("prompt_len", 1), len(ids) - 1)}
        smoke_chat.write_text("\n".join(json.dumps(_trim(json.loads(l))) for l in chat_path.read_text().splitlines()[:10] if l.strip()) + "\n")
        smoke_eval.write_text("\n".join(json.dumps(_trim(r)) for r in dev_rows[:2]) + "\n")
        smoke_out = {}
        # Verify BOTH Hidden-CFA lam4 AND Compass_Naive (step>=1) on 1 real CPU DR2 step!
        for bp in (PHASE1_39[0], PHASE1_39[2]):
            sp = Plan39(bp.name, bp.seed, bp.muon_lr, bp.muon_wd, ns_steps=1, scope=bp.scope, shared_lr=bp.shared_lr,
                        anchor_mode=bp.anchor_mode, anchor_lambda=bp.anchor_lambda, compass_start_step=bp.compass_start_step,
                        steps=1, checkpoints=(1,))
            rdir = work / f"smoke_{sp.name}"
            rdir.mkdir(parents=True, exist_ok=True)
            arm = Arm39(sp, sft, inp, geometry[sp.scope], journal, device, rdir, deadline, checkpoints=(1,),
                        cfa_cache=cfa_rand if sp.anchor_mode == "hidden" else None, dev_clusters=dev_clusters, anchor_batch=2, anchor_micro=1)
            def _fast(step, bundle, wrapper, rows, micro_tokens, opt, train_seconds, _a=arm):
                _a.finish_checks()
                _a.checkpoints.append({
                    "step": step,
                    "train_seconds": train_seconds,
                    "compass_applied_steps": int(_a._compass_opt.compass_applied_steps) if _a._compass_opt else 0,
                    "compass_stats": dict(_a._compass_opt.last_compass_stats) if _a._compass_opt else {},
                })
            arm.evaluate = _fast
            sargs = arm_args_39(sp, adapter, smoke_chat, smoke_eval, rdir, device)
            sargs[sargs.index("--batch") + 1] = "2"
            res = s26.run_arm(arm, sft.parse_args(sargs))
            assert res["status"] == "COMPLETE" and res["frozen_sha256"]["pass"] and res["router_checksum"]["pass"]
            smoke_out[sp.name] = res["checkpoints"][-1]
            if sp.compass_start_step <= sp.steps:
                assert smoke_out[sp.name]["compass_applied_steps"] == sp.steps, f"Compass no-op: {smoke_out[sp.name]}"
                assert smoke_out[sp.name]["compass_stats"].get("n_routed_scaled", 0) > 0, f"No routed scaled: {smoke_out[sp.name]}"
            del sft.study, arm
        print("STUDY39_CPU_SMOKE_PASS", json.dumps(smoke_out), flush=True)
        return smoke_out

    def run_one(plan: Plan39):
        if journal.state["arms"].get(plan.name, {}).get("status") in {"COMPLETE", "NONFINITE"}:
            return
        if time.monotonic() >= deadline:
            raise s26.StopStudy("WALL_DEADLINE")
        rdir = work / "_resume" / plan.name
        if rdir.exists():
            shutil.rmtree(rdir)
        rdir.mkdir(parents=True, exist_ok=True)
        journal.save(phase=plan.name)
        t0 = time.monotonic()
        arm = Arm39(plan, sft, inp, geometry[plan.scope], journal, device, rdir, deadline, checkpoints=plan.checkpoints,
                    cfa_cache=cfa_rand if plan.anchor_mode == "hidden" else None, dev_clusters=dev_clusters)
        res = s26.run_arm(arm, sft.parse_args(arm_args_39(plan, adapter, chat_path, eval_path, rdir, device)))
        res["arm_wall_seconds"] = round(time.monotonic() - t0, 2)
        journal.update_arm(plan.name, res)
        cp = final_row(res)
        if cp:
            print(
                f"[S39] DONE {plan.name}: nll={cp['eval_nll']:.4f} cl={cp['closed']}/32 "
                f"cl45={cp.get('clusters_any_closed',0)}/45({cp.get('cluster_mean_closure',0)*100:.1f}%) rep45={cp.get('cluster_rep_rate',0)*100:.1f}% | "
                f"max={cp['max_slice']:+.4f} math={cp.get('slice_math_bpb',0):+.4f} code={cp.get('slice_code_bpb',0):+.4f} "
                f"te={cp.get('slice_te_bpb',0):+.4f} >0.05={cp['slices_over_0.05']} anc_r={cp.get('anchor_to_chat_gn_ratio',0):.3f} "
                f"comp={cp.get('compass_applied_steps',0)} wall={res['arm_wall_seconds']}s",
                flush=True,
            )
        del sft.study, arm
        shutil.rmtree(rdir, ignore_errors=True)
        if device == "cuda":
            torch.cuda.empty_cache()

    status, stop_reason = "DONE", None
    try:
        for p in PHASE1_39:
            run_one(p)
        sel = select_s39_winner(journal.state["arms"])
        journal.save(**sel)
        print(f"[S39] PHASE2_SELECTION: {json.dumps(sel)}", flush=True)
        if sel["selected_config"] is not None:
            run_one(Plan39(PHASE2_NAME, 4242, **sel["selected_config"]))
    except s26.StopStudy as exc:
        status, stop_reason = "STOPPED", str(exc)
    except Exception:
        status, stop_reason = "ERROR", traceback.format_exc()
        print(f"[S39] ERROR:\n{stop_reason}", flush=True)
        raise
    finally:
        journal.save(status=status, stop_reason=stop_reason, total_wall_seconds=round(time.monotonic() - started, 2))
    return journal.state
