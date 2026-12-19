"""Study 53: Interior-Depth vs Final-Layer Zero-Generation Hidden-CFA on real native dryrun2-1234."""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import dataclass
import hashlib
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

if importlib.util.find_spec("modal") is None:
    class _ModalStub:
        def __getattr__(self, _):
            return _ModalStub()

        def __call__(self, *args, **kwargs):
            return _ModalStub()

    sys.modules["modal"] = _ModalStub()

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study39_hiddencfa_frontier_compass_dr2",
    STUDIES / "study36_cfa_vs_selfreplay_muon_dr2",
    STUDIES / "study29_base_self_replay_muon_dr2",
    STUDIES / "study26_muonh_polar_express_dr2",
    STUDIES / "study18_muon_vs_adamw_fullft_mlp_dr2",
    STUDIES / "study16_sst_vs_dt_dr2",
    STUDIES / "study12_dr2_pareto",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from depth_cfa_s53 import (  # noqa: E402
    build_multidepth_cfa_cache,
    measure_layerwise_hidden_drift,
    multidepth_hidden_cfa_loss,
    summarize_layerwise_drift,
)
try:
    from cfa_s36 import (  # noqa: E402
        build_random_anchor_ids,
        cluster_dev_prompts,
        worst_k_forgetting_curve,
    )
    from study_s36 import (  # noqa: E402
        ANCHOR_BATCH,
        ANCHOR_MICRO,
        ANCHOR_POOL_N,
        ANCHOR_SEQ_LEN,
        CFA_RAND_SEED,
        final_row,
        load_harness_s36,
    )
    from study_s39 import (  # noqa: E402
        FINAL_STEP,
        MANIFEST,
        Plan39,
        STEPS,
        _make_arm39_class,
        arm_args_39,
    )
except ImportError:
    STEPS = (61, 122, 183, 243)
    FINAL_STEP = 243
    MANIFEST = "SHA256SUMS.txt"
    ANCHOR_BATCH = 16
    ANCHOR_MICRO = 4
    ANCHOR_POOL_N = 256
    ANCHOR_SEQ_LEN = 256
    CFA_RAND_SEED = 3601

    def final_row(arm: dict[str, Any]) -> dict[str, Any] | None:
        cps = arm.get("checkpoints") or []
        return cps[-1] if cps else None

    @dataclass(frozen=True)
    class Plan39:  # type: ignore[no-redef]
        name: str
        seed: int
        muon_lr: float = 0.004
        muon_wd: float = 0.1
        ns_steps: int = 5
        scope: str = "all"
        shared_lr: float | None = 0.0004
        muon_mode: str = "standard"
        ns_schedule: str = "keller"
        anchor_mode: str = "none"
        anchor_lambda: float = 0.0
        compass_start_step: int = 999999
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

    build_random_anchor_ids = cluster_dev_prompts = worst_k_forgetting_curve = None  # type: ignore[assignment]
    load_harness_s36 = _make_arm39_class = arm_args_39 = None  # type: ignore[assignment]

SOFT_STOP_SECONDS = 7200
DRIFT_PROBE_ROWS = 64
ALL_TARGET_BLOCKS = (4, 5, 7)
BEST_INT_ARM_NAME = "HCFA_BestInt_s4242"


@dataclass(frozen=True)
class Plan53(Plan39):
    target_blocks: tuple[int, ...] = (7,)
    replay_frac: float = 0.0

    def config(self) -> dict[str, Any]:
        d = super().config()
        d["target_blocks"] = tuple(int(b) for b in self.target_blocks)
        d["replay_frac"] = self.replay_frac
        return d


PLANS_PHASE1_53: tuple[Plan53, ...] = (
    Plan53(
        "HCFA_FinalL8_lam10_s1234", 1234,
        muon_lr=0.0055, shared_lr=0.00055,
        anchor_mode="hidden", anchor_lambda=10.0,
        compass_start_step=61, target_blocks=(7,), replay_frac=0.0,
    ),
    Plan53(
        "HCFA_IntL6_lam10_s1234", 1234,
        muon_lr=0.0055, shared_lr=0.00055,
        anchor_mode="hidden", anchor_lambda=10.0,
        compass_start_step=61, target_blocks=(5,), replay_frac=0.0,
    ),
    Plan53(
        "HCFA_IntL5_lam10_s1234", 1234,
        muon_lr=0.0055, shared_lr=0.00055,
        anchor_mode="hidden", anchor_lambda=10.0,
        compass_start_step=61, target_blocks=(4,), replay_frac=0.0,
    ),
    Plan53(
        "HCFA_MultiL6L8_lam10_s1234", 1234,
        muon_lr=0.0055, shared_lr=0.00055,
        anchor_mode="hidden", anchor_lambda=10.0,
        compass_start_step=61, target_blocks=(5, 7), replay_frac=0.0,
    ),
    Plan53(
        "HCFA_FinalL8_lam10_s4242", 4242,
        muon_lr=0.0055, shared_lr=0.00055,
        anchor_mode="hidden", anchor_lambda=10.0,
        compass_start_step=61, target_blocks=(7,), replay_frac=0.0,
    ),
)
INTERIOR_CANDIDATES_S1234: tuple[Plan53, ...] = (
    PLANS_PHASE1_53[1],  # HCFA_IntL6_lam10_s1234
    PLANS_PHASE1_53[2],  # HCFA_IntL5_lam10_s1234
    PLANS_PHASE1_53[3],  # HCFA_MultiL6L8_lam10_s1234
)
TRAINED_ARM_NAMES = (*(p.name for p in PLANS_PHASE1_53), BEST_INT_ARM_NAME)
ARM_NAMES = ("Base", *TRAINED_ARM_NAMES)
REPORTS = frozenset({"summary.json", *(f"{n}.json" for n in ARM_NAMES)})


def _closure_fraction_45(row: dict[str, Any]) -> float:
    if "cluster_mean_closure" in row and row["cluster_mean_closure"] is not None:
        return float(row["cluster_mean_closure"])
    n_cl = float(row.get("distinct_prompt_clusters") or 0)
    if n_cl > 0 and row.get("clusters_any_closed") is not None:
        return float(row["clusters_any_closed"]) / n_cl
    return 0.0


def select_best_interior_arm(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Deterministically select the s1234 interior/multi-depth winner for seed-4242 confirmation.

    Rule (PREREG_STUDY53.md):
      - Lowest max_slice among finite candidates meeting cl45 >= 75.0%.
      - Fallback: lowest max_slice among all finite candidates.
      - Tie-breakers: (max_slice, eval_nll, plan.name).
    """
    finite: list[tuple[Plan53, dict[str, Any], float]] = []
    for plan in INTERIOR_CANDIDATES_S1234:
        row = final_row(arms.get(plan.name, {}))
        if not row:
            continue
        if not all(k in row and row[k] is not None and math.isfinite(float(row[k])) for k in ("eval_nll", "closed", "max_slice")):
            continue
        cl45 = _closure_fraction_45(row)
        finite.append((plan, row, cl45))

    qualified = [item for item in finite if item[2] >= 0.75]
    if qualified:
        plan, row, cl45 = min(qualified, key=lambda x: (float(x[1]["max_slice"]), float(x[1]["eval_nll"]), x[0].name))
        reason = "cl45_ge_0.75_min_max_slice"
    elif finite:
        plan, row, cl45 = min(finite, key=lambda x: (float(x[1]["max_slice"]), float(x[1]["eval_nll"]), x[0].name))
        reason = "fallback_min_max_slice"
    else:
        return {
            "selected_best_int_source": None,
            "selected_best_int_config": None,
            "selected_best_int_reason": "no_finite_candidate",
        }

    cfg = plan.config()
    cfg["target_blocks"] = list(cfg["target_blocks"])
    return {
        "selected_best_int_source": plan.name,
        "selected_best_int_config": cfg,
        "selected_best_int_reason": reason,
        "selected_best_int_metrics": {
            "max_slice": float(row["max_slice"]),
            "eval_nll": float(row["eval_nll"]),
            "cl45_fraction": round(cl45, 4),
            "target_blocks": list(plan.target_blocks),
        },
    }


def _make_arm53_class():
    import modal_s12 as s12
    import modal_s16 as s16
    import study_s18 as s18
    import study_s26 as s26

    Arm39 = _make_arm39_class()

    class Arm53(Arm39):
        def __init__(
            self,
            plan: Plan53,
            sft,
            inp,
            geometry,
            journal,
            device,
            resume_dir,
            deadline,
            *,
            checkpoints,
            cfa_cache=None,
            drift_ids=None,
            base_all_raw=None,
            dev_clusters=None,
            anchor_batch=ANCHOR_BATCH,
            anchor_micro=ANCHOR_MICRO,
        ):
            super().__init__(
                plan, sft, inp, geometry, journal, device, resume_dir, deadline,
                checkpoints=checkpoints, cfa_cache=cfa_cache, dev_clusters=dev_clusters,
                anchor_batch=anchor_batch, anchor_micro=anchor_micro,
            )
            self.drift_ids = drift_ids
            self.base_all_raw = base_all_raw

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
                    l_anc = multidepth_hidden_cfa_loss(
                        lm,
                        a_ids,
                        self.cfa_cache,
                        self.plan.target_blocks,
                        row_indices=sub,
                        use_bf16=(self.device == "cuda"),
                        use_varentropy=True,
                        normalize_by_base_scale=True,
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
            row["cl32"] = int(row["closed"])
            row["target_blocks"] = list(self.plan.target_blocks)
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
                    row["cl45"] = u_closed
                    row["rep45"] = u_rep / len(u_recs)
            if self.drift_ids is not None and self.base_all_raw is not None:
                drift = measure_layerwise_hidden_drift(
                    bundle.model,
                    self.drift_ids,
                    self.base_all_raw,
                    batch_size=min(8, int(self.drift_ids.shape[0])),
                    use_bf16=(self.device == "cuda"),
                )
                row["layerwise_hidden_drift"] = drift
                row["layerwise_drift_summary"] = summarize_layerwise_drift(drift)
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
            s26.event(
                "CHECKPOINT",
                arm=self.plan.name,
                step=step,
                eval_nll=row["eval_nll"],
                closed=row["closed"],
                max_slice=row["max_slice"],
                target_blocks=list(self.plan.target_blocks),
            )

    return Arm53


def run_study53(
    mount: Path,
    repo: Path,
    base_source: Path,
    *,
    max_seconds: int = SOFT_STOP_SECONDS,
    device: str = "cuda",
    smoke: bool = False,
    commit_fn=None,
    work_dir: Path | None = None,
    out_dir_override: Path | None = None,
) -> dict[str, Any]:
    import modal_s12 as s12
    import modal_s16 as s16
    import study_s18 as s18
    import study_s26 as s26
    import study_s29 as s29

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

    class Journal53(s26.Journal):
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
        Path(__file__).read_bytes() + (HERE / "depth_cfa_s53.py").read_bytes()
    ).hexdigest()
    journal = Journal53(out_dir, commit_fn or (lambda: None), sig)
    journal.state.update(
        study="study53_dr2_interior_depth_hiddencfa",
        hardware="one cloud GPU" if device == "cuda" else "CPU",
    )
    journal.save(status="RUNNING", phase="staging")

    inp, adapter, staged = s29.stage_compact_inputs(work, mount, repo, device)
    sft = load_harness_s36(repo)
    counts = s18.audit_staged(sft, staged)

    bundle, weights, marker, marker_ids, checks = s26.base_model(sft, adapter, device, s12.INPUT_ARCHIVE_SHA256)
    s26.import_base(base_source, journal, checks)
    # Hydrate any per-arm JSON already written on disk for clean resume (after Base import).
    for arm_name in ARM_NAMES:
        arm_file = out_dir / f"{arm_name}.json"
        if arm_file.is_file() and arm_name not in journal.state["arms"]:
            loaded = json.loads(arm_file.read_text())
            if loaded.get("status") in {"COMPLETE", "NONFINITE"}:
                journal.state["arms"][arm_name] = loaded
    lm = bundle.model
    tok = bundle.artifacts.tokenizer
    scopes = s26.partition(weights)
    scoped_frozen = s26.scoped_frozen(lm, scopes, marker, marker_ids)
    if scoped_frozen["all"] != checks["frozen_sha256"]:
        raise s26.RoutingError("all-MLP freeze digest differs from step-zero Base")
    geometry = {key: s26.SpectralReference(scopes[key]) for key in ("routed_only", "shared_only")}
    geometry["all"] = copy(geometry["routed_only"])
    geometry["all"].groups = geometry["routed_only"].groups + geometry["shared_only"].groups

    vocab_size = int(bundle.spec.get("vocab_size", tok.get_vocab_size()))
    marker_id_set = set(int(x) for x in marker_ids)
    n_anc = 4 if smoke else ANCHOR_POOL_N
    t_anc = 16 if smoke else ANCHOR_SEQ_LEN
    drift_n = min(4 if smoke else DRIFT_PROBE_ROWS, n_anc)
    rand_ids = build_random_anchor_ids(
        vocab_size, forbidden_ids=marker_id_set, n_rows=n_anc, seq_len=t_anc, seed=CFA_RAND_SEED
    )

    t_c0 = time.monotonic()
    cfa_cache = build_multidepth_cfa_cache(
        lm,
        rand_ids,
        ALL_TARGET_BLOCKS,
        device=device,
        batch_size=min(8, n_anc),
        use_bf16=(device == "cuda"),
        apply_final_norm_on_last=True,
        use_varentropy=True,
        store_all_raw_rows=drift_n,
    )
    base_all_raw = cfa_cache.pop("base_all_raw")
    drift_ids = rand_ids[:drift_n].detach().cpu()
    print(
        f"[S53] Multi-depth Hidden-CFA cache built in {time.monotonic()-t_c0:.2f}s | "
        f"{json.dumps(cfa_cache['stats'])}",
        flush=True,
    )

    del lm, bundle, weights, marker, scopes
    if device == "cuda":
        torch.cuda.empty_cache()

    Arm53 = _make_arm53_class()
    dev_rows = [json.loads(l) for l in (staged / "dev.jsonl").read_text().splitlines() if l.strip()]
    dev_clusters = cluster_dev_prompts(dev_rows)
    chat_path = staged / "a4_train.jsonl"
    eval_path = staged / "dev.jsonl"

    journal.save(
        staged_rows=counts,
        scoped_frozen_sha256=scoped_frozen,
        cfa_multidepth_stats=cfa_cache["stats"],
        dev_prompt_clusters={"n_rows": dev_clusters["n_rows"], "n_unique_prompts": dev_clusters["n_unique_prompts"]},
    )

    if smoke:
        smoke_chat = work / "smoke_chat.jsonl"
        smoke_eval = work / "smoke_eval.jsonl"

        def _trim(row, max_len=24):
            ids = row["input_ids"][:max_len]
            lm_m = row["loss_mask"][:max_len]
            if sum(lm_m) == 0:
                lm_m[-1] = 1
            return {
                **row,
                "input_ids": ids,
                "loss_mask": lm_m,
                "n_tokens": len(ids),
                "n_trained": sum(lm_m),
                "prompt_len": min(row.get("prompt_len", 1), len(ids) - 1),
            }

        smoke_chat.write_text("\n".join(json.dumps(_trim(json.loads(l))) for l in chat_path.read_text().splitlines()[:10] if l.strip()) + "\n")
        smoke_eval.write_text("\n".join(json.dumps(_trim(r)) for r in dev_rows[:2]) + "\n")
        sp = Plan53(
            "HCFA_MultiL6L8_lam10_s1234", 1234,
            muon_lr=0.0055, shared_lr=0.00055, ns_steps=1,
            anchor_mode="hidden", anchor_lambda=10.0, compass_start_step=1,
            target_blocks=(5, 7), steps=2, checkpoints=(2,),
        )
        rdir = work / "smoke_s53"
        rdir.mkdir(parents=True, exist_ok=True)
        arm = Arm53(
            sp, sft, inp, geometry[sp.scope], journal, device, rdir, deadline,
            checkpoints=(2,), cfa_cache=cfa_cache, drift_ids=drift_ids, base_all_raw=base_all_raw,
            dev_clusters=dev_clusters, anchor_batch=2, anchor_micro=1,
        )

        def _fast(step, bundle, wrapper, rows, micro_tokens, opt, train_seconds, _a=arm):
            _a.finish_checks()
            drift = measure_layerwise_hidden_drift(
                bundle.model, drift_ids, base_all_raw, batch_size=2, use_bf16=(device == "cuda")
            )
            _a.checkpoints.append({
                "step": step,
                "train_seconds": train_seconds,
                "anchor_steps": _a.anchor_steps,
                "anchor_to_chat_gn_ratio": round(_a.anchor_gn_sum / max(_a.chat_gn_sum, 1e-12), 4),
                "compass_applied_steps": int(_a._compass_opt.compass_applied_steps) if _a._compass_opt else 0,
                "layerwise_hidden_drift": drift,
                "target_blocks": list(sp.target_blocks),
            })

        arm.evaluate = _fast
        sargs = arm_args_39(sp, adapter, smoke_chat, smoke_eval, rdir, device)
        sargs[sargs.index("--batch") + 1] = "2"
        res = s26.run_arm(arm, sft.parse_args(sargs))
        assert res["status"] == "COMPLETE" and res["frozen_sha256"]["pass"] and res["router_checksum"]["pass"]
        cp = res["checkpoints"][-1]
        assert cp["anchor_steps"] == 2 and cp["anchor_to_chat_gn_ratio"] > 0.0, cp
        assert cp["compass_applied_steps"] == 2, cp
        assert len(cp["layerwise_hidden_drift"]) == 8 and max(cp["layerwise_hidden_drift"].values()) > 0.0, cp
        print("STUDY53_SMOKE_PASS", json.dumps(cp), flush=True)
        return cp

    def run_one(plan: Plan53):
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
            f"[S53] === BEGIN {plan.name} (seed={plan.seed}, target_blocks={plan.target_blocks}, "
            f"lam={plan.anchor_lambda}, lr={plan.muon_lr}/{plan.shared_lr}, compass_w={plan.compass_start_step}) ===",
            flush=True,
        )
        t0 = time.monotonic()
        arm = Arm53(
            plan, sft, inp, geometry[plan.scope], journal, device, rdir, deadline,
            checkpoints=plan.checkpoints, cfa_cache=cfa_cache, drift_ids=drift_ids,
            base_all_raw=base_all_raw, dev_clusters=dev_clusters,
        )
        res = s26.run_arm(arm, sft.parse_args(arm_args_39(plan, adapter, chat_path, eval_path, rdir, device)))
        res["arm_wall_seconds"] = round(time.monotonic() - t0, 2)
        journal.update_arm(plan.name, res)
        cp = final_row(res)
        if cp:
            ds = cp.get("layerwise_drift_summary") or {}
            print(
                f"[S53] DONE {plan.name}: nll={cp['eval_nll']:.4f} cl={cp['closed']}/32 "
                f"cl45={cp.get('clusters_any_closed',0)}/45({cp.get('cluster_mean_closure',0)*100:.1f}%) "
                f"rep45={cp.get('cluster_rep_rate',0)*100:.1f}% | "
                f"max={cp['max_slice']:+.4f} math={cp.get('slice_math_bpb',0):+.4f} "
                f"code={cp.get('slice_code_bpb',0):+.4f} te={cp.get('slice_te_bpb',0):+.4f} "
                f">0.05={cp['slices_over_0.05']} anc_r={cp.get('anchor_to_chat_gn_ratio',0):.3f} "
                f"comp={cp.get('compass_applied_steps',0)} peak_b={ds.get('peak_block')} "
                f"p2f={ds.get('peak_to_final_ratio')} wall={res['arm_wall_seconds']}s",
                flush=True,
            )
        del sft.study, arm
        shutil.rmtree(rdir, ignore_errors=True)
        if device == "cuda":
            torch.cuda.empty_cache()

    status, stop_reason = "DONE", None
    try:
        for p in PLANS_PHASE1_53:
            run_one(p)
        sel = select_best_interior_arm(journal.state["arms"])
        journal.save(**sel)
        print(f"[S53] BEST_INT_SELECTION: {json.dumps(sel)}", flush=True)
        if sel["selected_best_int_config"] is not None:
            cfg = dict(sel["selected_best_int_config"])
            cfg["target_blocks"] = tuple(int(b) for b in cfg["target_blocks"])
            cfg["checkpoints"] = tuple(int(c) for c in cfg["checkpoints"])
            run_one(Plan53(BEST_INT_ARM_NAME, 4242, **cfg))
    except s26.StopStudy as exc:
        status, stop_reason = "STOPPED", str(exc)
        print(f"[S53] STOPPED: {stop_reason}", flush=True)
    except Exception:
        status, stop_reason = "ERROR", traceback.format_exc()
        print(f"[S53] ERROR:\n{stop_reason}", flush=True)
        raise
    finally:
        journal.save(status=status, stop_reason=stop_reason, total_wall_seconds=round(time.monotonic() - started, 2))
    return journal.state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mount", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--base-source", type=Path, required=True)
    ap.add_argument("--max-seconds", type=int, default=SOFT_STOP_SECONDS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    state = run_study53(
        args.mount,
        args.repo,
        args.base_source,
        max_seconds=args.max_seconds,
        device=args.device,
        smoke=args.smoke,
    )
    if not args.smoke:
        print("STUDY53_EXIT", json.dumps({"status": state["status"], "arms": list(state["arms"].keys())}), flush=True)


if __name__ == "__main__":
    main()
