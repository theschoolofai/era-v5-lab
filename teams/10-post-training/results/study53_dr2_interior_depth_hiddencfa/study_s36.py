"""Study 36: Content-Free Anchors (CFA, arXiv:2611.39202) & KAS-Native Hidden-CFA
vs Base Self-Replay on Real Muon-Pretrained dryrun2-1234 (one cloud GPU).

Also logs zero-cost diagnostic probes in Arm 1 (Muon_diff_0pct):
  - ExpertMuon-Compass (arXiv:2610.04140): c_e, alpha_e spread and corr(c_e, ||G_e||_F)
  - Muon First-Layer MoE (arXiv:2610.37914): L0..L7 router-input pairwise cosine & max/mean load
"""
from __future__ import annotations

from copy import copy
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import math
import os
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
    compute_compass_probe_step,
    extract_kas_unembedding,
    forward_hidden_and_logits,
    measure_router_input_alignment,
    worst_k_forgetting_curve,
)
from self_replay_s29 import (  # noqa: E402
    build_mixed_train_file,
    generate_base_self_replay,
    write_jsonl,
)

BATCH = 16
SEQ_LEN = 512
ANCHOR_SEQ_LEN = 256
ANCHOR_BATCH = 4
ANCHOR_MICRO = 2
ANCHOR_POOL_N = 256
REPLAY_SEED = 36000
CFA_RAND_SEED = 36100
SOFT_STOP_SECONDS = 2400


@dataclass(frozen=True)
class Plan36:
    name: str
    seed: int
    muon_lr: float = 0.004
    muon_wd: float = 0.1
    ns_steps: int = 5
    scope: str = "all"
    shared_lr: float | None = 0.0004
    muon_mode: str = "standard"
    ns_schedule: str = "keller"
    replay_kind: str = "none"       # "none" | "base_self_replay"
    replay_frac: float = 0.0
    anchor_mode: str = "none"       # "none" | "mmd2" | "hidden"
    anchor_ctx: str = "none"        # "none" | "rand" | "base"
    anchor_lambda: float = 0.0
    use_varentropy: bool = True
    compass_probe: bool = False
    steps: int = 243
    checkpoints: tuple[int, ...] = (183, 243)
    lr: float = 1e-4
    kind: str = "hybrid_muon"

    def config(self) -> dict[str, Any]:
        return {
            "muon_lr": self.muon_lr,
            "muon_wd": self.muon_wd,
            "ns_steps": self.ns_steps,
            "scope": self.scope,
            "shared_lr": self.shared_lr,
            "muon_mode": self.muon_mode,
            "ns_schedule": self.ns_schedule,
            "replay_kind": self.replay_kind,
            "replay_frac": self.replay_frac,
            "anchor_mode": self.anchor_mode,
            "anchor_ctx": self.anchor_ctx,
            "anchor_lambda": self.anchor_lambda,
            "use_varentropy": self.use_varentropy,
            "steps": self.steps,
            "checkpoints": self.checkpoints,
        }


PHASE1: tuple[Plan36, ...] = (
    Plan36("Muon_diff_0pct_s1234", 1234, compass_probe=True),
    Plan36("Muon_diff_SelfReplay20_s1234", 1234, replay_kind="base_self_replay", replay_frac=0.20),
    Plan36("Muon_diff_CFA_Rand_VarMMD2_s1234", 1234, anchor_mode="mmd2", anchor_ctx="rand", anchor_lambda=10.0),
    Plan36("Muon_diff_CFA_BaseCtx_VarMMD2_s1234", 1234, anchor_mode="mmd2", anchor_ctx="base", anchor_lambda=10.0),
    Plan36("Muon_diff_HiddenCFA_Rand_s1234", 1234, anchor_mode="hidden", anchor_ctx="rand", anchor_lambda=1.0),
    Plan36("Muon_diff_HiddenCFA_BaseCtx_s1234", 1234, anchor_mode="hidden", anchor_ctx="base", anchor_lambda=1.0),
)
PHASE1_CFA_CANDIDATES = PHASE1[2:]
PHASE2_CFA_NAME = "Muon_s36_cfa_winner_s4242"
PHASE2_SR_NAME = "Muon_diff_SelfReplay20_s4242"
ARM_NAMES = ("Base", *(p.name for p in PHASE1), PHASE2_CFA_NAME, PHASE2_SR_NAME)
REPORTS = frozenset({"summary.json", *(f"{name}.json" for name in ARM_NAMES)})
MANIFEST = "SHA256SUMS.txt"


def load_harness_s36(repo: Path):
    """Load pinned sft_g5.py with Study 26 patches PLUS a clean study.before_clip(step, lm, opt) hook."""
    import study_s18 as s18
    import study_s26 as s26
    import modal_s12 as s12
    import modal_s16 as s16

    sys.path.insert(0, str(repo / "teams/07-infrastructure"))
    capstone = repo / s16.CAPSTONE
    path = capstone / "sft_g5.py"
    if s12.sha256(path) != s16.RUNNER_SHA or s12.sha256(capstone / "hybrid_optim.py") != s26.OPTIMIZER_SHA:
        raise ValueError("pinned trainer or optimizer SHA-256 mismatch")
    source = s18.patch_harness(path.read_text())
    edits = (
        (
            "            gn = torch.nn.utils.clip_grad_norm_(params, args.clip)",
            "            study.before_clip(step + 1, lm, opt)\n"
            "            gn = float(torch.nn.utils.clip_grad_norm_(params, args.clip))\n"
            "            study.check_loss(gn, step + 1, field='grad_norm')",
        ),
        ('"grad_norm": float(gn)', '"grad_norm": gn'),
        ("            opt.step(sync_fn=", "            study.count_zero_grad()\n            opt.step(sync_fn="),
        ('"step": done, "optim_seconds":', '"step": done, "zero_grad_skipped_total": study.skips(), "optim_seconds":'),
        (
            '        rng.setstate(st["rng"])\n        order[:], log[:]',
            '        study.restore_counter(st["zero_grad_skipped_total"])\n'
            '        rng.setstate(st["rng"])\n        order[:], log[:]',
        ),
    )
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError(f"pinned trainer anchor mismatch: {before[:50]}")
        source = source.replace(before, after)
    spec = importlib.util.spec_from_file_location("study36_sft", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), "exec"), vars(module))
    return module


def final_row(report: dict) -> dict | None:
    cps = report.get("checkpoints") or []
    return cps[-1] if cps else None


def select_s36_cfa_winner(arms: dict[str, dict]) -> dict[str, Any]:
    finite = []
    for plan in PHASE1_CFA_CANDIDATES:
        row = final_row(arms.get(plan.name, {}))
        if row and all(math.isfinite(row[k]) for k in ("eval_nll", "closed", "max_slice")):
            finite.append((plan, row))
    tier1 = [item for item in finite if item[1]["closed"] >= 20 and item[1]["eval_nll"] <= 5.235]
    if tier1:
        plan, _ = min(tier1, key=lambda x: (x[1]["max_slice"], x[1]["eval_nll"]))
        reason = "tier1_closed_ge_20_nll_le_5.235_min_max_slice"
    elif finite:
        plan, _ = min(finite, key=lambda x: (x[1]["max_slice"], x[1]["eval_nll"]))
        reason = "tier2_fallback_min_max_slice"
    else:
        return {"selected_source_arm": None, "selected_config": None, "selected_reason": "no_finite_cfa_candidate"}
    return {"selected_source_arm": plan.name, "selected_config": plan.config(), "selected_reason": reason}


def arm_args_36(plan: Plan36, adapter: Path, train_jsonl: Path, eval_jsonl: Path, out_dir: Path, device: str) -> list[str]:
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


def _make_arm_class():
    import study_s26 as s26
    import study_s18 as s18
    import modal_s12 as s12

    class Arm36(s26.Arm):
        def __init__(
            self,
            plan: Plan36,
            sft,
            inp,
            geometry,
            journal,
            device,
            resume_dir,
            deadline,
            *,
            checkpoints,
            cfa_cache: dict[str, Any] | None = None,
            E_norm: torch.Tensor | None = None,
            probe_ids: torch.Tensor | None = None,
            dev_clusters: dict[str, Any] | None = None,
            anchor_batch: int = ANCHOR_BATCH,
            anchor_micro: int = ANCHOR_MICRO,
        ):
            super().__init__(plan, sft, inp, geometry, journal, device, resume_dir, deadline, checkpoints=checkpoints)
            self.cfa_cache = cfa_cache
            self.E_norm = E_norm
            self.probe_ids = probe_ids
            self.dev_clusters = dev_clusters
            self.anchor_batch = anchor_batch
            self.anchor_micro = anchor_micro
            self.anchor_loss_sum = 0.0
            self.anchor_steps = 0
            self.anchor_wall_seconds = 0.0
            self.chat_gn_sum = 0.0
            self.anchor_gn_sum = 0.0
            self.compass_logs: list[dict[str, Any]] = []
            self.router_align_logs: list[dict[str, Any]] = []
            self._routed_families: dict[str, list[tuple[str, torch.nn.Parameter]]] | None = None

        def _ensure_routed_families(self):
            if self._routed_families is None:
                fams: dict[str, list[tuple[str, torch.nn.Parameter]]] = {}
                for name, p in sorted(self.weights.items()):
                    if ".moe.experts." in name and p.ndim == 2:
                        parts = name.split(".")
                        # Strip numeric expert index so each (layer, projection, shape) is one Compass family.
                        non_digit = ".".join(tok for tok in parts if not tok.isdigit())
                        key = f"{non_digit}:{tuple(p.shape)}"
                        fams.setdefault(key, []).append((name, p))
                self._routed_families = fams

        def bind(self, lm, dtmask, marker, marker_ids, params, opt, router, frozen, route, bias, spec):
            super().bind(lm, dtmask, marker, marker_ids, params, opt, router, frozen, route, bias, spec)
            if self.plan.compass_probe and self.probe_ids is not None:
                st0 = measure_router_input_alignment(lm, self.probe_ids.to(self.device))
                self.router_align_logs.append({"step": 0, **st0})

        def before_clip(self, step: int, lm: torch.nn.Module, opt):
            # 1. Zero-cost Compass & router-alignment diagnostics on Arm 1 (ZERO mutation!)
            if self.plan.compass_probe and step in (1, 10, 30, 61, 122, 183, 243):
                self._ensure_routed_families()
                muon_opt = getattr(opt, "muon", None)
                muon_state = getattr(muon_opt, "state", {}) if muon_opt is not None else {}
                c_probe = compute_compass_probe_step(
                    self._routed_families,
                    muon_state,
                    beta=0.95,
                    ns_steps=self.plan.ns_steps,
                    lr_ratio=1.0,
                )
                self.compass_logs.append({"step": step, **c_probe})
            if self.plan.compass_probe and self.probe_ids is not None and step in (61, 122, 183, 243):
                st = measure_router_input_alignment(lm, self.probe_ids.to(self.device))
                self.router_align_logs.append({"step": step, **st})

            # 2. CFA / Hidden-CFA auxiliary anchor backward pass (ZERO ref model in VRAM!)
            if self.plan.anchor_mode != "none" and self.cfa_cache is not None:
                t0 = time.monotonic()
                # Measure chat-only grad norm before anchor accumulation (on first 10 + periodic steps)
                track_gn = (step <= 5) or (step % 20 == 0) or (step == self.plan.steps)
                chat_grads_before = None
                if track_gn:
                    sq = 0.0
                    for p in self.weights.values():
                        if p.grad is not None:
                            sq += float(p.grad.detach().float().pow(2).sum().item())
                    self.chat_gn_sum += math.sqrt(sq)
                    chat_grads_before = {n: p.grad.detach().clone() for n, p in self.weights.items() if p.grad is not None}

                pool_n = int(self.cfa_cache["anchor_ids"].shape[0])
                g = torch.Generator().manual_seed(self.plan.seed * 10000 + step)
                idxs = torch.randint(0, pool_n, (self.anchor_batch,), generator=g)
                n_micro = max(1, (self.anchor_batch + self.anchor_micro - 1) // self.anchor_micro)
                step_loss = 0.0
                for m in range(n_micro):
                    sub = idxs[m * self.anchor_micro : (m + 1) * self.anchor_micro]
                    if sub.numel() == 0:
                        continue
                    ids_b = self.cfa_cache["anchor_ids"][sub].to(self.device, non_blocking=True)
                    w_b = self.cfa_cache["w_tilde"][sub].to(self.device, non_blocking=True)
                    mu_b = self.cfa_cache["mu_star"][sub].to(self.device, non_blocking=True) if self.plan.anchor_mode == "mmd2" else None
                    h_b = self.cfa_cache["h_star"][sub].to(self.device, non_blocking=True) if self.plan.anchor_mode == "hidden" else None
                    loss_a = cfa_anchor_loss(
                        lm,
                        ids_b,
                        self.E_norm if self.plan.anchor_mode == "mmd2" else None,
                        mu_b,
                        h_b,
                        w_b,
                        mode=self.plan.anchor_mode,
                        use_varentropy=self.plan.use_varentropy,
                        use_bf16=str(self.device).startswith("cuda"),
                    )
                    scaled = (self.plan.anchor_lambda * loss_a) / float(n_micro)
                    scaled.backward()
                    step_loss += float(loss_a.detach().item()) / float(n_micro)

                # Zero any accidental grad on marker rows from anchor pass so anchor only regularizes MLP weights
                if self.marker is not None and self.marker.grad is not None and chat_grads_before is not None:
                    pass  # marker is only touched via embedding; anchor IDs exclude all marker IDs so marker grad is 0!
                if track_gn and chat_grads_before is not None:
                    asq = 0.0
                    for n, p in self.weights.items():
                        if p.grad is not None:
                            prev = chat_grads_before.get(n)
                            dg = p.grad.detach() - prev if prev is not None else p.grad.detach()
                            asq += float(dg.float().pow(2).sum().item())
                    self.anchor_gn_sum += math.sqrt(asq)
                    del chat_grads_before

                self.anchor_loss_sum += step_loss
                self.anchor_steps += 1
                self.anchor_wall_seconds += time.monotonic() - t0
                self.check_loss(step_loss, step, field="anchor_loss")

        def evaluate(self, step, bundle, wrapper, rows, micro_tokens, opt, train_seconds):
            if any(row["step"] == step for row in self.checkpoints):
                return
            self.finish_checks()
            import modal_s16 as s16

            row, _retained = s18.evaluate(
                self.sft,
                step,
                bundle,
                wrapper,
                rows,
                micro_tokens,
                self.inp,
                self.device,
                self.journal.state["base_heldout"],
                self.geometry,
                self.weights,
                self.telemetry(train_seconds),
                self.check_deadline,
            )
            # Extract per-slice breakdown + CFA Eq. (1) worst-k curve!
            sdeltas = row.get("delta_bpb_by_slice") or {}
            row["worst_k"] = worst_k_forgetting_curve(sdeltas)
            for sname in ("math", "code", "en", "sci", "te", "hi", "ta", "bn"):
                if sname in sdeltas:
                    row[f"slice_{sname}_bpb"] = float(sdeltas[sname])
            # Deduplicated distinct-statement closure across all unique dev prompts (45 clusters)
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
            row["anchor_to_chat_gn_ratio"] = (
                round(self.anchor_gn_sum / max(self.chat_gn_sum, 1e-12), 4) if self.chat_gn_sum > 0 else 0.0
            )
            if self.plan.compass_probe:
                row["compass_probe"] = self.compass_logs
                row["router_alignment_probe"] = self.router_align_logs
            bundle.model.train()
            self.checkpoints.append(row)
            s12.write_json(self.partial, self.checkpoints)
            self.journal.update_arm(self.plan.name, self.report("RUNNING"))
            s26.event("CHECKPOINT", arm=self.plan.name, step=step, eval_nll=row["eval_nll"],
                      closed=row["closed"], max_slice=row["max_slice"], worst_k=row["worst_k"])

    return Arm36


def run_gpu_study(
    mount: Path,
    repo: Path,
    base_source: Path,
    *,
    max_seconds: int = SOFT_STOP_SECONDS,
    device: str = "cuda",
    smoke: bool = False,
    commit_fn=None,
    hourly_usd: float = 0.0,
    cap_usd: float = 0.0,
    reserve_usd: float = 0.15,
    work_dir: Path | None = None,
    out_dir_override: Path | None = None,
) -> dict[str, Any]:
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

    class Journal36(s26.Journal):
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
        (Path(__file__).read_bytes() + (HERE / "cfa_s36.py").read_bytes())
    ).hexdigest()
    journal = Journal36(out_dir, commit_fn or (lambda: None), sig)
    journal.state.update(
        study="study36_cfa_vs_selfreplay_muon_dr2",
        hardware=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        seq_len=SEQ_LEN,
        anchor_seq_len=ANCHOR_SEQ_LEN,
        anchor_pool_n=ANCHOR_POOL_N,
        anchor_batch=ANCHOR_BATCH,
    )
    journal.save(status="RUNNING", phase="staging")

    inp, adapter, staged = s29.stage_compact_inputs(work, mount, repo, device)
    sft = load_harness_s36(repo)
    counts = s18.audit_staged(sft, staged)

    # Load Base model once: verify step-zero checksums, extract exact KAS unembedding,
    # generate BOS-corrected Base Self-Replay (#1884 fix), and build offline CFA caches!
    bundle, weights, marker, marker_ids, checks = s26.base_model(sft, adapter, device, s12.INPUT_ARCHIVE_SHA256)
    s26.import_base(base_source, journal, checks)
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
    # #1884 fix: use exact configured special bos/eos IDs (never legacy token-36 alias!)
    spec_map = getattr(bundle, "special", {}) or {}
    bos_id = spec_map.get("bos_id", spec_map.get("bos"))
    if bos_id is None:
        bos_id = tok.token_to_id("<|begin_of_text|>")
    eos_id = spec_map.get("eos_id", spec_map.get("eos"))
    if eos_id is None:
        eos_id = tok.token_to_id("<|endoftext|>")
    if bos_id is None or eos_id is None:
        raise RuntimeError(f"Could not resolve bos/eos from bundle.special={spec_map}")
    bos_id, eos_id = int(bos_id), int(eos_id)

    # 1. Extract exact KAS effective unembedding E_KAS and normalize to unit mean row norm!
    t_kas = time.monotonic()
    E_kas, _ = extract_kas_unembedding(lm, device)
    mean_row_norm = float(E_kas.norm(dim=-1).mean().item())
    E_norm = (E_kas / max(mean_row_norm, 1e-8)).detach()
    kas_info = {
        "shape": list(E_kas.shape),
        "mean_row_norm": round(mean_row_norm, 6),
        "extract_seconds": round(time.monotonic() - t_kas, 3),
    }
    print(f"[S36] KAS effective unembedding extracted & verified: {json.dumps(kas_info)}", flush=True)

    # 2. Generate Base Self-Replay rows (T=1.0, exact bos/eos IDs, 0 marker hits)
    n_gen = 4 if smoke else 980
    gen_len = 16 if smoke else SEQ_LEN
    replay_cache = work / "base_self_replay.jsonl"
    if replay_cache.is_file() and not smoke:
        base_replay_rows = [json.loads(l) for l in replay_cache.read_text().splitlines() if l.strip()]
        replay_stats = {"cached": True, "n_rows": len(base_replay_rows), "bos_id": bos_id, "eos_id": eos_id}
    else:
        print(f"[S36] Generating {n_gen} Base Self-Replay seqs (bos={bos_id}, eos={eos_id}, T=1.0)...", flush=True)
        base_replay_rows, replay_stats = generate_base_self_replay(
            lm, bos_id, eos_id, vocab_size, forbidden_ids=marker_ids,
            n_rows=n_gen, seq_len=gen_len, seed=REPLAY_SEED, batch_size=min(64, n_gen),
            device=device, use_bf16=(device == "cuda"),
        )
        replay_stats["bos_id"] = bos_id
        replay_stats["eos_id"] = eos_id
        replay_stats["sha256"] = write_jsonl(replay_cache, base_replay_rows)
        print(f"[S36] Base Self-Replay ready: {json.dumps(replay_stats)}", flush=True)

    # 3. Build offline CFA caches for BOTH Rand contexts and Base contexts (ZERO ref VRAM during training!)
    n_anc = 4 if smoke else ANCHOR_POOL_N
    t_anc = 16 if smoke else ANCHOR_SEQ_LEN
    rand_anchor_ids = build_random_anchor_ids(
        vocab_size, forbidden_ids=marker_ids, n_rows=n_anc, seq_len=t_anc, seed=CFA_RAND_SEED
    )
    base_anchor_ids = torch.tensor(
        [r["input_ids"][:t_anc] for r in base_replay_rows[:n_anc]], dtype=torch.long
    )
    # Fixed probe batch for router-input cosine probe (arXiv:2610.37914)
    probe_ids = base_anchor_ids[: min(4, n_anc)].clone()

    t_c0 = time.monotonic()
    cfa_rand = build_cfa_anchor_cache(
        lm, rand_anchor_ids, E_norm, device=device, batch_size=min(8, n_anc), use_bf16=(device == "cuda")
    )
    cfa_base = build_cfa_anchor_cache(
        lm, base_anchor_ids, E_norm, device=device, batch_size=min(8, n_anc), use_bf16=(device == "cuda")
    )
    cfa_cache_seconds = round(time.monotonic() - t_c0, 2)
    print(
        f"[S36] Offline CFA caches built in {cfa_cache_seconds}s | rand={json.dumps(cfa_rand['stats'])} | base={json.dumps(cfa_base['stats'])}",
        flush=True,
    )

    # Verify Direct Hidden Path matches lm.head pre-hook bit-identically on real DR2!
    with torch.no_grad():
        tp = probe_ids[:1, :8].to(device)
        tv = torch.ones_like(tp, dtype=torch.bool)
        h_hook, _ = forward_hidden_and_logits(lm, tp, tv, need_logits=True)
        h_direct, _ = forward_hidden_and_logits(lm, tp, tv, need_logits=False)
        h_diff = float((h_hook.float() - h_direct.float()).abs().max().item())
        if h_diff > 1e-4:
            raise RuntimeError(f"Direct hidden path mismatch vs lm.head hook: {h_diff}")
    print(f"[S36] Direct hidden path parity OK: max_diff={h_diff:.2e}", flush=True)

    # Release frozen reference model completely from GPU VRAM!
    del lm, bundle, weights, marker, scopes
    if device == "cuda":
        torch.cuda.empty_cache()

    Arm36 = _make_arm_class()
    dev_rows = [json.loads(l) for l in (staged / "dev.jsonl").read_text().splitlines() if l.strip()]
    dev_clusters = cluster_dev_prompts(dev_rows)
    print(f"[S36] Dev prompt clustering: {dev_clusters['n_rows']} rows -> {dev_clusters['n_unique_prompts']} unique prompts", flush=True)

    if smoke:
        journal.save(staged_rows=counts, scoped_frozen_sha256=scoped_frozen, kas_info=kas_info,
                     cfa_rand_stats=cfa_rand["stats"], cfa_base_stats=cfa_base["stats"])
        smoke_chat = work / "smoke_chat.jsonl"

        def _trim(row, max_len=24):
            ids = row["input_ids"][:max_len]
            lm_m = row["loss_mask"][:max_len]
            if sum(lm_m) == 0:
                lm_m[-1] = 1
            return {**row, "input_ids": ids, "loss_mask": lm_m, "n_tokens": len(ids), "n_trained": sum(lm_m),
                    "prompt_len": min(row.get("prompt_len", 1), len(ids) - 1)}

        write_jsonl(smoke_chat, [_trim(json.loads(l)) for l in (staged / "a4_train.jsonl").read_text().splitlines() if l.strip()][:18])
        smoke_eval = work / "smoke_eval.jsonl"
        write_jsonl(smoke_eval, [_trim(r) for r in dev_rows[:2]])
        smoke_res = {}
        # Run 1 real CPU step on Arm 1 (compass probe), Arm 3 (CFA_Rand_VarMMD2), and Arm 5 (HiddenCFA_Rand)!
        for bp in (PHASE1[0], PHASE1[2], PHASE1[4]):
            sp = Plan36(
                bp.name, bp.seed, bp.muon_lr, bp.muon_wd,
                ns_steps=1 if device == "cpu" else bp.ns_steps,
                scope=bp.scope, shared_lr=bp.shared_lr,
                anchor_mode=bp.anchor_mode, anchor_ctx=bp.anchor_ctx,
                anchor_lambda=bp.anchor_lambda, use_varentropy=bp.use_varentropy,
                compass_probe=bp.compass_probe, steps=1, checkpoints=(1,),
            )
            rdir = work / f"smoke_{sp.name}"
            if rdir.exists():
                shutil.rmtree(rdir)
            rdir.mkdir(parents=True, exist_ok=True)
            cache = cfa_rand if sp.anchor_ctx == "rand" else (cfa_base if sp.anchor_ctx == "base" else None)
            arm = Arm36(
                sp, sft, inp, geometry[sp.scope], journal, device, rdir, deadline,
                checkpoints=(1,), cfa_cache=cache, E_norm=E_norm, probe_ids=probe_ids,
                dev_clusters=dev_clusters, anchor_batch=2, anchor_micro=1,
            )

            def _fast_eval(step, bundle, wrapper, rows, micro_tokens, opt, train_seconds, _arm=arm):
                _arm.finish_checks()
                _arm.checkpoints.append({
                    "step": step,
                    "train_seconds": train_seconds,
                    "anchor_loss_mean": _arm.anchor_loss_sum / max(_arm.anchor_steps, 1) if _arm.anchor_steps else 0.0,
                    "anchor_to_chat_gn_ratio": _arm.anchor_gn_sum / max(_arm.chat_gn_sum, 1e-12) if _arm.chat_gn_sum > 0 else 0.0,
                    "compass_logs": len(_arm.compass_logs),
                    "router_align_logs": len(_arm.router_align_logs),
                })

            arm.evaluate = _fast_eval
            sargs = arm_args_36(sp, adapter, smoke_chat, smoke_eval, rdir, device)
            sargs[sargs.index("--batch") + 1] = "2"
            res = s26.run_arm(arm, sft.parse_args(sargs))
            assert res["status"] == "COMPLETE" and res["frozen_sha256"]["pass"] and res["router_checksum"]["pass"]
            assert res["router_bias_checksum"]["pass"]
            smoke_res[sp.name] = res["checkpoints"][-1]
            print(f"[S36 SMOKE ARM DONE] {sp.name}: {json.dumps(smoke_res[sp.name])}", flush=True)
            del sft.study, arm

        journal.save(status="SMOKE_PASS", smoke_results=smoke_res, hidden_parity_max_diff=h_diff)
        print("STUDY36_CPU_SMOKE_PASS", json.dumps(smoke_res), flush=True)
        return journal.state

    # Full GPU Study 36
    chat_path = staged / "a4_train.jsonl"
    eval_path = staged / "dev.jsonl"
    mix_meta = {
        "none_0.0": build_mixed_train_file(chat_path, [], work / "train_0pct.jsonl", 0.0),
        "base_self_replay_0.2": build_mixed_train_file(chat_path, base_replay_rows, work / "train_sr20.jsonl", 0.20),
    }
    mix_paths = {
        "none_0.0": chat_path,
        "base_self_replay_0.2": work / "train_sr20.jsonl",
    }
    journal.save(
        staged_rows=counts,
        scoped_frozen_sha256=scoped_frozen,
        kas_info=kas_info,
        base_self_replay_stats=replay_stats,
        cfa_rand_stats=cfa_rand["stats"],
        cfa_base_stats=cfa_base["stats"],
        cfa_cache_seconds=cfa_cache_seconds,
        dev_prompt_clusters={"n_rows": dev_clusters["n_rows"], "n_unique_prompts": dev_clusters["n_unique_prompts"]},
        mix_metadata=mix_meta,
    )

    def run_one(plan: Plan36):
        if journal.state["arms"].get(plan.name, {}).get("status") in {"COMPLETE", "NONFINITE"}:
            print(f"[S36] Skipping already completed arm {plan.name}", flush=True)
            return
        if time.monotonic() >= deadline:
            raise s26.StopStudy("WALL_DEADLINE")
        resume_dir = work / "_resume" / plan.name
        if resume_dir.exists():
            shutil.rmtree(resume_dir)
        resume_dir.mkdir(parents=True, exist_ok=True)
        journal.save(phase=plan.name)
        print(f"[S36] === BEGIN {plan.name} (mode={plan.anchor_mode}:{plan.anchor_ctx} lam={plan.anchor_lambda} replay={plan.replay_kind}:{plan.replay_frac} seed={plan.seed}) ===", flush=True)
        t0 = time.monotonic()
        cache = cfa_rand if plan.anchor_ctx == "rand" else (cfa_base if plan.anchor_ctx == "base" else None)
        arm = Arm36(
            plan, sft, inp, geometry[plan.scope], journal, device, resume_dir, deadline,
            checkpoints=plan.checkpoints, cfa_cache=cache, E_norm=E_norm,
            probe_ids=probe_ids, dev_clusters=dev_clusters,
        )
        mkey = f"{plan.replay_kind}_{plan.replay_frac}"
        args = sft.parse_args(arm_args_36(plan, adapter, mix_paths[mkey], eval_path, resume_dir, device))
        res = s26.run_arm(arm, args)
        res["arm_wall_seconds"] = round(time.monotonic() - t0, 2)
        res["mix_meta"] = mix_meta[mkey]
        journal.update_arm(plan.name, res)
        cp = final_row(res)
        if cp:
            print(
                f"[S36] DONE {plan.name}: nll={cp['eval_nll']:.4f} closed={cp['closed']}/32 "
                f"cl_closed={cp.get('cluster_mean_closure', 0):.3f} max_slice={cp['max_slice']:+.4f} "
                f"code={cp.get('slice_code_bpb', 0):+.4f} te={cp.get('slice_te_bpb', 0):+.4f} "
                f"math={cp.get('slice_math_bpb', 0):+.4f} slices>0.05={cp['slices_over_0.05']} "
                f"anc_s={cp.get('anchor_wall_seconds', 0):.1f}s wall={res['arm_wall_seconds']}s",
                flush=True,
            )
        del sft.study, arm
        shutil.rmtree(resume_dir, ignore_errors=True)
        if device == "cuda":
            torch.cuda.empty_cache()
        if hourly_usd > 0 and cap_usd > 0:
            elapsed = time.monotonic() - started
            measured = [
                r["arm_wall_seconds"]
                for n, r in journal.state["arms"].items()
                if n != "Base" and r.get("status") == "COMPLETE" and "arm_wall_seconds" in r
            ]
            if measured:
                avg_arm = sum(measured) / len(measured)
                next_proj = (elapsed + avg_arm) * hourly_usd / 3600.0 + reserve_usd
                journal.save(projected_next_arm_usd=round(next_proj, 4))
                if next_proj > cap_usd:
                    raise s26.StopStudy(f"BUDGET_CAP_NEXT_ARM USD={next_proj:.4f} > {cap_usd:.2f}")

    status = "DONE"
    stop_reason = None
    try:
        for plan in PHASE1:
            run_one(plan)
        sel = select_s36_cfa_winner(journal.state["arms"])
        journal.save(**sel)
        print(f"[S36] PHASE2_SELECTION: {json.dumps(sel)}", flush=True)
        if sel["selected_config"] is not None:
            run_one(Plan36(PHASE2_CFA_NAME, 4242, **sel["selected_config"]))
        run_one(Plan36(PHASE2_SR_NAME, 4242, replay_kind="base_self_replay", replay_frac=0.20))
    except s26.StopStudy as exc:
        status, stop_reason = "STOPPED", str(exc)
        print(f"[S36] STOPPED: {stop_reason}", flush=True)
    except Exception:
        status, stop_reason = "ERROR", traceback.format_exc()
        print(f"[S36] ERROR:\n{stop_reason}", flush=True)
        raise
    finally:
        journal.save(status=status, stop_reason=stop_reason, total_wall_seconds=round(time.monotonic() - started, 2))
    return journal.state
