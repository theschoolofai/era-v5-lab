"""Study 26 protocol: Marin MuonH (per_matrix & all_experts) and Prime-RL Polar Express NS5 on real DR2."""
from collections import Counter
from copy import copy
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback
from unittest.mock import patch

import torch

HERE = Path("/opt/study26") if Path("/opt/study26").is_dir() else Path(__file__).resolve().parent
S18 = HERE.parent / "study18_muon_vs_adamw_fullft_mlp_dr2"
sys.path.insert(0, str(S18))
import study_s18 as baseline

s12, s16 = baseline.s12, baseline.s16
RoutingError, StopStudy, NonFinite = baseline.RoutingError, baseline.StopStudy, baseline.NonFinite
event, validate_metrics = baseline.event, baseline.validate_metrics
target_weights = baseline.target_weights
from metrics_s26 import SpectralReference, ZERO_GEOMETRY
from muonh_s26 import expert_bank_key, make_study26_muon, sphere_drift_stats

loss_and_margin = baseline.loss_and_margin
PROFILE = ""
VOLUME = "g10-study26-muonh-polar-vol"
APP_NAME = "g10-study26-muonh-polar"
CAP_USD, TIMEOUT, SOFT_STOP_SECONDS = 2.65, 1850, 1700
CLEANUP_SECONDS = TIMEOUT - SOFT_STOP_SECONDS
GPU_CPU, GPU_MEMORY_MIB = 6, 32768
CHECKPOINTS, BATCH, TARGETS = baseline.CHECKPOINTS, baseline.BATCH, baseline.TARGETS
SCOPES = {"all": (408, 160_432_128), "routed_only": (384, 150_994_944),
          "shared_only": (24, 9_437_184)}
MATRIX_ELEMENTS = SCOPES["all"][1]
OPTIMIZER_SHA = baseline.OPTIMIZER_SHA
CHECKPOINT_SHA = "03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac"
STUDY_FILES = ("study_s26.py", "metrics_s26.py", "muonh_s26.py", "modal_s26.py", "test_s26.py", "PREREG_STUDY26.md")
DEPS = (*baseline.DEPS, *(S18 / name for name in ("study_s18.py", "metrics_s18.py", "optimizer_s18.py")))


@dataclass(frozen=True)
class Plan:
    name: str
    seed: int
    muon_lr: float
    muon_wd: float = 0.0
    ns_steps: int = 5
    scope: str = "all"
    shared_lr: float | None = None
    muon_mode: str = "standard"
    ns_schedule: str = "keller"
    lr = 1e-4
    kind = "hybrid_muon"

    def config(self):
        return {
            "muon_lr": self.muon_lr,
            "muon_wd": self.muon_wd,
            "ns_steps": self.ns_steps,
            "scope": self.scope,
            "shared_lr": self.shared_lr,
            "muon_mode": self.muon_mode,
            "ns_schedule": self.ns_schedule,
        }


PHASE1 = (
    Plan("MuonH_diff_per_mat_3p2e3_s1234", 1234, 0.0032, muon_wd=0.0, scope="all",
         shared_lr=0.00032, muon_mode="muonh_per_matrix", ns_schedule="keller"),
    Plan("MuonH_diff_all_experts_3p2e3_s1234", 1234, 0.0032, muon_wd=0.0, scope="all",
         shared_lr=0.00032, muon_mode="muonh_all_experts", ns_schedule="keller"),
    Plan("MuonH_routed_only_3p2e3_s1234", 1234, 0.0032, muon_wd=0.0, scope="routed_only",
         shared_lr=None, muon_mode="muonh_per_matrix", ns_schedule="keller"),
    Plan("Muon_PolarExpress_diff_3p47e3_wd01_s1234", 1234, 0.003466, muon_wd=0.1, scope="all",
         shared_lr=0.0003466, muon_mode="standard", ns_schedule="polar_express"),
)
PHASE1_SELECTABLE = PHASE1
PHASE2_MUON = "Muon_s26_winner_s4242"
ARM_NAMES = ("Base", *(p.name for p in PHASE1), PHASE2_MUON)
REPORTS = frozenset({"summary.json", *(f"{name}.json" for name in ARM_NAMES)})
MANIFEST = baseline.MANIFEST
BASE_SHA256 = "3650d9017042103db2e135c1b3aa2fc4609e75eae659cf0151364a39c5276a1c"
ARM1_NAME = "MuonH_diff_per_mat_3p2e3_s1234"
ARM1_SHA256 = "62025394109fdb1aa6d5e24de3e23598b5dd9c5c248190725d770a3258979f3b"
SOURCE_SUMMARY_SHA256 = "fab297c03ad344e8920f84cc9aa2d0bbba35f880b828c10367338686a9c9b476"
BASE_HELDOUT_SHA256 = "bddab3423034cfffefd5814eb188ffd73892312aad219765719f77c9cf198997"
BASE_CHECKSUMS = {
    "input_archive_sha256": s12.INPUT_ARCHIVE_SHA256,
    "frozen_sha256": "858edf1f0539876d914f64d06b593e3667974cbd7a75e7220437d91a905048b4",
    "router_checksum": "5c4704b2d2f31dc76e1a04b098fc056d14a9743924630489e1409357d027e17d",
    "router_bias_checksum": "1eca1976c199bbae37dc0fc62470114412317e87790cfe310a6af4e497c8d1b5",
}
BASE_PROVENANCE = {"base_sha256": BASE_SHA256, "study20_summary_sha256": SOURCE_SUMMARY_SHA256,
                   "base_heldout_sha256": BASE_HELDOUT_SHA256, "step_zero": BASE_CHECKSUMS}


def fingerprint():
    files = (*(HERE / name for name in STUDY_FILES), *DEPS)
    return hashlib.sha256("".join(s12.sha256(path) for path in files).encode()).hexdigest()


def load_harness(repo):
    sys.path.insert(0, str(repo / "teams/07-infrastructure"))
    capstone = repo / s16.CAPSTONE
    path = capstone / "sft_g5.py"
    if s12.sha256(path) != s16.RUNNER_SHA or s12.sha256(capstone / "hybrid_optim.py") != OPTIMIZER_SHA:
        raise ValueError("pinned trainer or optimizer SHA-256 mismatch")
    source = baseline.patch_harness(path.read_text())
    edits = (
        ("            gn = torch.nn.utils.clip_grad_norm_(params, args.clip)",
         "            gn = float(torch.nn.utils.clip_grad_norm_(params, args.clip))\n"
         "            study.check_loss(gn, step + 1, field='grad_norm')"),
        ('"grad_norm": float(gn)', '"grad_norm": gn'),
        ("            opt.step(sync_fn=", "            study.count_zero_grad()\n            opt.step(sync_fn="),
        ('"step": done, "optim_seconds":', '"step": done, "zero_grad_skipped_total": study.skips(), "optim_seconds":'),
        ('        rng.setstate(st["rng"])\n        order[:], log[:]',
         '        study.restore_counter(st["zero_grad_skipped_total"])\n'
         '        rng.setstate(st["rng"])\n        order[:], log[:]'),
    )
    for before, after in edits:
        if source.count(before) != 1:
            raise RuntimeError("pinned trainer telemetry anchor mismatch")
        source = source.replace(before, after)
    spec = importlib.util.spec_from_file_location("study26_sft", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(path), "exec"), vars(module))
    return module


def matrix_scope(name):
    if ".moe.experts." in name:
        return "routed_only"
    if ".moe.shared." in name:
        return "shared_only"
    raise RoutingError("MLP matrix is outside the pinned MoE expert submodules")


def partition(weights):
    scopes = {"routed_only": {}, "shared_only": {}}
    for name, weight in weights.items():
        scopes[matrix_scope(name)][name] = weight
    if len(weights) == TARGETS and any(
            (len(subset), sum(p.numel() for p in subset.values())) != SCOPES[scope]
            for scope, subset in scopes.items()):
        raise RoutingError("pinned routed/shared inventory differs")
    return {**scopes, "all": weights}


def routed_bank_names(weights):
    banks: dict[str, list[str]] = {}
    for name in sorted(weights):
        key = expert_bank_key(name)
        if key is not None:
            banks.setdefault(key, []).append(name)
    return banks


def set_scope(lm, weights, marker=None):
    lm.requires_grad_(False)
    for param in weights.values():
        param.requires_grad_(True)
    if marker is not None:
        marker.requires_grad_(True)


def scoped_frozen(lm, scopes, marker, marker_ids):
    result = {}
    for scope, weights in scopes.items():
        set_scope(lm, weights, marker)
        result[scope] = Arm.frozen_sha256(lm, marker, marker_ids)
    return result


def build_optimizer(native, plan, params, **kwargs):
    if kwargs["kind"] != plan.kind or kwargs["muon_lr"] != plan.muon_lr or kwargs["wd"] != 0.0:
        raise RoutingError("pinned hybrid optimizer arguments changed")
    params = list(params)
    muon_cls = make_study26_muon(native, mode=plan.muon_mode, ns_schedule=plan.ns_schedule)
    with patch.object(native, "Muon", muon_cls):
        optimizer = native.build_optimizer(params, **kwargs)
    muon = dict(optimizer.named)["muon"]
    name_by_id = {id(p): name for name, p in params
                  if p.requires_grad and p is not kwargs["marker_param"]}
    if plan.shared_lr is not None:
        if plan.scope != "all":
            raise RoutingError("differential shared_lr requires scope='all'")
        original, = muon.param_groups
        muon.param_groups.clear()
        for scope, glr in (("routed_only", plan.muon_lr), ("shared_only", plan.shared_lr)):
            group_params = [p for p in original["params"] if matrix_scope(name_by_id[id(p)]) == scope]
            g_mode = plan.muon_mode if scope == "routed_only" else (
                "muonh_per_matrix" if plan.muon_mode == "muonh_all_experts" else plan.muon_mode
            )
            extra = {"lr": glr, "base_lr": glr, "moe_scope": scope,
                     "muon_mode": g_mode, "ns_schedule": plan.ns_schedule}
            if g_mode == "muonh_all_experts":
                bank_map: dict[str, list[int]] = {}
                for idx, p in enumerate(group_params):
                    bk = expert_bank_key(name_by_id[id(p)])
                    if bk is None:
                        raise RoutingError("routed param missing expert bank key")
                    bank_map.setdefault(bk, []).append(idx)
                extra["expert_banks_idx"] = [bank_map[k] for k in sorted(bank_map)]
            muon.add_param_group({**original, "params": group_params, **extra})
    else:
        for group in muon.param_groups:
            group.update(muon_mode=plan.muon_mode, ns_schedule=plan.ns_schedule)
    for group in muon.param_groups:
        group.update(weight_decay=plan.muon_wd, ns_steps=plan.ns_steps)
    optimizer.meta.update(rule="MLP matrices on Muon; marker head on the pinned elementwise path",
                          **plan.config())
    return optimizer


def routing(opt, weights, marker, marker_ids, plan, target_count=TARGETS):
    ids = {id(weight) for weight in weights.values()}
    elements = sum(weight.numel() for weight in weights.values())
    if (len(ids) != len(weights) or id(marker) in ids
            or marker.ndim != 2 or len(set(marker_ids)) != 9
            or (target_count == TARGETS and (len(ids), elements) != SCOPES[plan.scope])):
        raise RoutingError("matrix or marker inventory differs")
    optimizers = dict(opt.named)
    if opt.meta["kind"] != plan.kind or set(optimizers) != {"muon", "adamw"}:
        raise RoutingError("native hybrid optimizer inventory differs")
    muon, marker_opt = optimizers["muon"], optimizers["adamw"]
    groups = muon.param_groups
    routed = [id(param) for group in groups for param in group["params"]]
    expected_lrs = {plan.muon_lr} if plan.shared_lr is None else {plan.muon_lr, plan.shared_lr}
    if (set(routed) != ids or len(routed) != len(ids) or opt.meta["muon_params"] != elements
            or any(group["base_lr"] not in expected_lrs or group["weight_decay"] != plan.muon_wd
                   or group["ns_steps"] != plan.ns_steps or group["momentum"] != 0.95
                   or not group["nesterov"] or not group["skip_zero_grad"]
                   or group.get("ns_schedule") != plan.ns_schedule for group in groups)):
        raise RoutingError("Muon routing or param-group controls differ")
    bank_count = 0
    if plan.shared_lr is not None:
        expected_routed = {id(weight) for name, weight in weights.items() if matrix_scope(name) == "routed_only"}
        expected_shared = {id(weight) for name, weight in weights.items() if matrix_scope(name) == "shared_only"}
        if ([group.get("moe_scope") for group in groups] != ["routed_only", "shared_only"]
                or {id(param) for param in groups[0]["params"]} != expected_routed
                or {id(param) for param in groups[1]["params"]} != expected_shared
                or groups[0]["base_lr"] != plan.muon_lr or groups[1]["base_lr"] != plan.shared_lr
                or any(set(state) != {"buf"} for state in muon.state.values())):
            raise RoutingError("differential shared_lr partition or momentum-only state differs")
        if plan.muon_mode == "muonh_all_experts":
            bidx = groups[0].get("expert_banks_idx", [])
            bank_count = len(bidx)
            flat = [i for bank in bidx for i in bank]
            if sorted(flat) != list(range(len(groups[0]["params"]))) or (target_count == TARGETS and bank_count != 24):
                raise RoutingError("all_experts bank index partition invalid")
    if (not isinstance(marker_opt, torch.optim.AdamW) or len(marker_opt.param_groups) != 1):
        raise RoutingError("marker elementwise optimizer differs")
    marker_group = marker_opt.param_groups[0]
    if (list(map(id, marker_group["params"])) != [id(marker)]
            or marker_group["weight_decay"] != 0.0 or marker_group["base_lr"] != 0.01):
        raise RoutingError("marker LR, decay, or parameter scope differs")
    return {"mlp_matrices": len(ids), "muon_matrices": len(ids), "muon_params": elements,
            "expert_banks": bank_count, **plan.config(), "skip_zero_grad": True,
            "momentum": 0.95, "nesterov": True, "marker_rows": 9, "marker_lr": 0.01,
            "marker_wd": 0.0, "marker_optimizer": "adamw"}


def count_zero_grads(weights, count):
    grads = [p.grad for p in weights if p.grad is not None]
    if grads:
        norms = torch._foreach_norm(grads, float("inf"))
        count.add_(torch.stack(norms).eq(0).sum())


class Arm(baseline.Arm):
    initial_norms = None
    all_experts_banks = None

    def enable_mlp(self, lm, dtmask):
        scopes = partition(target_weights(lm, dtmask, self.target_count))
        self.weights = scopes[self.plan.scope]
        set_scope(lm, self.weights)
        self.initial_norms = {name: float(w.detach().double().norm().item()) for name, w in self.weights.items()}
        self.all_experts_banks = routed_bank_names(self.weights) if self.plan.muon_mode == "muonh_all_experts" else None
        return {"method": "mlp", "targets": len(self.weights)}

    def build_optimizer(self, native, params, **kwargs):
        return build_optimizer(native, self.plan, params, **kwargs)

    def bind(self, lm, dtmask, marker, marker_ids, params, opt, router, frozen, route, bias, spec):
        super().bind(lm, dtmask, marker, marker_ids, params, opt, router, frozen, route, bias, spec)
        if self.target_count == TARGETS:
            expected = self.journal.state["scoped_frozen_sha256"][self.plan.scope]
            if (frozen, route, bias) != (expected, BASE_CHECKSUMS["router_checksum"],
                                        BASE_CHECKSUMS["router_bias_checksum"]):
                raise RoutingError("arm step-zero scoped checksums differ from the verified Base")
        self.skip_counter = torch.zeros((), device=marker.device, dtype=torch.int64)

    def routing_check(self):
        return routing(self.opt, self.weights, self.marker, self.marker_ids, self.plan, self.target_count)

    @torch.no_grad()
    def restore(self, lm, tensors):
        parameters = self.checkpoint_model(lm)
        if (tensors.keys() != self.trainable or parameters.keys() != self.trainable
                or any(tensors[name].shape != param.shape or tensors[name].dtype != param.dtype
                       for name, param in parameters.items())):
            raise RoutingError("resume trainable tensors differ from the pinned model")
        for name, param in parameters.items():
            param.copy_(tensors[name])

    @staticmethod
    def check_loss(loss, step, field="train_loss"):
        if not math.isfinite(loss):
            value = "nan" if math.isnan(loss) else ("+inf" if loss > 0 else "-inf")
            raise NonFinite(step, field, value)

    def count_zero_grad(self):
        count_zero_grads(self.weights.values(), self.skip_counter)

    def skips(self):
        return int(self.skip_counter.item())

    def restore_counter(self, total):
        if self.routing_check() != self.routing or not 0 <= total <= len(self.weights) * self.opt.steps:
            raise RoutingError("resumed optimizer group or skip count differs")
        self.skip_counter.fill_(total)

    def telemetry(self, train_seconds):
        optim_seconds = self.opt.optim_seconds
        return {"optim_seconds": optim_seconds, "train_seconds": train_seconds,
                "optim_share": optim_seconds / train_seconds if train_seconds else 0.0,
                "zero_grad_skipped_total": self.skips(), "optimizer_steps": self.opt.steps,
                "trainable_mlp_matrices": len(self.weights)}

    def evaluate(self, step, bundle, wrapper, rows, micro_tokens, opt, train_seconds):
        if any(row["step"] == step for row in self.checkpoints):
            return
        self.finish_checks()
        row, _ = baseline.evaluate(
            self.sft, step, bundle, wrapper, rows, micro_tokens, self.inp, self.device,
            self.journal.state["base_heldout"], self.geometry, self.weights,
            self.telemetry(train_seconds), self.check_deadline,
        )
        drift = sphere_drift_stats(self.initial_norms, self.weights, all_experts_banks=self.all_experts_banks)
        row.update(drift)
        if self.plan.muon_mode == "muonh_per_matrix" and drift["max_rel_matrix_norm_drift"] > 1e-4:
            raise RoutingError(f"MuonH per-matrix sphere drift exceeded 1e-4: {drift}")
        if self.plan.muon_mode == "muonh_all_experts" and drift.get("max_rel_bank_norm_drift", 1.0) > 1e-4:
            raise RoutingError(f"MuonH all_experts bank sphere drift exceeded 1e-4: {drift}")
        bundle.model.train()
        self.checkpoints.append(row)
        s12.write_json(self.partial, self.checkpoints)
        self.journal.update_arm(self.plan.name, self.report("RUNNING"))
        event("CHECKPOINT", arm=self.plan.name, **row)

    def report(self, status, **extra):
        return {"status": status, "plan": {**asdict(self.plan), "optimizer": self.plan.kind},
                "checkpoints": self.checkpoints, "optimizer_steps": self.opt.steps,
                "zero_grad_skipped_total": self.skips(), **extra}


def run_arm(arm, args):
    try:
        arm.sft.study = arm
        report = arm.sft.run(args)
    except NonFinite as exc:
        checks = arm.finish_checks()
        event("NONFINITE", arm=arm.plan.name, step=exc.step, field=exc.field, value=exc.value)
        return arm.report("NONFINITE", nonfinite_step=exc.step, nonfinite_field=exc.field,
                          nonfinite_value=exc.value, **checks)
    except BaseException:
        if arm.bound:
            arm.finish_checks()
        raise
    checks = arm.finish_checks()
    if [row["step"] for row in arm.checkpoints] != list(arm.schedule):
        raise RuntimeError("checkpoint coverage mismatch")
    return arm.report("COMPLETE", **checks, telemetry=arm.telemetry(arm.checkpoints[-1]["train_seconds"]),
                      peak_allocated_bytes=report["train_peak_memory_bytes"],
                      rows={"train": report["train_rows"], "eval": report["eval_rows"]})


def select_muon(arms):
    finite = []
    for plan in PHASE1_SELECTABLE:
        row = baseline.final_checkpoint(arms.get(plan.name, {}))
        if row and all(math.isfinite(row[key]) for key in ("eval_nll", "closed", "max_slice", "weight_fro")):
            finite.append((plan, row))
    tier1 = [item for item in finite if item[1]["closed"] >= 26 and item[1]["eval_nll"] <= 5.2400]
    tier2 = [item for item in finite if item[1]["closed"] >= 24 and item[1]["eval_nll"] <= 5.2705]
    if tier1:
        plan, _ = min(tier1, key=lambda item: (item[1]["max_slice"], item[1]["eval_nll"], item[1]["weight_fro"]))
        reason = "tier1_closed_ge_26_nll_le_5.24_min_max_slice"
    elif tier2:
        plan, _ = min(tier2, key=lambda item: (item[1]["max_slice"], item[1]["eval_nll"]))
        reason = "tier2_closed_ge_24_nll_le_5.2705_min_max_slice"
    elif finite:
        plan, _ = min(finite, key=lambda item: (-item[1]["closed"], item[1]["eval_nll"]))
        reason = "tier3_fallback_max_closed_then_eval_nll"
    else:
        return {"selected_source_arm": None, "selected_config": None, "selected_reason": "no_finite_muon_at_step_243"}
    return {"selected_source_arm": plan.name, "selected_config": plan.config(), "selected_reason": reason}


def run_phases(run, journal):
    if journal.state["arms"].get("Base", {}).get("status") != "COMPLETE":
        raise RoutingError("verified Base must be imported before running Phase 1")
    for plan in PHASE1:
        run(plan)
    selection = select_muon(journal.state["arms"])
    journal.save(**selection)
    event("PHASE2_SELECTION", **selection)
    if selection["selected_config"] is None:
        raise StopStudy("NO_FINITE_MUON_AT_243")
    run(Plan(PHASE2_MUON, 4242, **selection["selected_config"]))


class Journal(baseline.Journal):
    def __init__(self, root, commit, signature):
        super().__init__(root, commit, signature)
        self.state.update(budget_usd=CAP_USD, wall_timeout_seconds=TIMEOUT,
                          soft_stop_seconds=SOFT_STOP_SECONDS, checkpoint_sha256=CHECKPOINT_SHA,
                          delta_spectral_norm_definition="FP64 mean and max of sigma_1 across the active trainable MLP deltas",
                          sphere_drift_gate="FP64 max relative Frobenius norm drift <= 1e-4 for MuonH arms",
                          timing_definition="Native synchronized optimizer step; training loop includes skip telemetry and excludes checkpoint I/O and evaluations")
        self.state.pop("optimizer_guard_timing", None)

    def save(self, **fields):
        self.state.update(fields)
        self.state.update(baseline.comparisons(self.state["arms"]))
        s12.write_json(self.path, self.state)
        paths = sorted(path for path in self.root.iterdir() if path.name != MANIFEST)
        if any(path.name not in REPORTS or path.is_symlink() or not path.is_file() for path in paths):
            raise ValueError("aggregate-only report allowlist rejected a path")
        temp = self.root / ".manifest.tmp"
        temp.write_text("".join(f"{s12.sha256(path)}  {path.name}\n" for path in paths))
        temp.replace(self.root / MANIFEST)
        self.commit()

    def update_arm(self, name, report, **fields):
        if name not in ARM_NAMES:
            raise ValueError("unknown report arm")
        s12.write_json(self.root / f"{name}.json", report)
        self.state["arms"][name] = report
        self.save(**fields)


def verify_base_source(source):
    base_bytes = (source / "Base.json").read_bytes()
    heldout_path = source / "base_heldout.json"
    if (hashlib.sha256(base_bytes).hexdigest() != BASE_SHA256
            or s12.sha256(heldout_path) != BASE_HELDOUT_SHA256):
        raise RoutingError("Study 20 Base or held-out aggregate digest differs")
    report, heldout = json.loads(base_bytes), s12.read_json(heldout_path)
    base, = report["checkpoints"]
    if (report["status"] != "COMPLETE" or base["step"] != 0 or base["closed"] != 0
            or base["bpb_all"] != heldout["bpb_all"] or base["weight_fro"] != 0.0):
        raise RoutingError("Study 20 Base metrics differ")
    return base_bytes, report, heldout


def verify_step_zero(model, marker, marker_ids, archive_sha256):
    import router

    router.assert_router_frozen(model)
    checks = {"input_archive_sha256": archive_sha256,
              "frozen_sha256": Arm.frozen_sha256(model, marker, marker_ids),
              "router_checksum": router.router_checksum(model),
              "router_bias_checksum": router.router_bias_checksum(model)}
    if checks != BASE_CHECKSUMS:
        raise RoutingError("loaded step-zero model differs from Study 20 Base")
    return checks


def import_base(source, journal, checks):
    if checks != BASE_CHECKSUMS:
        raise RoutingError("Study 20 Base parity not verified")
    data, report, heldout = verify_base_source(source)
    path = journal.root / "Base.json"
    arms = journal.state["arms"]
    if "Base" in arms:
        if (arms["Base"] != report or path.read_bytes() != data
                or journal.state["base_reused"] != BASE_PROVENANCE
                or journal.state["base_heldout"] != heldout):
            raise RoutingError("resumed Base aggregate or provenance differs")
        return
    if arms:
        raise RoutingError("fresh journal contains unexpected arm results")
    path.write_bytes(data)
    arms["Base"] = report
    journal.save(base_heldout=heldout, base_reused=BASE_PROVENANCE)
    event("BASE_REUSED", **BASE_PROVENANCE)


def base_model(sft, adapter, device, archive_sha256):
    import team5_adapter as ta

    bundle = ta.build(adapter, device=device).require_bundle()
    lm = bundle.model.eval()
    weights = target_weights(lm, sft.dtmask)
    lm.requires_grad_(False)
    for param in weights.values():
        param.requires_grad_(True)
    marker_ids = [bundle.artifacts.tokenizer.token_to_id(sft.render.T[name]) for name in sft.MARKER_NAMES]
    marker = sft.enable_head_rows(lm, marker_ids)
    checks = verify_step_zero(lm, marker, marker_ids, archive_sha256)
    return bundle, weights, marker, marker_ids, checks


def stage_inputs(root, mount, repo, device):
    inp, adapter, staged = s16.stage_inputs(root, mount, repo, device)
    sft = load_harness(repo)
    counts = baseline.audit_staged(sft, staged)
    if counts != {"train": 3903, "eval": 147}:
        raise ValueError("staged train/eval row inventory differs")
    return inp, adapter, staged, sft, counts


def execute(mount, root, journal, started, deadline, hourly, reserve):
    device = "cuda"
    if time.monotonic() >= deadline:
        raise StopStudy("WALL_DEADLINE")
    inp, adapter, staged, sft, counts = stage_inputs(root, mount, s16.REPO, device)
    journal.save(phase="base", staged_rows=counts)
    bundle, weights, marker, marker_ids, checks = base_model(sft, adapter, device, s12.INPUT_ARCHIVE_SHA256)
    import_base(mount / "base", journal, checks)
    arm1_src = mount / "base" / f"{ARM1_NAME}.json"
    if arm1_src.is_file() and ARM1_NAME not in journal.state["arms"]:
        arm1_bytes = arm1_src.read_bytes()
        if hashlib.sha256(arm1_bytes).hexdigest() != ARM1_SHA256:
            raise RoutingError("staged Run 1 Arm 1 SHA-256 differs")
        (journal.root / f"{ARM1_NAME}.json").write_bytes(arm1_bytes)
        journal.state["arms"][ARM1_NAME] = json.loads(arm1_bytes)
        journal.save(arm1_reused_sha256=ARM1_SHA256)
        event("ARM1_REUSED", arm=ARM1_NAME, sha256=ARM1_SHA256)
    started_spectral = time.perf_counter()
    scopes = partition(weights)
    scoped = scoped_frozen(bundle.model, scopes, marker, marker_ids)
    if scoped["all"] != checks["frozen_sha256"]:
        raise RoutingError("all-MLP freeze digest differs from step-zero Base")
    geometry = {key: SpectralReference(scopes[key]) for key in ("routed_only", "shared_only")}
    geometry["all"] = copy(geometry["routed_only"])
    geometry["all"].groups = geometry["routed_only"].groups + geometry["shared_only"].groups
    journal.save(scoped_frozen_sha256=scoped, base_spectral_cache={
        "seconds": time.perf_counter() - started_spectral,
        "orthogonality_max_abs": max(g.orthogonality_error for g in geometry.values()),
        "matrix_shapes": dict(Counter("x".join(map(str, w.shape)) for w in weights.values())),
        "matrix_elements": sum(w.numel() for w in weights.values())})
    del bundle, weights, marker, scopes
    arms = journal.state["arms"]

    def run(plan):
        if arms.get(plan.name, {}).get("status") in {"COMPLETE", "NONFINITE"}:
            return
        if time.monotonic() >= deadline:
            raise StopStudy("WALL_DEADLINE")
        resume = mount / "_resume" / plan.name
        resume.mkdir(parents=True, mode=0o700, exist_ok=True)
        journal.save(phase=plan.name)
        event("BEGIN_ARM", arm=plan.name)
        arm_started = time.monotonic()
        arm = Arm(plan, sft, inp, geometry[plan.scope], journal, device, resume, deadline)
        result = run_arm(arm, sft.parse_args(baseline.arm_args(plan, adapter, staged, resume, device)))
        result["arm_wall_seconds"] = time.monotonic() - arm_started
        journal.update_arm(plan.name, result)
        del sft.study, arm
        shutil.rmtree(resume)
        journal.commit()
        measured = [r["arm_wall_seconds"] for name, r in arms.items()
                    if name != "Base" and r["status"] == "COMPLETE"
                    and "arm_wall_seconds" in r]
        if len(measured) >= 2:
            pending = sum(arms.get(name, {}).get("status") not in {"COMPLETE", "NONFINITE"}
                          for name in ARM_NAMES if name != "Base")
            projected = ((time.monotonic() - started + pending * max(measured))
                         * hourly / 3600 + reserve)
            journal.save(projected_spend_usd=projected)
            if projected > CAP_USD:
                raise StopStudy(f"BUDGET_PROJECTION USD={projected:.4f}")

    run_phases(run, journal)


def run_study(mount, commit, started, deadline, hourly, reserve):
    journal = Journal(mount / "out", commit, fingerprint())
    if journal.state["status"] == "DONE":
        raise RuntimeError("this allocation already has a completed run")
    journal.save()
    root = Path("/tmp/study26-work")
    root.mkdir(mode=0o700, exist_ok=True)
    try:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("native CUDA BF16 required")
        torch.set_float32_matmul_precision("highest")
        with (root / "private.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
            execute(mount, root, journal, started, deadline, hourly, reserve)
        journal.save(status="DONE", phase="complete", function_elapsed_seconds=time.monotonic() - started)
    except (StopStudy, RoutingError, NonFinite) as exc:
        reason = str(exc) if isinstance(exc, (StopStudy, RoutingError)) else "BASE_NONFINITE"
        journal.save(status="STOPPED", stop_reason=reason, function_elapsed_seconds=time.monotonic() - started)
        event("ESCALATE", phase=journal.state["phase"], reason=reason)
    except BaseException as exc:
        frames = [[Path(f.filename).name, f.name, f.lineno] for f in traceback.extract_tb(exc.__traceback__)]
        journal.save(status="FAILED", error_type=type(exc).__name__, frames=frames,
                     function_elapsed_seconds=time.monotonic() - started)
        event("ESCALATE", phase=journal.state["phase"], reason=type(exc).__name__, frames=frames)
        raise RuntimeError("Study 26 pinned execution failed") from None
    return journal.state["status"]
