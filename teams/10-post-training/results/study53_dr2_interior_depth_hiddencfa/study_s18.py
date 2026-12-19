"""Study 18 protocol around the pinned native SFT loop."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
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
from unittest.mock import patch

import torch

HERE = Path("/opt/study18") if Path("/opt/study18").is_dir() else Path(__file__).resolve().parent
os.environ["STUDY16_TEST_ONLY"] = "1"
sys.path.insert(0, str(HERE.parent / "study16_sst_vs_dt_dr2"))
import modal_s16 as s16

from metrics_s18 import SpectralReference, ZERO_GEOMETRY, loss_and_margin
from optimizer_s18 import RoutingError, guard_benchmark, routing, skipped_total, tracked_class

s12 = s16.s12
PROFILE = ""
VOLUME = "g10-study18-muon-sft-vol"
APP_NAME = "g10-study18-muon-sft"
CHECKPOINTS = (61, 122, 183, 243)
BATCH = 16
TARGETS = 408
TIMEOUT = 2700
CLEANUP_SECONDS = 45
CAP_USD = 5.0
REFERENCE_NLL = 5.2370
REFERENCE_CLOSED = 27
OPTIMIZER_SHA = "8d71ac002752cb41f57cf9feb040c7711f2fb069a25d97d167e2d1cd8440590f"
DEPS = (
    HERE.parent / "study16_sst_vs_dt_dr2/modal_s16.py",
    HERE.parent / "study16_sst_vs_dt_dr2/study16_config.json",
    HERE.parent / "study16_sst_vs_dt_dr2/sst_projector.py",
    HERE.parent / "study12_dr2_pareto/modal_s12.py",
    HERE.parent / "study12_dr2_pareto/rl_job_blocksize.patch",
)
STUDY_FILES = ("modal_s18.py", "study_s18.py", "metrics_s18.py", "optimizer_s18.py",
               "test_s18.py", "PREREG_STUDY18.md")


@dataclass(frozen=True)
class Plan:
    name: str
    seed: int
    muon_lr: float | None = None
    lr: float = 1e-4

    @property
    def kind(self):
        return "adamw" if self.muon_lr is None else "hybrid_muon"


PHASE1 = (
    Plan("AdamW_1e4_s1234", 1234),
    Plan("Muon_1e3_s1234", 1234, 1e-3),
    Plan("Muon_2e3_s1234", 1234, 2e-3),
    Plan("Muon_6e3_s1234", 1234, 6e-3),
)
PHASE2_ADAM = Plan("AdamW_1e4_s4242", 4242)
PHASE2_MUON = "Muon_best_s4242"
ARM_NAMES = ("Base", *(p.name for p in PHASE1), PHASE2_ADAM.name, PHASE2_MUON)
REPORTS = frozenset({"summary.json", *(f"{name}.json" for name in ARM_NAMES)})
MANIFEST = "SHA256SUMS.txt"
THRESHOLDS = {"dt_5.2705": 5.2705, "fullft_5.2400": 5.2400}


class StopStudy(RuntimeError):
    pass


class NonFinite(RuntimeError):
    def __init__(self, step, field, value=None):
        self.step, self.field, self.value = step, field, value
        super().__init__(field)


def fingerprint():
    return hashlib.sha256("".join(s12.sha256(p) for p in (
        *(HERE / name for name in STUDY_FILES), *DEPS)).encode()).hexdigest()


def patch_harness(source):
    edits = (
        ('    if method == "full":\n',
         '    if method == "mlp":\n        return study.enable_mlp(lm, dtmask)\n'
         '    if method == "full":\n'),
        ('bench.frozen_sha256(lm, marker_ids if marker_param is not None else None)',
         'study.frozen_sha256(lm, marker_param, marker_ids)'),
        ('    opt = ho.build_optimizer(\n', '    opt = study.build_optimizer(ho,\n'),
        ('    lm.train()\n    rng = random.Random(args.seed)',
         '    study.bind(lm, dtmask, marker_param, marker_ids, params, opt, g10_router,\n'
         '               frozen_before, router_before, bias_before, bundle.spec)\n'
         '    watch_name, watch = next(iter(study.weights.items()))\n'
         '    lm.train()\n    rng = random.Random(args.seed)'),
        ('        lm.load_state_dict(st["model"], strict=True)',
         '        study.restore(lm, st["model"])'),
        ('    with block_recompute(lm, getattr(args, "grad_checkpointing", False))',
         '    if resumed is not None:\n'
         '        study.evaluate(start_step, bundle, wrapper, eval_rows, args.micro_tokens, opt, prior_s)\n'
         '        t0 = time.perf_counter() - prior_s\n'
         '    with block_recompute(lm, getattr(args, "grad_checkpointing", False))'),
        ('        for step in range(start_step, args.steps):\n',
         '        for step in range(start_step, args.steps):\n'
         '            study.check_deadline()\n'),
        ('            loss, count = bench.accumulate(wrapper, mbs, device)\n',
         '            loss, count = bench.accumulate(wrapper, mbs, device)\n'
         '            study.check_loss(loss, step + 1)\n'),
        ('    if save_every and step + 1 < args.steps and (capped or (step + 1) % save_every == 0):',
         '    if study.due(step + 1):\n'
         '                pause_start = time.perf_counter()'),
        ('torch.save({"key": run_key, "model": lm.state_dict(), "opt": opt.state_dict(),',
         'torch.save({"key": run_key, "model": study.checkpoint_model(lm), "opt": opt.state_dict(),'),
        ('                    os.replace(tmp, ckpt)\n            if capped:',
         '                    os.replace(tmp, ckpt)\n'
         '                study.commit()\n'
         '                study.evaluate(step + 1, bundle, wrapper, eval_rows, args.micro_tokens, opt, pause_start - t0)\n'
         '                t0 += time.perf_counter() - pause_start\n'
         '            if capped:'),
        ('choices=("full", "lora", "dt", "markers"), required=True',
         'choices=("full", "lora", "dt", "markers", "mlp"), required=True'),
    )
    # Preserve setup, loss, sample order and schedule from the pinned runner.
    start = source.index("    lm.eval()\n    g10_router.clear_router_bias_load(lm)")
    end = source.index("\n\nclass _SftLoaderState:", start)
    source = source[:start] + '    report["log"] = log\n    return report\n' + source[end:]
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError("pinned trainer patch anchor mismatch")
        source = source.replace(before, after)
    return source


def load_harness(repo):
    sys.path.insert(0, str(repo / "teams/07-infrastructure"))
    capstone = repo / s16.CAPSTONE
    path = capstone / "sft_g5.py"
    if s12.sha256(path) != s16.RUNNER_SHA or s12.sha256(capstone / "hybrid_optim.py") != OPTIMIZER_SHA:
        raise ValueError("pinned trainer or optimizer SHA-256 mismatch")
    spec = importlib.util.spec_from_file_location("study18_sft", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(patch_harness(path.read_text()), str(path), "exec"), vars(module))
    return module


def arm_args(plan, adapter, staged, resume, device):
    args = [
        "--adapter-config", str(adapter), "--train", str(staged / "a4_train.jsonl"),
        "--eval", str(staged / "dev.jsonl"), "--method", "mlp",
        "--optimizer", plan.kind, "--lr", str(plan.lr), "--wd", "0",
        "--marker-rows", "--marker-lr", "0.01", "--steps", str(CHECKPOINTS[-1]),
        "--batch", str(BATCH), "--seed", str(plan.seed), "--device", device,
        "--save-every", str(CHECKPOINTS[-1]), "--no-before", "--out", str(resume),
    ]
    if plan.muon_lr is not None:
        args.extend(("--muon-lr", str(plan.muon_lr)))
    return args


def target_weights(model, dtmask, count=TARGETS):
    layers = {name: layer for name, layer in model.named_modules()
              if dtmask.target_match(name, dtmask.TARGET_SETS["g5_mlp"])}
    if len(layers) != count or any(not isinstance(layer, torch.nn.Linear) for layer in layers.values()):
        raise RoutingError("pinned MLP matrix inventory changed")
    weights = {name: layer.weight for name, layer in layers.items()}
    if any(weight.ndim != 2 or weight.dtype != torch.float32 for weight in weights.values()):
        raise RoutingError("MLP master weights changed dtype or dimensionality")
    return weights


def telemetry(opt=None, train_seconds=0.0):
    optim_seconds = opt.optim_seconds if opt is not None else 0.0
    return {"optim_seconds": optim_seconds, "train_seconds": train_seconds,
            "optim_share": optim_seconds / train_seconds if train_seconds else 0.0,
            "zero_grad_skipped_total": skipped_total(opt) if opt is not None else 0,
            "optimizer_steps": opt.steps if opt is not None else 0}


def validate_metrics(step, metrics):
    for key, value in metrics.items():
        values = value.values() if isinstance(value, dict) else (value,)
        if any(isinstance(v, float) and not math.isfinite(v) for v in values):
            raise NonFinite(step, key)


def evaluate(sft, step, bundle, wrapper, rows, micro_tokens, inp, device, base_heldout,
             geometry=None, weights=None, timers=None, deadline=None):
    bundle.model.eval()
    torch_device = torch.device(device)
    if deadline:
        deadline()
    t0 = time.perf_counter()
    metrics = loss_and_margin(sft, wrapper, rows, device, micro_tokens)
    validate_metrics(step, metrics)
    if step == 0 and abs(metrics["eval_nll"] - 5.732080) > 1e-3:
        raise StopStudy(f"BASE_NLL_PARITY measured={metrics['eval_nll']:.9f}")
    t1 = time.perf_counter()
    with torch.no_grad():
        retained = s16.forgetting(inp, bundle, torch_device.type)
        validate_metrics(step, retained)
        if step == 0 and abs(retained["bpb_all"] - 2.056086) > 1e-3:
            raise StopStudy(f"BASE_BPB_PARITY measured={retained['bpb_all']:.9f}")
        if base_heldout and any(retained[k] != base_heldout[k]
                                for k in ("heldout_sha256", "heldout_sources_sha256", "documents")):
            raise StopStudy("HELDOUT_INPUT_MISMATCH")
        t2 = time.perf_counter()
        format_record = s16.format_metrics(sft, bundle, rows)
        t3 = time.perf_counter()
        motion = geometry.measure(weights) if geometry is not None else dict(ZERO_GEOMETRY)
    row = {"step": step, **metrics, **format_record, **motion, **(timers or telemetry()),
           **s16.bpb_delta(retained, base_heldout or retained),
           "teacher_forced_seconds": t1 - t0, "heldout_seconds": t2 - t1,
           "spectral_seconds": time.perf_counter() - t3}
    validate_metrics(step, row)
    if step == 0 and row["closed"] != 0:
        raise StopStudy(f"BASE_CLOSURE_PARITY measured={row['closed']}")
    return row, retained


class Arm:
    frozen_sha256 = staticmethod(s16.Arm.frozen_sha256)

    def __init__(self, plan, sft, inp, geometry, journal, device, resume, deadline,
                 checkpoints=CHECKPOINTS, target_count=TARGETS):
        self.plan, self.sft, self.inp, self.geometry = plan, sft, inp, geometry
        self.journal, self.device, self.resume, self.deadline = journal, device, resume, deadline
        self.schedule, self.target_count = checkpoints, target_count
        self.commit = journal.commit
        self.partial = resume / "checkpoints.json"
        self.checkpoints = s12.read_json(self.partial) if self.partial.exists() else []
        self.bound = False

    def enable_mlp(self, lm, dtmask):
        lm.requires_grad_(False)
        self.weights = target_weights(lm, dtmask, self.target_count)
        for p in self.weights.values():
            p.requires_grad_(True)
        return {"method": "mlp", "targets": len(self.weights)}

    def build_optimizer(self, ho, params, **kwargs):
        if self.plan.kind == "adamw":
            return ho.build_optimizer(params, **kwargs)
        with patch.object(ho, "Muon", tracked_class(ho)):
            return ho.build_optimizer(params, **kwargs)

    def bind(self, lm, dtmask, marker, marker_ids, params, opt, router, frozen, route, bias, spec):
        expected = {id(marker), *(id(weight) for weight in self.weights.values())}
        if {id(p) for p in params} != expected:
            raise RoutingError("trainable set is not exactly MLP plus marker head")
        self.lm, self.marker, self.marker_ids, self.opt = lm, marker, marker_ids, opt
        self.router, self.frozen, self.route, self.bias, self.spec = router, frozen, route, bias, spec
        self.trainable = frozenset(name for name, p in lm.named_parameters() if id(p) in expected)
        self.routing = self.routing_check()
        self.bound = True

    def routing_check(self):
        return routing(self.opt, self.weights, self.marker, self.marker_ids,
                       self.plan.kind, self.plan.lr, self.plan.muon_lr)

    def finish_checks(self):
        self.router.clear_router_bias_load(self.lm)
        frozen = self.frozen_sha256(self.lm, self.marker, self.marker_ids)
        route = self.router.router_checksum(self.lm)
        bias = self.router.router_bias_checksum(self.lm)
        checks = {"frozen_sha256": {"before": self.frozen, "after": frozen, "pass": self.frozen == frozen},
                  "router_checksum": {"before": self.route, "after": route, "pass": self.route == route},
                  "router_bias_checksum": self.router.router_bias_record(self.lm, self.bias, bias, self.spec),
                  "optimizer_routing": {"before": self.routing, "after": self.routing_check()}}
        if not all(checks[key]["pass"] for key in ("frozen_sha256", "router_checksum", "router_bias_checksum")):
            raise RoutingError("frozen parameter or router checksum changed")
        if checks["optimizer_routing"]["before"] != checks["optimizer_routing"]["after"]:
            raise RoutingError("optimizer routing changed")
        return checks

    def checkpoint_model(self, lm):
        return {name: p for name, p in lm.named_parameters() if name in self.trainable}

    def restore(self, lm, tensors):
        if tensors.keys() != self.trainable:
            raise RoutingError("resumed trainable set differs")
        _, extra = lm.load_state_dict(tensors, strict=False)
        if extra:
            raise RoutingError("unexpected resumed parameter")

    def check_deadline(self):
        if time.monotonic() >= self.deadline:
            raise StopStudy("WALL_DEADLINE")

    @staticmethod
    def check_loss(loss, step):
        if not math.isfinite(loss):
            value = "nan" if math.isnan(loss) else ("+inf" if loss > 0 else "-inf")
            raise NonFinite(step, "train_loss", value)

    def due(self, step):
        return step in self.schedule

    def evaluate(self, step, bundle, wrapper, rows, micro_tokens, opt, train_seconds):
        if any(row["step"] == step for row in self.checkpoints):
            return
        row, _ = evaluate(self.sft, step, bundle, wrapper, rows, micro_tokens, self.inp, self.device,
                          self.journal.state["base_heldout"], self.geometry, self.weights,
                          telemetry(opt, train_seconds), self.check_deadline)
        bundle.model.train()
        self.checkpoints.append(row)
        s12.write_json(self.partial, self.checkpoints)
        self.journal.update_arm(self.plan.name, self.report("RUNNING"))
        event("CHECKPOINT", arm=self.plan.name, **row)

    def report(self, status, **extra):
        return {"status": status, "plan": {**asdict(self.plan), "optimizer": self.plan.kind},
                "checkpoints": self.checkpoints, "optimizer_steps": self.opt.steps,
                "zero_grad_skipped_total": skipped_total(self.opt), **extra}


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
    return arm.report("COMPLETE", **checks, telemetry=telemetry(arm.opt, report["train_seconds"]),
                      peak_allocated_bytes=report["train_peak_memory_bytes"],
                      rows={"train": report["train_rows"], "eval": report["eval_rows"]})


def final_checkpoint(report):
    if report.get("status") != "COMPLETE":
        return None
    return next((r for r in report["checkpoints"] if r["step"] == CHECKPOINTS[-1]), None)


def select_muon(arms):
    finite = []
    for plan in PHASE1[1:]:
        row = final_checkpoint(arms.get(plan.name, {}))
        if row and all(math.isfinite(row[k]) for k in ("eval_nll", "closed", "max_slice")):
            finite.append((plan, row))
    eligible = [(p, r) for p, r in finite if r["closed"] >= 24 and r["eval_nll"] <= 5.2705]
    if eligible:
        plan, _ = min(eligible, key=lambda item: (item[1]["max_slice"], item[1]["eval_nll"], item[0].muon_lr))
        reason = "qualified_min_max_slice_then_eval_nll_then_muon_lr"
    elif finite:
        plan, _ = min(finite, key=lambda item: (item[1]["eval_nll"], -item[1]["closed"], item[0].muon_lr))
        reason = "fallback_min_eval_nll_then_max_closed_then_muon_lr"
    else:
        return {"selected_muon_lr": None, "selected_source_arm": None,
                "selected_reason": "no_finite_muon_at_step_243"}
    return {"selected_muon_lr": plan.muon_lr, "selected_source_arm": plan.name, "selected_reason": reason}


def comparisons(arms):
    metrics = ("step", "eval_nll", "closed", "rep_rate", "mean_gen_tokens",
               "delta_bpb_all", "max_slice", "slices_over_0.05")
    def fields(row):
        return {k: row[k] for k in metrics} if row else None
    matched = {
        label: {name: fields(next((row for row in report["checkpoints"] if row["eval_nll"] <= threshold), None))
                for name, report in arms.items() if name != "Base"}
        for label, threshold in THRESHOLDS.items()
    }
    equal = {str(seed): {name: fields(final_checkpoint(report))
                        for name, report in arms.items()
                        if name != "Base" and report["plan"]["seed"] == seed}
             for seed in (1234, 4242)}
    return {"matched_proficiency_first_observed_checkpoint": matched, "equal_compute_step_243_by_seed": equal}


def event(name, **fields):
    print(json.dumps({"event": name, **fields}, allow_nan=False), file=sys.__stdout__, flush=True)


class Journal:
    def __init__(self, root, commit, signature):
        self.root, self.commit = root, commit
        self.path = root / "summary.json"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.state = s12.read_json(self.path) if self.path.exists() else {
            "status": "RUNNING", "phase": "setup", "signature": signature, "started_unix": time.time(),
            "source_commit": s12.REPO_COMMIT, "trainer_sha256": s16.RUNNER_SHA,
            "hybrid_optim_sha256": OPTIMIZER_SHA, "train_eval_sha256": s16.TRAIN_PINS,
            "input_archive_sha256": s12.INPUT_ARCHIVE_SHA256,
            "checkpoints": CHECKPOINTS, "batch": BATCH, "max_new": 1536, "greedy_prompts": 32,
            "training_mbpp_rows": 0, "arms": {}, "budget_usd": CAP_USD, "wall_timeout_seconds": TIMEOUT,
            "timing_definition": "Synchronized optimizer / training loop, excluding checkpoint I/O and evaluations",
            "spectral_definition": "FP64 energy outside the two-sided Study 16 r90 complement divided by total energy",
        }
        if self.state["signature"] != signature:
            raise ValueError("Study 18 resume signature mismatch")

    def save(self, **fields):
        self.state.update(fields)
        self.state.update(comparisons(self.state["arms"]))
        s12.write_json(self.path, self.state)
        paths = sorted(p for p in self.root.iterdir() if p.name != MANIFEST)
        if any(p.name not in REPORTS or p.is_symlink() or not p.is_file() for p in paths):
            raise ValueError("aggregate-only report allowlist rejected a path")
        temp = self.root / ".manifest.tmp"
        temp.write_text("".join(f"{s12.sha256(p)}  {p.name}\n" for p in paths))
        temp.replace(self.root / MANIFEST)
        self.commit()

    def update_arm(self, name, report, **fields):
        if name not in ARM_NAMES:
            raise ValueError("unknown report arm")
        s12.write_json(self.root / f"{name}.json", report)
        self.state["arms"][name] = report
        self.save(**fields)


def audit_staged(sft, staged):
    counts = {}
    for name, split in (("a4_train.jsonl", "train"), ("dev.jsonl", "eval")):
        rows = sft.read_rows(staged / name, split)
        if not rows or any("mbpp" in row["id"].casefold() for row in rows):
            raise ValueError("pinned staged provenance gate failed")
        counts[split] = len(rows)
    return counts


def base_eval(sft, inp, adapter, staged, device, journal, deadline):
    import team5_adapter as ta

    bundle = ta.build(adapter, device=device).require_bundle()
    weights = target_weights(bundle.model, sft.dtmask)
    if "Base" not in journal.state["arms"]:
        rows = sft.read_rows(staged / "dev.jsonl", "eval")
        row, heldout = evaluate(sft, 0, bundle, sft.G5ForBench(bundle.model), rows, 2048, inp, device, None)
        report = {"status": "COMPLETE", "checkpoints": [row]}
        journal.update_arm("Base", report, base_heldout=heldout)
        event("CHECKPOINT", arm="Base", **row)
    if time.monotonic() >= deadline:
        raise StopStudy("WALL_DEADLINE")
    started = time.perf_counter()
    geometry = SpectralReference(weights)
    journal.save(base_spectral_cache={"seconds": time.perf_counter() - started,
                                     "orthogonality_max_abs": geometry.orthogonality_error,
                                     "matrix_shapes": dict(Counter("x".join(map(str, w.shape)) for w in weights.values())),
                                     "matrix_elements": sum(w.numel() for w in weights.values())})
    return geometry, [tuple(w.shape) for w in weights.values()]


def adam_reference_gate(report):
    row = final_checkpoint(report)
    if row is None:
        # A non-finite reference is a parity failure, but keep the preregistered isolation behavior.
        event("ESCALATE", reason="ADAMW_REFERENCE_NONFINITE", step=report.get("nonfinite_step"))
        return {"pass": False, "reason": "reference_nonfinite"}
    nll_error, closure_error = abs(row["eval_nll"] - REFERENCE_NLL), abs(row["closed"] - REFERENCE_CLOSED)
    passed = nll_error <= 0.01 and closure_error <= 2
    if not passed:
        event("ESCALATE", reason="ADAMW_REFERENCE_PARITY", nll_error=nll_error, closure_error=closure_error)
    return {"pass": passed, "nll_error": nll_error, "closure_error": closure_error}


def execute(mount, root, journal, started, hourly, reserve):
    device = "cuda"
    deadline = started + TIMEOUT - CLEANUP_SECONDS
    inp, adapter, staged = s16.stage_inputs(root, mount, s16.REPO, device)
    sft = load_harness(s16.REPO)
    counts = audit_staged(sft, staged)
    journal.save(phase="base", staged_rows=counts)
    geometry, shapes = base_eval(sft, inp, adapter, staged, device, journal, deadline)
    import hybrid_optim as ho

    timing = guard_benchmark(ho, device, shapes)
    journal.save(optimizer_guard_timing=timing)
    event("GUARD_PARITY", **timing)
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
        arm = Arm(plan, sft, inp, geometry, journal, device, resume, deadline)
        result = run_arm(arm, sft.parse_args(arm_args(plan, adapter, staged, resume, device)))
        result["arm_wall_seconds"] = time.monotonic() - arm_started
        parity = adam_reference_gate(result) if plan == PHASE1[0] else None
        journal.update_arm(plan.name, result, **({"adamw_reference_gate": parity} if parity else {}))
        # Drop the in-memory trainer, gradients and optimizer state before the next arm builds its model.
        del sft.study, arm
        shutil.rmtree(resume)
        journal.commit()
        if parity and not parity["pass"] and result["status"] != "NONFINITE":
            raise StopStudy("ADAMW_REFERENCE_PARITY")
        measured = [r["arm_wall_seconds"] for r in arms.values() if r["status"] == "COMPLETE"
                    and "arm_wall_seconds" in r]
        if len(measured) >= 2:
            pending = sum(arms.get(name, {}).get("status") not in {"COMPLETE", "NONFINITE"}
                          for name in ARM_NAMES if name != "Base")
            projected = ((time.monotonic() - started + pending * max(measured) + CLEANUP_SECONDS) *
                         hourly / 3600 + reserve)
            journal.save(projected_spend_usd=projected)
            if projected > CAP_USD:
                raise StopStudy(f"BUDGET_PROJECTION USD={projected:.4f}")

    run_phases(run, journal)


def run_phases(run, journal):
    arms = journal.state["arms"]
    for plan in PHASE1:
        run(plan)
    selection = select_muon(arms)
    journal.save(**selection)
    event("PHASE2_SELECTION", **selection)
    run(PHASE2_ADAM)
    if selection["selected_muon_lr"] is None:
        raise StopStudy("NO_FINITE_MUON_AT_243")
    run(Plan(PHASE2_MUON, 4242, selection["selected_muon_lr"]))
    if not journal.state.get("adamw_reference_gate", {"pass": True})["pass"]:
        raise StopStudy("ADAMW_REFERENCE_NONFINITE")


def run_study(mount, commit, started, hourly, reserve):
    journal = Journal(mount / "out", commit, fingerprint())
    if journal.state["status"] == "DONE":
        raise RuntimeError("this allocation already has a completed run")
    journal.save()
    root = Path("/tmp/study18-work")
    root.mkdir(mode=0o700, exist_ok=True)
    try:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("native CUDA BF16 required")
        torch.set_float32_matmul_precision("highest")
        with (root / "private.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
            execute(mount, root, journal, started, hourly, reserve)
        journal.save(status="DONE", phase="complete", function_elapsed_seconds=time.monotonic() - started)
    except (StopStudy, RoutingError, NonFinite) as exc:
        reason = str(exc) if isinstance(exc, StopStudy) else (
            "OPTIMIZER_ROUTING: " + str(exc) if isinstance(exc, RoutingError) else "BASE_NONFINITE")
        journal.save(status="STOPPED", stop_reason=reason, function_elapsed_seconds=time.monotonic() - started)
        event("ESCALATE", phase=journal.state["phase"], reason=reason)
    except BaseException as exc:
        frames = [[Path(f.filename).name, f.name, f.lineno] for f in traceback.extract_tb(exc.__traceback__)]
        journal.save(status="FAILED", error_type=type(exc).__name__, frames=frames,
                     function_elapsed_seconds=time.monotonic() - started)
        event("ESCALATE", phase=journal.state["phase"], reason=type(exc).__name__, frames=frames)
        raise RuntimeError("Study 18 pinned execution failed") from None
    return journal.state["status"]
