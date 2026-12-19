"""Study 16 runner. Exports only explicit aggregate reports and numeric trajectories."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = Path("/opt/study16") if Path("/opt/study16").is_dir() else Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
S12_DIR = HERE.parent / "study12_dr2_pareto"
sys.path.insert(0, str(S12_DIR if S12_DIR.is_dir() else "/opt/study12"))
import modal_s12 as s12

PROFILE = ""
VOLUME = "g10-study16-sst-vol"
APP_NAME = "g10-study16-sst"
REPO = s12.REPO_DIR
CAPSTONE = Path("teams/10-post-training/capstone")
RUNNER_SHA = "70d931fa9e9844d06f630e863e20cfc6326929daf10e42e0ceac810a7ae9604b"
TRAIN_PINS = {
    "a4_train.jsonl": "c39626735fe7c25f28821a6252e65df394201396d713460f781e4685f0e9b3e5",
    "dev.jsonl": "29f69de4c467c27a80126b373c9820c6d7d40210225efe932a0406f7c7888538",
}
CONFIG = s12.read_json(HERE / "study16_config.json")
REPORTS = frozenset({"summary.json", *(f"{arm}.json" for arm in CONFIG["arms"])})
NONFINITE = "NONFINITE_SST_R90"
LEAK = "SST_LEAK_LIMIT"
RUN1_SUMMARY_SHA = "3298507a409d693c3a4953f738a072c3091f7d24dfd426bb0af5184d8148e5d8"


class StopStudy(RuntimeError):
    pass


def patch_harness(source):
    """Insert study-only hooks into the pinned native SFT loop."""
    edits = [
        (
            'bench.frozen_sha256(lm, marker_ids if marker_param is not None else None)',
            'study.frozen_sha256(lm, marker_param, marker_ids)',
        ),
        (
            '    if method == "full":\n',
            '    if method == "mlp":\n        return study.enable_mlp(lm, dtmask)\n'
            '    if method == "full":\n',
        ),
        (
            '    lm.train()\n    rng = random.Random(args.seed)',
            '    if args.method == "mlp":\n        watch_name, watch = next(iter(study.targets(lm, dtmask).items()))\n'
            '    study.bind(lm, dtmask, marker_param, params)\n'
            '    lm.train()\n    rng = random.Random(args.seed)',
        ),
        (
            '        lm.load_state_dict(st["model"], strict=True)',
            '        study.restore(lm, st["model"], st["projection_coordinates"])',
        ),
        (
            '    with block_recompute(lm, getattr(args, "grad_checkpointing", False))',
            '    if resumed is not None:\n'
            '        study.evaluate(start_step, bundle, wrapper, eval_rows, args.micro_tokens, log)\n'
            '    with block_recompute(lm, getattr(args, "grad_checkpointing", False))',
        ),
        (
            '            opt.step(sync_fn=lambda: bench.sync(device))',
            '            study.check_loss(loss)\n'
            '            snapshots = study.before_step()\n'
            '            opt.step(sync_fn=lambda: bench.sync(device))\n'
            '            study.after_step(snapshots)',
        ),
        (
            '            if save_every and step + 1 < args.steps and (capped or (step + 1) % save_every == 0):',
            '            if study.due(step + 1):',
        ),
        (
            '                    torch.save({"key": run_key, "model": lm.state_dict(), "opt": opt.state_dict(),',
            '                    torch.save({"key": run_key, "model": study.checkpoint_model(lm), "opt": opt.state_dict(),\n'
            '                                "projection_coordinates": study.projector.checkpoint(),',
        ),
        (
            '                    os.replace(tmp, ckpt)\n            if capped:',
            '                    os.replace(tmp, ckpt)\n'
            '                study.commit()\n'
            '                study.evaluate(step + 1, bundle, wrapper, eval_rows, args.micro_tokens, log)\n'
            '            if capped:',
        ),
        (
            '    if args.method == "dt":\n        method_info["deletion_final"]',
            '    report["log"] = log\n'
            '    return report\n\n'
            '    if args.method == "dt":\n        method_info["deletion_final"]',
        ),
        (
            'choices=("full", "lora", "dt", "markers"), required=True',
            'choices=("full", "lora", "dt", "markers", "mlp"), required=True',
        ),
    ]
    for old, new in edits:
        occurrences = 2 if old.startswith("bench.frozen_sha256") else 1
        if source.count(old) != occurrences:
            raise ValueError("pinned trainer patch anchor mismatch")
        source = source.replace(old, new, occurrences)
    # Drop the pinned export tail from the study variant. Its trainer helpers stay intact.
    trim_start = source.index('\n    if args.method == "dt":\n        method_info["deletion_final"]')
    trim_end = source.index('\n\nclass _SftLoaderState:', trim_start)
    return source[:trim_start] + source[trim_end:]


def load_harness(capstone):
    sft_path = capstone / "sft_g5.py"
    if s12.sha256(sft_path) != RUNNER_SHA:
        raise ValueError("pinned sft_g5.py hash mismatch")
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location("study16_sft", sft_path))
    exec(compile(patch_harness(sft_path.read_text()), str(sft_path), "exec"), vars(mod))
    return mod


def validate_report_files(paths):
    paths = list(paths)
    names = {p.name for p in paths}
    if "summary.json" not in names or not names <= REPORTS:
        raise ValueError("report allowlist rejected a file")
    if any(p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 for p in paths):
        raise ValueError("report path is not a standalone regular file")
    return sorted(paths)


def publish_hashes(directory):
    manifest = directory / "SHA256SUMS"
    paths = validate_report_files(p for p in directory.iterdir() if p != manifest)
    pending = manifest.with_suffix(".tmp")
    pending.write_text("".join(f"{s12.sha256(p)}  {p.name}\n" for p in paths))
    pending.replace(manifest)


def fingerprint():
    files = [HERE / name for name in ("modal_s16.py", "sst_projector.py", "test_modal_s16.py", "study16_config.json")]
    return hashlib.sha256("".join(s12.sha256(p) for p in files).encode()).hexdigest()


class Journal:
    def __init__(self, root, commit, signature):
        self.root, self.commit = root, commit
        self.path = root / "summary.json"
        root.mkdir(parents=True, exist_ok=True)
        self.state = s12.read_json(self.path) if self.path.exists() else {
            "signature": signature, "started_unix": time.time(), "status": "RUNNING",
            "source_commit": s12.REPO_COMMIT, "config": CONFIG, "arms": {},
        }
        if self.state["signature"] != signature:
            raise ValueError("Study 16 resume signature mismatch")

    def save(self, **fields):
        self.state.update(fields)
        s12.write_json(self.path, self.state)
        publish_hashes(self.root)
        self.commit()

    def inherit_run1(self, path):
        if s12.sha256(path) != RUN1_SUMMARY_SHA:
            raise ValueError("Run 1 summary checksum mismatch")
        prior = s12.read_json(path)
        if "Base" not in self.state["arms"]:
            self.state["arms"].update(prior["arms"])
            self.save(base_heldout=prior["base_heldout"], checkpoints=prior["checkpoints"],
                      gpu_decode_parity=prior["gpu_decode_parity"],
                      run1_summary_sha256=RUN1_SUMMARY_SHA)

    def complete(self, arm, report):
        s12.write_json(self.root / f"{arm}.json", report)
        self.state["arms"][arm] = report["checkpoints"][-1]
        self.save()

    def pending(self, arms):
        return [arm for arm in arms if arm not in self.state["arms"]]


def stage_inputs(root, mount, repo, device):
    inp, work = root / "inputs", root / "work"
    inp.mkdir(mode=0o700)
    work.mkdir(mode=0o700)
    archive = mount / "inputs/dr2_inputs.tar.gz"
    if s12.sha256(archive) != s12.INPUT_ARCHIVE_SHA256:
        raise ValueError("input archive SHA-256 mismatch")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(inp, filter="data")
    checkpoint = mount / "t5_out"
    s12.verify_inputs(repo, inp, checkpoint)
    if s12.read_json(checkpoint / "summary.json")["steps"] != 1221:
        raise ValueError("wrong checkpoint step")
    capstone = repo / CAPSTONE
    env = {**os.environ, "PYTHONPATH": str(repo / "teams/07-infrastructure")}

    def command(script, *args):
        result = subprocess.run([sys.executable, str(capstone / script), *map(str, args)],
                                env=env, capture_output=True, text=True, timeout=240)
        if result.returncode:
            print(result.stderr, file=sys.stderr)
            raise RuntimeError(f"pinned setup failed in {script}")
        return result.stdout.strip()

    table = repo / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
    g5 = command("g5_source_resolver.py", "--g5-root", repo, "--manifest", checkpoint / "manifest.json", "--work", work)
    tokenizer = inp / "artifacts/tokenizer_p1536.json"
    probe, adapter, staged = work / "probe.json", work / "adapter.yaml", work / "sft_inputs"
    command("make_probe_file.py", "--g5-root", g5, "--run", checkpoint, "--tokenizer", tokenizer,
            "--byte-table", table, "--device", device, "--out", probe)
    command("make_adapter_config.py", "--g5-root", g5, "--run-folder", checkpoint,
            "--tokenizer", tokenizer, "--byte-table", table, "--origin", "g5_delivery",
            "--probe-file", probe, "--out", adapter)
    packs = [inp / f"packs/shard-{i:05d}/pack.firewalled.jsonl" for i in range(4)]
    command("sft_slice_v1.py", "--packs", *packs, "--tokenizer", tokenizer, "--byte-table", table,
            "--out", staged)
    for name, expected in TRAIN_PINS.items():
        if s12.sha256(staged / name) != expected:
            raise ValueError(f"Study 14 pin mismatch: {name}")
    return inp, adapter, staged


def ids_for_probe(rows, limit):
    return [r["input_ids"][:r["prompt_len"]] for r in sorted(rows, key=lambda row: row["id"])[:limit]]


def greedy_many(bundle, prompts, max_new):
    """Use Team 10's batched KV decoder with a separate context cap for every row."""
    import g5_decode
    import torch

    model = bundle.model
    g5_decode.check_supported(model)
    device = bundle.device
    limit = bundle.spec["block_size"]
    width = max(map(len, prompts))
    budgets = [min(max_new, limit - len(p)) for p in prompts]
    steps = max(budgets)
    if min(budgets) <= 0:
        raise ValueError("greedy probe prompt has no decode room")
    pad = bundle.special["pad_id"]
    stops = torch.tensor(bundle.special["stop_ids"], device=device)
    lengths = torch.tensor(list(map(len, prompts)), device=device)
    caps = torch.tensor(budgets, device=device)
    offsets = width - lengths
    slots = torch.arange(width + steps, device=device)
    # Terminal rows remain in the batch and cannot affect the remaining rows.
    key_ok = (slots[None] >= offsets[:, None]) & (slots[None] < width + caps[:, None])
    tokens = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=device)
    position = (slots[:width][None] - offsets[:, None]).clamp_min(0)
    caches = [{"size": width + steps} for _ in model.blocks]
    with torch.no_grad():
        hidden = g5_decode.forward_rows(model, tokens, caches, 0, position, key_ok)[:, -1]
        alive = torch.ones(len(prompts), dtype=torch.bool, device=device)
        output = torch.full((len(prompts), steps), pad, dtype=torch.long, device=device)
        emitted = torch.zeros_like(output, dtype=torch.bool)
        for step in range(steps):
            nxt = model.head(hidden).float().argmax(dim=-1)
            emitted[:, step] = alive
            output[:, step] = nxt
            alive = alive & ~torch.isin(nxt, stops) & (step + 1 < caps)
            if step + 1 == steps or ((step + 1) % 16 == 0 and not bool(alive.any())):
                break
            nxt = torch.where(alive, nxt, pad)
            positions = (lengths + step).clamp_max(limit - 1)
            hidden = g5_decode.forward_rows(model, nxt[:, None], caches, width + step,
                                            positions[:, None], key_ok)[:, -1]
    ids, masks = output.cpu().tolist(), emitted.cpu().tolist()
    return [row[:sum(mask)] for row, mask in zip(ids, masks, strict=True)]


def check_decode_parity(bundle, prompts, limit):
    bundle.kv_cache = True
    started = time.perf_counter()
    serial = []
    for prompt in prompts:
        n = min(limit, bundle.spec["block_size"] - len(prompt))
        sampled, mask, _ = bundle.sample(prompt, 1, n, 0.0, None)
        serial.append(sampled[0, len(prompt):][mask[0]].tolist())
    serial_s = time.perf_counter() - started
    started = time.perf_counter()
    batched = greedy_many(bundle, prompts, limit)
    batched_s = time.perf_counter() - started
    if serial != batched:
        exact = sum(a == b for a, b in zip(serial, batched, strict=True))
        raise ValueError(f"greedy token parity failed for {len(prompts) - exact}/{len(prompts)} probes")
    return {"prompts": len(prompts), "token_limit": limit, "tokens": sum(map(len, serial)),
            "serial_seconds": serial_s, "batched_seconds": batched_s}


def format_metrics(sft, bundle, rows):
    prompts = ids_for_probe(rows, CONFIG["greedy_prompts"])
    started = time.perf_counter()
    results = greedy_many(bundle, prompts, CONFIG["max_new"])
    recs = [sft.judge(bundle, prompt, ids) for prompt, ids in zip(prompts, results, strict=True)]
    if len(recs) != CONFIG["greedy_prompts"]:
        raise ValueError("greedy coverage mismatch")
    return {
        "closed": sum(r["closed_im_end"] for r in recs), "generation_prompts": len(recs),
        "rep_rate": sum(r["rep_loop"] for r in recs) / len(recs),
        "mean_gen_tokens": sum(r["gen_tokens"] for r in recs) / len(recs),
        "valid": sum(r["valid"] for r in recs),
        "greedy_seconds": time.perf_counter() - started,
    }


def forgetting(inp, bundle, device):
    from forget_bpb_kept import heldout_bpb

    result = heldout_bpb(bundle, inp / "heldout/heldout_v1.jsonl",
                         inp / "heldout/heldout_v1_sources.jsonl", device, True)
    if result["documents"] != 1059 or result["slices"].keys() != s12.SLICES:
        raise ValueError("heldout_v1 coverage mismatch")
    return result


def bpb_delta(current, base):
    changes = {key: current["slices"][key] - base["slices"][key] for key in sorted(s12.SLICES)}
    return {"bpb_all": current["bpb_all"], "delta_bpb_all": current["bpb_all"] - base["bpb_all"],
            "delta_bpb_by_slice": changes, "max_slice": max(changes.values()),
            "slices_over_0.05": sum(value > 0.05 for value in changes.values())}


class Arm:
    def __init__(self, name, plan, sft, inp, resume, journal, device, deadline):
        self.name, self.plan, self.sft = name, plan, sft
        self.inp, self.resume, self.journal = inp, resume, journal
        self.device, self.deadline = device, deadline
        self.commit = journal.commit
        self.partial = resume / "checkpoints.json"
        self.checkpoints = s12.read_json(self.partial) if self.partial.exists() else []

    def targets(self, lm, dtmask):
        import torch

        layers = {name: module for name, module in lm.named_modules()
                  if dtmask.target_match(name, dtmask.TARGET_SETS["g5_mlp"])}
        if len(layers) != CONFIG["target_matrices"] or any(
                not isinstance(layer, (torch.nn.Linear, dtmask.MaskedLinear)) for layer in layers.values()):
            raise ValueError("pinned MLP inventory changed")
        return {name: layer.base_weight if isinstance(layer, dtmask.MaskedLinear) else layer.weight
                for name, layer in layers.items()}

    def enable_mlp(self, lm, dtmask):
        for param in lm.parameters():
            param.requires_grad_(False)
        targets = self.targets(lm, dtmask)
        for weight in targets.values():
            weight.requires_grad_(True)
        return {"method": self.name, "targets": len(targets)}

    @staticmethod
    def frozen_sha256(lm, marker, marker_ids):
        import torch

        digest = hashlib.sha256()
        for name, parameter in sorted(lm.named_parameters()):
            tensor = parameter.detach()
            if parameter is marker:
                keep = torch.ones(tensor.shape[0], dtype=torch.bool, device=tensor.device)
                keep[marker_ids] = False
                tensor = tensor[keep]
            elif parameter.requires_grad:
                continue
            digest.update(name.encode())
            digest.update(tensor.cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        for name, tensor in sorted(lm.named_buffers()):
            digest.update(b"buffer:" + name.encode())
            digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def bind(self, lm, dtmask, marker, params):
        from sst_projector import Projector

        self.weights = self.targets(lm, dtmask)
        self.dt_layers = dict(dtmask.masked_layers(lm))
        expected = {id(marker), *(id(layer.gate) for layer in self.dt_layers.values())}
        if not self.dt_layers:
            expected.update(map(id, self.weights.values()))
        if marker is None or {id(p) for p in params} != expected:
            raise ValueError("arm changed the frozen-parameter set")
        self.trainable = frozenset(name for name, p in lm.named_parameters() if id(p) in expected)
        seed = CONFIG["random_seed"] if self.plan.get("random") else None
        self.projector = Projector(list(self.weights.items()), self.plan.get("fraction"), seed,
                                   CONFIG["spectral_fraction"])
        self.basis_orthogonality_error = self.projector.orthogonality_error()
        if not self.basis_orthogonality_error < 1e-14:
            if hasattr(self, "journal"):
                self.journal.save(failure={"arm": self.name, "basis_orthogonality_max_abs":
                                           self.basis_orthogonality_error})
            raise ValueError("basis orthogonality exceeds FP64 tolerance")

    def before_step(self):
        if self.projector.enabled:
            return self.projector.snapshot(self.weights)
        return None

    def after_step(self, snapshots):
        if snapshots is not None:
            self.projector.writeback(self.weights, snapshots)

    def checkpoint_model(self, lm):
        return {name: p for name, p in lm.named_parameters() if name in self.trainable}

    def restore(self, lm, tensors, projection_coordinates):
        if tensors.keys() != self.trainable:
            raise ValueError("resumed trainable set differs")
        _, extra = lm.load_state_dict(tensors, strict=False)
        if extra:
            raise ValueError("unexpected checkpoint keys")
        self.projector.restore(self.weights, projection_coordinates)

    def check_loss(self, loss):
        if time.time() >= self.deadline:
            raise StopStudy("WALL_DEADLINE")
        if not math.isfinite(loss):
            raise StopStudy(NONFINITE if self.name == "SST_r90" else "NONFINITE_LOSS")

    def due(self, step):
        return step in CONFIG["checkpoints"]

    def evaluate(self, step, bundle, wrapper, rows, micro_tokens, log):
        if any(row["step"] == step for row in self.checkpoints):
            return
        import torch

        started = time.perf_counter()
        with torch.no_grad():
            bundle.model.eval()
            if self.dt_layers:
                weights = {name: layer.weight for name, layer in self.dt_layers.items()}
            else:
                weights = self.weights
            motion = self.projector.metrics(weights)
            if self.projector.enabled and motion["leak"] > CONFIG["leak_stop"]:
                self.journal.save(failure={"arm": self.name, "step": step, **motion})
                raise StopStudy(LEAK)
            eval_record = self.sft.eval_loss(wrapper, rows, self.device, micro_tokens)
            heldout = forgetting(self.inp, bundle, self.device)
            row = {"step": step, **motion, "eval_nll": eval_record["nll_per_target"],
                   **bpb_delta(heldout, self.journal.state["base_heldout"]),
                   "heldout_seconds": time.perf_counter() - started}
            if not math.isfinite(row["eval_nll"]):
                raise StopStudy(NONFINITE if self.name == "SST_r90" else "NONFINITE_EVAL")
            row.update(format_metrics(self.sft, bundle, rows))
            bundle.model.train()
        self.checkpoints.append(row)
        s12.write_json(self.partial, self.checkpoints)
        self.journal.save(progress={"arm": self.name, "step": step, **motion},
                          latest_checkpoint={"arm": self.name, **row},
                          partial_trajectory={"arm": self.name, "steps": numeric_trajectory(log)},
                          checkpoints={**self.journal.state.get("checkpoints", {}), self.name: self.checkpoints})
        # This contains numerical metrics only.
        print(json.dumps({"checkpoint": self.name, **row}), file=sys.__stdout__, flush=True)


def numeric_trajectory(log):
    return [{key: point[key] for key in ("step", "loss", "targets", "lr", "grad_norm")} for point in log]


def arm_args(plan, adapter, staged, resume, device):
    args = [
        "--adapter-config", str(adapter), "--train", str(staged / "a4_train.jsonl"),
        "--eval", str(staged / "dev.jsonl"), "--method", plan["method"], "--lr", str(plan["lr"]),
        "--marker-rows", "--marker-lr", str(CONFIG["marker_lr"]), "--wd", "0",
        "--steps", str(CONFIG["steps"]), "--batch", str(CONFIG["batch"]),
        "--seed", str(CONFIG["seed"]), "--device", device, "--save-every", str(CONFIG["steps"]),
        "--no-before", "--out", str(resume),
    ]
    if plan["method"] == "dt":
        args += ["--dt-targets", "g5_mlp", "--dt-unseen", "keep", *s12.DT]
    return args


def execute_study(mount, root, journal):
    import torch

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("native BF16 required")
    torch.set_float32_matmul_precision("highest")
    # The training resume key includes the adapter and train paths. Keep those stable across containers.
    repo = REPO
    sys.path.insert(0, str(repo / "teams/07-infrastructure"))
    inp, adapter, staged = stage_inputs(root, mount, repo, "cuda")
    sft = load_harness(repo / CAPSTONE)
    deadline = journal.state["started_unix"] + CONFIG["max_seconds"] - CONFIG["cleanup_seconds"]
    for name in journal.pending(CONFIG["run2_arms"]):
        if time.time() >= deadline:
            raise StopStudy("WALL_DEADLINE")
        private = mount / "_resume" / name
        private.mkdir(parents=True, exist_ok=True, mode=0o700)
        journal.save(phase=name)
        print(f"BEGIN {name}", file=sys.__stdout__, flush=True)
        sft.study = Arm(name, CONFIG["arms"][name], sft, inp, private, journal, "cuda", deadline)
        report = sft.run(sft.parse_args(arm_args(CONFIG["arms"][name], adapter, staged, private, "cuda")))
        for check in ("router_weights", "router_bias_unchanged", "frozen_weights_unchanged"):
            if not report[check]["pass"]:
                raise ValueError(f"frozen contract failed: {check}")
        if [row["step"] for row in sft.study.checkpoints] != CONFIG["checkpoints"]:
            raise ValueError("checkpoint coverage mismatch")
        journal.complete(name, {
            "checkpoints": sft.study.checkpoints,
            "basis_orthogonality_max_abs": sft.study.basis_orthogonality_error,
            "trajectory": numeric_trajectory(report["log"]),
            "frozen_parameter_checks": {k: report[k]["pass"] for k in
                                        ("router_weights", "router_bias_unchanged", "frozen_weights_unchanged")},
            "optimizer_steps": report["optimizer"]["optim_steps"],
            "train_loop_seconds_including_checkpoints": report["train_seconds"],
            "train_peak_memory_bytes": report["train_peak_memory_bytes"],
        })
        shutil.rmtree(private)
        journal.commit()
        print(f"COMMITTED {name}", file=sys.__stdout__, flush=True)


def run_gpu():
    mount = Path("/vol")
    journal = Journal(mount / "out", vol.commit, fingerprint())
    if journal.state["status"] == "DONE":
        return "DONE"
    journal.save(status="RUNNING")
    root = Path("/tmp/study16-work")
    root.mkdir(mode=0o700)
    try:
        journal.inherit_run1(mount / "prior/summary.json")
        with (root / "private.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
            execute_study(mount, root, journal)
        journal.save(status="DONE", phase="complete",
                     optional_code_probe="omitted to prioritize preregistered matched arms and checkpoints")
    except StopStudy as exc:
        journal.save(status="STOPPED", error=str(exc))
        print(f"STUDY16_STOP {exc}", flush=True)
    except BaseException as exc:
        import traceback

        frames = [[Path(frame.filename).name, frame.name, frame.lineno]
                  for frame in traceback.extract_tb(exc.__traceback__)]
        journal.save(status="FAILED", error=type(exc).__name__, frames=frames)
        # Exception message and traceback may contain private paths or rows.
        print(f"STUDY16_FAILED {journal.state.get('phase', 'base')} {type(exc).__name__}", flush=True)
        raise RuntimeError("Study 16 failed in pinned execution") from None
    finally:
        publish_hashes(journal.root)
        vol.commit()
    return journal.state["status"]


def run_cpu():
    with tempfile.TemporaryDirectory(prefix="s16-cpu-") as folder:
        root = Path(folder)
        env = {**os.environ, "STUDY16_TEST_ONLY": "1", "STUDY16_PINNED_REPO": str(REPO)}
        subprocess.run([sys.executable, "-m", "unittest", "-v", "test_modal_s16"],
                       cwd=HERE, env=env, check=True)
        with (root / "private.log").open("w") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                mount = Path("/vol")
                Journal(root / "preflight", lambda: None, fingerprint()).inherit_run1(mount / "prior/summary.json")
                inp, adapter, staged = stage_inputs(root, mount, REPO, "cpu")
                sft = load_harness(REPO / CAPSTONE)
                import team5_adapter as ta

                bundle = ta.build(adapter, device="cpu").require_bundle()
                bundle.model.eval()
                rows = sft.read_rows(staged / "dev.jsonl", "eval")
                args = sft.parse_args(arm_args(CONFIG["arms"]["DT_B1_ref"], adapter, staged, root, "cpu"))
                arm = Arm.__new__(Arm)
                targets = arm.targets(bundle.model, sft.dtmask)
                para = check_decode_parity(bundle, ids_for_probe(rows, 4), 24)
                count = len(targets)
                if not args.marker_rows or args.steps != s12.STEPS or args.batch != s12.BATCH:
                    raise ValueError("Study 13 training schedule mismatch")
            except BaseException as exc:
                import traceback

                frames = [[Path(f.filename).name, f.name, f.lineno] for f in traceback.extract_tb(exc.__traceback__)]
                print("CPU_PREFLIGHT_FAILURE", type(exc).__name__, frames, file=sys.__stdout__, flush=True)
                raise RuntimeError("pinned CPU preflight failed") from None
        print(json.dumps({"cpu_preflight": "PASS", "pins": 17, "mlp_matrices": count,
                          "decode_parity": para, "signature": fingerprint()}), flush=True)


if os.environ.get("STUDY16_TEST_ONLY") != "1":
    import modal

    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOLUME, create_if_missing=False)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "ca-certificates")
        .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
        .pip_install("tokenizers", "safetensors", "pyyaml", "numpy", "jinja2")
        .run_commands(
            f"git clone --quiet https://github.com/theschoolofai/era-v5-lab.git {REPO}",
            f"git -C {REPO} checkout --quiet {s12.REPO_COMMIT}",
        )
        .env({"PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4"})
        .add_local_file(S12_DIR / "modal_s12.py", "/opt/study12/modal_s12.py", copy=True)

    )
    for filename in ("modal_s16.py", "sst_projector.py", "test_modal_s16.py", "study16_config.json"):
        image = image.add_local_file(HERE / filename, f"/opt/study16/{filename}", copy=True)
    image = image.add_local_file(S12_DIR / "rl_job_blocksize.patch", "/opt/study12/rl_job_blocksize.patch", copy=True)
    # Mount the immutable input volume for CPU preflight with no writes.
    cpu_preflight = app.function(image=image, cpu=4, memory=16384, timeout=360,
                                 block_network=True, volumes={"/vol": vol})(run_cpu)
    gpu_job = app.function(image=image, gpu="cloud-gpu", cpu=8, memory=32768, max_containers=1,
                           timeout=CONFIG["max_seconds"], retries=0, block_network=True,
                           volumes={"/vol": vol})(run_gpu)

    @app.local_entrypoint()
    def main():
        if os.environ.get("MODAL_PROFILE") != PROFILE:
            raise RuntimeError("select the preregistered profile explicitly")
        print(gpu_job.remote())

    @app.local_entrypoint()
    def validate_cpu():
        if os.environ.get("MODAL_PROFILE") != PROFILE:
            raise RuntimeError("select the preregistered profile explicitly")
        cpu_preflight.remote()
