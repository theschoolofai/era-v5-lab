#!/usr/bin/env python3
"""Kill/resume all growth stages with synthetic CPU lab-model fixtures.

Uses existing lab Muon/AdamW classes under explicit TSAI grouping in the test
fixture, not a patched native trainer. Reports the native factory audit separately.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(TEAM / "tests"))
from growth_recovery_fixture import (STAGES, identity_for, model_for, optimizer_for,
                                     prepare, settings, specification, stream_for, update)
from week2.growth_checkpoint import _capture_rng, load_stage_checkpoint, save_stage_checkpoint
from week2.growth_optimizer import audit_optimizer, checked_native_optimizer, tree_sha256
from week2.team7_checkpoints import CheckpointProgress


SIGNATURE = ("model_sha256", "optimizer_sha256", "sampler_sha256", "rng_sha256", "progress", "next_batch", "identity_sha256")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def worker(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1234)
    random.seed(1234)
    np.random.seed(1234)
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.resume:
        identity = json.loads(args.identity.read_text(encoding="utf-8"))
        model, optimizer, stream = model_for(args.stage), None, stream_for()
        optimizer = optimizer_for(model, args.stage)
        expected = identity_for(args.stage, model, None)
        for key in expected:
            if key != "lineage_sha256" and identity.get(key) != expected[key]:
                raise ValueError(f"Frozen stage manifest differs at {key}")
        loaded = load_stage_checkpoint(args.directory, model, optimizer, stream, identity)
        state = loaded["progress"]
        restored_step = state["step"]
        conversion_executed = False
    else:
        model, optimizer, stream, state, lineage = prepare(args.stage)
        identity = identity_for(args.stage, model, lineage)
        write_json(args.directory / "stage-identity.json", identity)
        save_stage_checkpoint(args.directory, model, optimizer, stream, identity, state)
        restored_step, conversion_executed = None, args.stage != "dense"
    reused = 0
    while state["step"] < 8:
        update(model, optimizer, stream, state, args.stage)
        step = state["step"]
        if step in (2, 5, 8) or step == args.pause_at:
            def publication(point):
                if not args.resume and step == args.pause_at and point == args.pause_point:
                    write_json(args.directory / "paused.json", dict(step=step, point=point,
                               optimizer_audit=audit_optimizer(model, optimizer)))
                    while True:
                        time.sleep(0.2)  # The parent hard-kills this worker.
            saved = save_stage_checkpoint(args.directory, model, optimizer, stream, identity, state,
                                          publication_hook=publication)
            reused += int(saved["payload_reused"])
    result = dict(model_sha256=tree_sha256(model.state_dict()), optimizer_sha256=tree_sha256(optimizer.state_dict()),
                  sampler_sha256=tree_sha256(stream.state_dict()), rng_sha256=tree_sha256(_capture_rng()),
                  progress=state, next_batch=CheckpointProgress(stream, tree_sha256(identity), identity["run_id"]).next_batch_id(),
                  identity_sha256=tree_sha256(identity), optimizer_audit=audit_optimizer(model, optimizer),
                  resume=args.resume, restored_step=restored_step, conversion_executed=conversion_executed,
                  stage_bootstrap_executed=not args.resume, reused_payloads=reused)
    write_json(args.directory / "result.json", result)


def worker_command(stage, directory, *, resume=False, identity=None, pause_at=None, pause_point="after_manifest"):
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--stage", stage,
               "--directory", str(directory), "--pause-point", pause_point]
    if pause_at is not None:
        command += ["--pause-at", str(pause_at)]
    if resume:
        command += ["--resume", "--identity", str(identity)]
    return command


def launch(command, directory, pause=False):
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / ("resume.log" if "--resume" in command else "worker.log")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=TEAM.parents[1], env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, creationflags=flags)
        try:
            if pause:
                deadline = time.monotonic() + 90
                marker = directory / "paused.json"
                while time.monotonic() < deadline:
                    if marker.exists():
                        try:
                            paused = json.loads(marker.read_text(encoding="utf-8"))
                            break
                        except json.JSONDecodeError:
                            pass
                    if process.poll() is not None:
                        raise RuntimeError("Worker exited before pause: " + log_path.read_text(encoding="utf-8"))
                    time.sleep(0.05)
                else:
                    raise TimeoutError("Worker did not reach interruption point")
                process.kill()
                process.wait(timeout=15)
                paused["worker_returncode_after_kill"] = process.returncode
                return paused
            process.wait(timeout=120)
            if process.returncode:
                raise RuntimeError("Worker failed: " + log_path.read_text(encoding="utf-8"))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=15)
    return json.loads((directory / "result.json").read_text(encoding="utf-8"))


def compare(expected, actual):
    differences = [key for key in SIGNATURE if expected[key] != actual[key]]
    if differences:
        raise ValueError(f"Interrupted continuation differs: {differences}")
    if actual["conversion_executed"] or actual["stage_bootstrap_executed"]:
        raise ValueError("Ordinary resume reran the stage conversion")


def stage_case(stage, root):
    directory = root / stage
    baseline_dir = directory / "baseline"
    baseline = launch(worker_command(stage, baseline_dir), baseline_dir)
    frozen_identity = baseline_dir / "stage-identity.json"
    checks = []
    scenarios = [("early_committed", 2, "after_manifest"), ("stable_committed", 5, "after_manifest")]
    if stage == "upcycle":
        scenarios += [("uncommitted_payload", 3, "after_payload"), ("committed_publication", 3, "after_manifest")]
    for label, step, point in scenarios:
        trial = directory / label
        paused = launch(worker_command(stage, trial, pause_at=step, pause_point=point), trial, pause=True)
        if paused["optimizer_audit"]["nonzero_muon_buffers"] < 1:
            raise ValueError("Checkpoint interruption did not exercise real Muon momentum")
        manifest = json.loads((trial / "checkpoint.json").read_text(encoding="utf-8"))
        expected_restored = 2 if point == "after_payload" and step == 3 else step
        if manifest["step"] != expected_restored:
            raise ValueError("Manifest pointed at an uncommitted checkpoint")
        actual = launch(worker_command(stage, trial, resume=True, identity=frozen_identity, pause_at=step), trial)
        compare(baseline, actual)
        if actual["restored_step"] != expected_restored:
            raise ValueError("Resume used an unexpected checkpoint")
        if label == "uncommitted_payload" and actual["reused_payloads"] < 1:
            raise ValueError("Replay did not reuse the completed orphan payload")
        checks.append(dict(scenario=label, hard_kill=True, paused_step=step, restored_step=actual["restored_step"],
                           exact_continuation=True, nonzero_muon_buffers=paused["optimizer_audit"]["nonzero_muon_buffers"],
                           conversion_repeated=False, payload_reused=actual["reused_payloads"] > 0))
    print(json.dumps(dict(stage=stage, status="PASS", interrupted_paths=len(checks))), flush=True)
    return dict(stage=stage, status="PASS", identity_sha256=baseline["identity_sha256"],
                final_model_sha256=baseline["model_sha256"], final_optimizer_sha256=baseline["optimizer_sha256"],
                final_scored_tokens=baseline["progress"]["scored_tokens"], checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--pause-at", type=int)
    parser.add_argument("--pause-point", choices=["after_payload", "after_manifest"], default="after_manifest")
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if args.out is None or args.work_root is None:
        parser.error("--out and --work-root are required")
    started = time.perf_counter()
    root = args.work_root / f"recovery-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    torch.set_num_threads(1)
    model = model_for("dense")
    try:
        checked_native_optimizer(model, settings())
        native = dict(passes=True)
    except ValueError as error:
        native = dict(passes=False, reason=str(error))
    with ThreadPoolExecutor(max_workers=2) as executor:
        stages = list(executor.map(lambda stage: stage_case(stage, root), STAGES))
    report = dict(
        mechanics_status="PASS", native_training_ready=False,
        scope="Tiny synthetic CPU same-stage recovery; unmodified lab model/Muon/AdamW/sampler/payload writer",
        native_factory_audit=native,
        fixture_optimizer="Test-only composition of existing lab Muon for all 2D and AdamW for all 1D; does not patch native factory",
        stages=stages, interrupted_resume_paths=sum(len(stage["checks"]) for stage in stages),
        comparison="Exact model/optimizer/sampler/RNG hashes, progress/trace/LR values and next-batch identity",
        environment=dict(torch=str(torch.__version__), device="cpu", threads=1, deterministic=True),
        synthetic_updates_only=True, architecture_experiment=False,
        limitations=["Not a trained dense source or real-data BPB/quality experiment",
                     "Not native train_week2.py integration or Team 7 distributed/fenced checkpoint validation",
                     "No CUDA/cross-device/layout replay guarantee",
                     "Tiny fixture WSD uses 50% warmup and 25% decay to exercise schedule boundaries; not a training-recipe recommendation"],
        work_directory=str(root), command_argv=sys.argv, elapsed_seconds=time.perf_counter() - started,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "growth-recovery-evidence.json", report)
    print(json.dumps(dict(mechanics_status="PASS", stages=len(stages),
                          interrupted_resume_paths=report["interrupted_resume_paths"],
                          native_factory_audit=native, elapsed_seconds=report["elapsed_seconds"])), flush=True)


if __name__ == "__main__":
    main()
