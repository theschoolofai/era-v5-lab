"""Study 12, six matched SFT arms and one SFT-to-RL canary on one cloud GPU."""

from __future__ import annotations

import hashlib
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

APP_NAME = "g10-study12-dr2-pareto-gpu-20261202"
VOL_NAME = "g10-study12-dr2-pareto-vol"
REPO_COMMIT = "724dbd8d862091c0874e9c4d68a8a149b83fe85c"
REPO_DIR = Path("/opt/era-v5-lab")
PATCH = Path("/opt/study12/rl_job_blocksize.patch")
INPUT_ARCHIVE_SHA256 = "514f931f233ed08c5cf80cc69bdffa0c51d0685a0a343c90ca571df6c965f2f8"
STEPS, BATCH, SEED = 243, 16, 1234
STOP_SECONDS = 5400
STAGE2_RESERVE_SECONDS = 900
FALLBACK = "A2_dt_lr10x"
EXEC_ORDER = ("A5_lora_lowlr", "A6_full_lowlr", "A2_dt_lr10x", "A3_dt_mlp", "A1_markers", "A4_dt_official")
SLICES = frozenset("as bn code en gu hi kn math ml mr or pa sci ta te".split())

DT = ("--dt-alpha-start", "100", "--dt-alpha-end", "1000", "--dt-eta", "0.00048828125",
      "--dt-lambda", "1e-5", "--dt-prior-strength", "3.0", "--dt-calib-rows", "64")
MARKERS = ("--marker-rows", "--marker-lr", "1e-2", "--wd", "0")
ARMS = {
    "A1_markers": ("--method", "markers", *MARKERS),
    "A2_dt_lr10x": ("--method", "dt", "--dt-targets", "g5_gate", "--lr", "5e-3",
                   "--dt-unseen", "keep", *MARKERS, *DT),
    "A3_dt_mlp": ("--method", "dt", "--dt-targets", "g5_mlp", "--lr", "2e-3",
                  "--dt-unseen", "keep", *MARKERS, *DT),
    "A4_dt_official": ("--method", "dt", "--dt-targets", "g5_gate", "--lr", "5e-4",
                       "--dt-unseen", "official", *MARKERS, *DT),
    "A5_lora_lowlr": ("--method", "lora", "--lr", "3e-4", "--marker-rows", "--marker-lr", "1e-3",
                     "--lora-r", "16", "--lora-alpha", "32", "--wd", "0"),
    "A6_full_lowlr": ("--method", "full", "--lr", "3e-5"),
}

# Explicitly enumerated aggregate outputs. Unknown files, including raw rows with arbitrary names, stay on /tmp.
ARCHIVE_REPORTS = frozenset({
    "arm_result.json", "sft/sft_report.json", "forget/forget_base.json",
    *(f"forget/forget_{arm}.json" for arm in ARMS),
    "stage2_result.json", "job/pool.json", "job/plan.json", "job/screen_survey.json",
    "job/rl/logprob_gate.json", "job/rl/evals.jsonl", "job/rl/metrics.jsonl",
    "job/rl/summary.json",
})
PRIVATE_DIRS = {"inputs", "_inputs", "packs", "training", "raw", "heldout", "rl_state", "_work"}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _archive_dir(root: Path, dest: Path) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".tmp")
    with tarfile.open(pending, "w:gz", dereference=False) as tf:
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(root)
            parts = set(part.lower() for part in rel.parts)
            if (parts & PRIVATE_DIRS or "generations.jsonl" in parts
                    or path.suffix.lower() in {".pt", ".safetensors", ".bin", ".npz"}):
                continue
            if rel.as_posix() not in ARCHIVE_REPORTS or not path.is_file():
                continue
            if path.is_symlink() or path.stat().st_nlink != 1 or path.resolve() != root.resolve() / rel:
                continue
            tf.add(path, arcname=rel.as_posix(), recursive=False)
    pending.replace(dest)
    return {"bytes": dest.stat().st_size, "sha256": sha256(dest)}


def pareto_eligible(metrics: dict) -> bool:
    return (metrics["closed"] >= 24 and metrics["mean_gen_tokens"] >= 100 and metrics["rep_loop_rate"] <= 0.25
            and metrics["delta_bpb_all"] <= 0.05 and metrics["slices_over_0.05"] <= 1)


def select_winner(metrics: dict[str, dict]) -> str:
    """Rule S12-1. Eligible arms minimize their worst slice delta, with preregistered order breaking ties."""
    eligible = [name for name in ARMS if name in metrics and pareto_eligible(metrics[name])]
    return min(eligible, key=lambda name: metrics[name]["max_slice_delta_bpb"]) if eligible else FALLBACK


def arm_args(arm: str, adapter: Path, staged: Path, out: Path) -> list[str]:
    return [
        "--adapter-config", str(adapter), "--train", str(staged / "a4_train.jsonl"),
        "--eval", str(staged / "dev.jsonl"), *ARMS[arm], "--steps", str(STEPS),
        "--batch", str(BATCH), "--seed", str(SEED), "--device", "cuda",
        "--max-train-seconds", "1200", "--save-every", str(STEPS - 1),
        "--gen-limit", "32", "--gen-max-new", "1536",
        "--gen-seconds", "0", "--no-before", "--keep-weights-dir", str(out / "kept"),
        "--keep-run-id", arm, "--out", str(out / "sft"),
    ]


def stage2_args(g5: Path, checkpoint: Path, inp: Path, table: Path, probe: Path,
                winner: Path, out: Path, deadline_minutes: float) -> list[str]:
    weights = winner / "model.safetensors"
    mask = winner / "dt_keep_masks.bin"
    args = [
        "--g5-root", str(g5), "--run-folder", str(checkpoint),
        "--tokenizer", str(inp / "artifacts/tokenizer_p1536.json"), "--byte-table", str(table),
        "--probe-file", str(probe), "--origin", "g5_delivery",
        "--expected-head-mode", "kas_v2", "--expected-bias-gamma", "0.001",
        "--rl-tasks", str(inp / "pool/out/v1/cc.jsonl"),
        "--train-pool", str(inp / "pool/pool/rl-code-v1-train.pool.jsonl"),
        "--heldout-pool", str(inp / "pool/pool/rl-code-v1-heldout.pool.jsonl"),
        "--sft-arm", "none", "--start-weights", str(weights), "--sampler", "g5_batch",
        "--sampler-max-rows", "128", "--micro-rows", "1", "--update-mode", "auto", "--time-sync",
        "--updates", "3", "--state-every", "1", "--screen-n", "64", "--min-mixed", "4",
        "--prompts-per-step", "16", "--k", "8", "--max-new", "1536", "--heldout-n", "64",
        "--eval-k", "4", "--lr", "1e-5", "--seed", str(SEED), "--deadline-minutes",
        str(deadline_minutes), "--device", "cuda", "--out", str(out),
    ]
    if mask.is_file():
        files = (weights, mask, winner / "dt_keep_masks.bin.json")
        (winner / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files), encoding="utf-8")
        args.extend(("--keep-mask", str(mask)))
    return args


def _arm_metrics(arm: str, out: Path) -> dict:
    sft = read_json(out / "sft/sft_report.json")
    gen = sft["after"]["generation"]
    if sft.get("stopped_early") or len(sft["log"]) != STEPS or gen["prompts"] != 32:
        raise ValueError("arm did not finish all training steps and 32 greedy probes")
    if not sft["router_bias_unchanged"]["pass"] or not sft["router_weights"]["pass"]:
        raise ValueError("router weights or bias gate failed")
    forget = []
    for name in ("base", arm):
        record = read_json(out / "forget" / f"forget_{name}.json")
        report = record["forgetting"]
        if record["compute_dtype"] != "bfloat16" or report["documents"] != 1059 or report["slices"].keys() != SLICES:
            raise ValueError("forgetting coverage or dtype differs from the preregistration")
        forget.append(report)
    base, trained = forget
    if (base["heldout_sha256"], base["heldout_sources_sha256"]) != (
            trained["heldout_sha256"], trained["heldout_sources_sha256"]):
        raise ValueError("forgetting inputs differ")
    deltas = {slice_: trained["slices"][slice_] - base["slices"][slice_] for slice_ in sorted(SLICES)}
    delta = trained["bpb_all"] - base["bpb_all"]
    if not all(math.isfinite(x) for x in (*deltas.values(), delta, gen["mean_gen_tokens"], gen["rep_loop_rate"])):
        raise ValueError("arm has non-finite decision metrics")
    return {"steps": STEPS, "closed": round(gen["closed_im_end"] * 32), "generation_prompts": 32,
            "mean_gen_tokens": gen["mean_gen_tokens"], "rep_loop_rate": gen["rep_loop_rate"],
            "base_bpb_all": base["bpb_all"], "bpb_all": trained["bpb_all"], "delta_bpb_all": delta,
            "delta_bpb_by_slice": deltas, "slices_over_0.05": sum(d > 0.05 for d in deltas.values()),
            "max_slice_delta_bpb": max(deltas.values())}


def verify_inputs(repo: Path, inp: Path, t5_out: Path) -> None:
    pins = {
        inp / "heldout/heldout_v1.jsonl": "21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb",
        inp / "heldout/heldout_v1_sources.jsonl": "95585a25bdccb077130432d49b6427c5ff5f756d5b43b9c7033803326f65e0d6",
        inp / "artifacts/tokenizer_p1536.json": "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b",
        repo / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz": "e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0",
        inp / "pool/out/v1/cc.jsonl": "91ee99512f0411aea2de4ca5eaf10b87b2d8f785ca73747bf8deb45dd6ea9be0",
        inp / "pool/pool/rl-code-v1-train.pool.jsonl": "cd1aa76ef1216f6fc6fdcf63fc0b69c98fa6a5d58a510f28be9050fecbedcce1",
        inp / "pool/pool/rl-code-v1-heldout.pool.jsonl": "935857bb0246172aa0439445dd54ef9bbbe282ad2b5ea87ddd100429c9e31ae5",
        inp / "packs/shard-00000/pack.firewalled.jsonl": "227d97e37ede3b203b8f07a4d5e247c83ab1f1f202b1376ba755d435f2a25c06",
        inp / "packs/shard-00001/pack.firewalled.jsonl": "8a5c19ac8c6793ee701c983ff76a93b14d75073267d6ce8269d2ffe398aa312f",
        inp / "packs/shard-00002/pack.firewalled.jsonl": "0143f11095ac75a103f2c5d752baf758dcdcee7f275eaecc6e845dca086b698b",
        inp / "packs/shard-00003/pack.firewalled.jsonl": "c2b530f12a166cc28f35e45ddb30c36c3bf14f56d35f413ab02850dd5f738e2c",
        t5_out / "checkpoint.pt": "03378a4e11c21182e474cae5332f744dd6b7acf7ba2615f1f8e4ce8c455f93ac",
        t5_out / "manifest.json": "b9a9baa4b648add6bfdb1b294e52004abd2dd5f3fae8bd3247b66df9cd964124",
        t5_out / "summary.json": "be354857da34af3566e2080b007a65cbddce7e01b692e610bf332ab4aeae08a0",
    }
    for path, want in pins.items():
        if sha256(path) != want:
            raise ValueError(f"pinned input SHA-256 mismatch at {path.name}")
    print("ALL 14 PINNED SHA-256 CHECKS PASSED", flush=True)


STDIO_PREFLIGHT = """
import sys
sys.path.insert(0, sys.argv[1])
import stdio_check as sc
sc.preflight_isolation()
task = {"id": "preflight", "tests": [{"input": "7\\n", "output": "8\\n"}]}
for sign, want in (("+", 1), ("-", 0)):
    program = "```python\\nprint(int(input())" + sign + "1)\\n```"
    if sc.score(task, program)["reward"] != want:
        raise RuntimeError("stdio known-answer preflight failed")
print("STDIO_LOCAL_ISOLATION_OK", sc.RUNNER_KIND)
"""


def _execute(root: Path, vol_out: Path, commit, deadline: float, summary: dict) -> None:
    repo = REPO_DIR
    capstone = repo / "teams/10-post-training/capstone"
    inp, t5_out, work = (root / dirname for dirname in ("inputs", "t5_out", "work"))
    for directory in (inp, t5_out, work):
        directory.mkdir(mode=0o700)
    mount = vol_out.parent
    for directory in (mount / "inputs", mount / "t5_out"):
        directory.chmod(0o700)
    for name in ("checkpoint.pt", "manifest.json", "summary.json"):
        shutil.copyfile(mount / "t5_out" / name, t5_out / name)
    archive = mount / "inputs/dr2_inputs.tar.gz"
    if sha256(archive) != INPUT_ARCHIVE_SHA256:
        raise ValueError("dr2_inputs.tar.gz SHA-256 mismatch")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(inp, filter="data")
    for path in (inp / "pool", inp / "pool/out", inp / "pool/out/v1"):
        path.chmod(0o700)
    tasks = inp / "pool/out/v1/cc.jsonl"
    tasks.chmod(0o600)
    verify_inputs(repo, inp, t5_out)

    # Check the original volume archive as well as the staged copy before scoring sandboxed programs.
    secrets = os.pathsep.join(map(str, (tasks, archive, mount / "t5_out")))
    env = {**os.environ, "G10_STDIO_RUNNER": "local", "G10_STDIO_SECRET_PATHS": secrets,
           "PYTHONPATH": str(repo / "teams/07-infrastructure")}

    def command(argv: list[str], log: Path, capture: bool = False) -> subprocess.CompletedProcess:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Study 12 wall limit")
        with log.open("a", encoding="utf-8") as f:
            return subprocess.run(argv, env=env, timeout=remaining, check=True, text=True,
                                  stdout=subprocess.PIPE if capture else f, stderr=f)

    def python(script: str, args: list[str], log: Path, capture: bool = False) -> subprocess.CompletedProcess:
        return command([sys.executable, str(capstone / script), *args], log, capture)

    setup_log = work / "setup.log"
    preflight = command([sys.executable, "-c", STDIO_PREFLIGHT, str(capstone.parent / "rl-data")], setup_log, True)
    if "STDIO_LOCAL_ISOLATION_OK local" not in preflight.stdout:
        raise RuntimeError("STDIO_LOCAL_ISOLATION_OK missing")
    print("STDIO_LOCAL_ISOLATION_OK local", flush=True)
    g5 = Path(python("g5_source_resolver.py",
                     ["--g5-root", str(repo), "--manifest", str(t5_out / "manifest.json"), "--work", str(work)],
                     setup_log, True).stdout.strip())
    table = repo / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
    tokenizer = inp / "artifacts/tokenizer_p1536.json"
    pack_paths = [inp / f"packs/shard-{i:05d}/pack.firewalled.jsonl" for i in range(4)]
    probe, config, staged = (work / name for name in ("probe.json", "adapter.yaml", "sft_inputs"))
    python("make_probe_file.py", ["--g5-root", str(g5), "--run", str(t5_out), "--tokenizer", str(tokenizer),
                                  "--byte-table", str(table), "--device", "cuda", "--out", str(probe)], setup_log)
    python("make_adapter_config.py", ["--g5-root", str(g5), "--run-folder", str(t5_out),
                                      "--tokenizer", str(tokenizer), "--byte-table", str(table),
                                      "--origin", "g5_delivery", "--probe-file", str(probe), "--out", str(config)], setup_log)
    python("sft_slice_v1.py", ["--packs", *map(str, pack_paths), "--tokenizer", str(tokenizer),
                              "--byte-table", str(table), "--out", str(staged)], setup_log)

    for arm in EXEC_ORDER:
        if summary["arms"] and (deadline - time.monotonic()) < STAGE2_RESERVE_SECONDS:
            summary.setdefault("skipped_arms", []).append(arm)
            print(f"Skipping {arm} to reserve {STAGE2_RESERVE_SECONDS}s for Stage 2 RL canary", flush=True)
            continue
        start = time.monotonic()
        out = root / arm
        out.mkdir()
        log = out / "private.log"
        summary["phase"] = arm
        print(f"Starting {arm}", flush=True)
        try:
            python("sft_g5.py", arm_args(arm, config, staged, out), log)
            python("forget_bpb_kept.py",
                   ["--adapter-config", str(config), "--heldout", str(inp / "heldout/heldout_v1.jsonl"),
                    "--heldout-sources", str(inp / "heldout/heldout_v1_sources.jsonl"),
                    "--kept", str(out / "kept" / arm), "--device", "cuda", "--dtype", "bfloat16",
                    "--out-dir", str(out / "forget")], log)
            summary["arms"][arm] = _arm_metrics(arm, out)
            write_json(out / "arm_result.json", {**summary["arms"][arm], "seconds": round(time.monotonic() - start, 1)})
        except (subprocess.SubprocessError, TimeoutError, ValueError, OSError, KeyError) as exc:
            write_json(out / "arm_result.json", {"error_type": type(exc).__name__,
                                                 "returncode": getattr(exc, "returncode", None)})
            raise
        finally:
            name = f"arm_{arm}.tgz"
            summary["archives"][name] = _archive_dir(out, vol_out / name)
            commit()

        winning = select_winner(summary["arms"])
        for completed in summary["arms"].keys() - {winning, FALLBACK}:
            discarded = root / completed / "sft"
            for name in ("model.safetensors", "dt_keep_masks.bin", "dt_keep_masks.bin.json"):
                (discarded / name).unlink(missing_ok=True)
        (out / "sft/train_state.pt").unlink(missing_ok=True)
        # The Team 7 kept copy has already been scored. Keep the plain weights and DT mask for Stage 2 only.
        shutil.rmtree(out / "kept")

    winner = select_winner(summary["arms"])
    summary.update(phase="stage2", selected_arm=winner,
                   used_fallback=not pareto_eligible(summary["arms"][winner]))
    # Apply exactly the reviewed local production diff to the baked checkout.
    command(["git", "-C", str(repo), "apply", "--check", str(PATCH)], setup_log)
    command(["git", "-C", str(repo), "apply", str(PATCH)], setup_log)
    out = root / "stage2"
    out.mkdir()
    remaining = (deadline - time.monotonic()) / 60
    args = stage2_args(g5, t5_out, inp, table, probe, root / winner / "sft", out / "job", min(25, remaining))
    try:
        python("rl_job_v1.py", args, out / "private.log")
        job = out / "job"
        rl = read_json(job / "rl.json")
        gate_path = job / "rl/logprob_gate.json"
        gate = read_json(gate_path) if gate_path.is_file() else {}
        status = rl.get("status") or "COMPLETED"
        pool = read_json(job / "pool.json")["counts"]
        gate_pass = gate.get("ok") is True and gate["max_abs"] <= 1e-4
        terminal = status in {"COMPLETED", "NO_GO_MIXED_BAND", "NO_GO_TRUNCATED"}
        summary["stage2"] = {"status": status, "logprob_max_abs": gate.get("max_abs"), "pool": pool,
                             "optimizer_steps": rl.get("optimizer_steps"), "s12_3_pass": gate_pass and terminal}
        if not summary["stage2"]["s12_3_pass"]:
            raise RuntimeError("Stage 2 did not pass Rule S12-3")
    except (subprocess.SubprocessError, TimeoutError, RuntimeError, ValueError, OSError, KeyError) as exc:
        summary.setdefault("stage2", {"s12_3_pass": False}).update(
            error_type=type(exc).__name__, returncode=getattr(exc, "returncode", None))
        raise
    finally:
        write_json(out / "stage2_result.json", summary["stage2"])
        summary["archives"]["stage2_rl.tgz"] = _archive_dir(out, vol_out / "stage2_rl.tgz")
        commit()


def run_study12() -> dict:
    import torch

    start = time.monotonic()
    vol_out = Path("/vol/out")
    vol_out.mkdir(parents=True, exist_ok=True)
    if any((vol_out / name).exists() for name in ("summary_s12.json", "stage2_rl.tgz",
                                                 *(f"arm_{arm}.tgz" for arm in ARMS))):
        raise RuntimeError("Study 12 outputs already exist. Harvest them before a fresh run.")
    summary = {"phase": "preflight", "base_commit": REPO_COMMIT, "arms": {}, "archives": {},
               "patch_sha256": sha256(PATCH), "seed": SEED, "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__)}
    try:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("native BF16 is required")
        with tempfile.TemporaryDirectory(prefix="study12-", dir="/tmp") as directory:
            _execute(Path(directory), vol_out, vol.commit, start + STOP_SECONDS, summary)
        summary["status"] = "DONE"
    except Exception as exc:
        summary.update(status="FAILED", error_type=type(exc).__name__, returncode=getattr(exc, "returncode", None))
        # Private subprocess diagnostics stay in the container. Durable output includes phase and return code only.
        raise RuntimeError(f"Study 12 failed during {summary['phase']}: {type(exc).__name__}") from None
    finally:
        summary["total_seconds"] = round(time.monotonic() - start, 1)
        write_json(vol_out / "summary_s12.json", summary)
        vol.commit()
    return summary


# Offline tests use the same command and archive functions without requiring the cloud client.
try:
    import modal
except ModuleNotFoundError as exc:
    if exc.name != "modal":
        raise
else:
    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "ca-certificates")
        .pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cu128")
        .pip_install("tokenizers", "safetensors", "pyyaml", "numpy", "jinja2")
        .run_commands(
            f"git clone --quiet https://github.com/theschoolofai/era-v5-lab.git {REPO_DIR}",
            f"git -C {REPO_DIR} checkout --quiet {REPO_COMMIT}",
        )
        .env({"PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false", "G10_STDIO_RUNNER": "local"})
        .add_local_file(Path(__file__).with_name(PATCH.name), str(PATCH), copy=True)
    )
    run_study12 = app.function(image=image, gpu="cloud-gpu", cpu=8, memory=32768, timeout=6000, max_containers=1,
                               block_network=True, volumes={"/vol": vol})(run_study12)

    @app.local_entrypoint()
    def main():
        print(json.dumps(run_study12.remote(), indent=2))
