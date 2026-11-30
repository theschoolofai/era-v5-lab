"""Surrogate-model helper only: write one Kaggle kernel for a surrogate stage plan and push it (private, T4).

Not for capstone dry-run-2 or main-run checkpoints (capstone GPU jobs run only via TSAI `JOB_REQUEST.md`). Runs on the laptop.

    python push.py --kernel k0 --sha <commit on the public fork> --dir <scratch folder> [--dry-run]

The kernel clones the public fork at --sha and runs stage.py there; no file from the laptop is uploaded except the
generated kernel script, and no credential enters it (the kaggle CLI reads its own token file). Each plan is a list
of groups run one after another; the stages of a group run at the same time, one per GPU.
Earlier kernels named in `sources` are mounted read-only by Kaggle; their W folders are linked into this run's W.
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import subprocess
from pathlib import Path

USER = "gmrammohan"
FORK = "https://github.com/gmrammohan15/era-v5-lab.git"
PIP = ["transformers==5.19.0", "math-verify==0.9.0", "pyyaml", "pytest"]
STAGE = "teams/10-post-training/capstone/kaggle_e2e/stage.py"


SESSION_S = 11.5 * 3600  # Kaggle stops a GPU session at 12 h and keeps no output of a stopped session
AFTER_GRPO_S = 4500  # final held-out evaluation, final model, the two GRPO evals, cleanup (measured ~0.5 h)
GRPO_SECONDS = "GRPO_SECONDS"  # replaced in the kernel by min(--grpo-seconds, the session time left)
BLOCKING = ("prep", "smoke")  # any other failed stage leaves the stages that do not need it running
MIN_GRPO_S = 1800


def resolve_group(group: list, elapsed: float, grpo_cap: int) -> tuple[list, str | None]:
    """The group's argv with GRPO_SECONDS filled in from the session time left; a reason instead when too little is
    left for GRPO to be worth starting. Copied into the kernel (inspect.getsource)."""
    left = int(SESSION_S - elapsed - AFTER_GRPO_S)
    group = [[str(min(grpo_cap, left)) if a == GRPO_SECONDS else a for a in argv] for argv in group]
    if any(argv[0] == "grpo" for argv in group) and left < MIN_GRPO_S:
        return group, f"{left} s of the session left for GRPO"
    return group, None


def stops_run(group: list, codes: list) -> bool:
    """Only a failed blocking stage ends the run; later stages that need a failed one fail on their own in seconds."""
    return any(c != 0 and argv[0] in BLOCKING for c, argv in zip(codes, group))


def plans(grpo_steps: int, grpo_seconds: int, sft_model: str) -> dict:
    sft = "/kaggle/working/w/sft_{}/model"
    return {
        "full": {"title": "g10-e2e-full", "sources": [],
                 "groups": [[["prep"]],
                            [["smoke"], ["eval", "--model", "/kaggle/working/w/src/model", "--name", "base",
                                         "--gpu", "1"]],
                            [["sft", "--arm", "adamw", "--pack", "--gpu", "0"],
                             ["sft", "--arm", "hybrid_muon", "--pack", "--gpu", "1"]],
                            [["eval", "--model", sft.format("adamw"), "--name", "sft_adamw", "--gpu", "0"],
                             ["eval", "--model", sft.format("hybrid_muon"), "--name", "sft_hybrid_muon", "--gpu", "1"]],
                            [["grpo", "--sft-model", sft_model, "--optim", "adamw", "--steps", str(grpo_steps),
                              "--max-seconds", GRPO_SECONDS, "--gpu", "0"],
                             ["grpo", "--sft-model", sft_model, "--optim", "hybrid_muon", "--steps", str(grpo_steps),
                              "--max-seconds", GRPO_SECONDS, "--gpu", "1"]],
                            [["eval", "--model", "/kaggle/working/w/grpo_adamw/final_model", "--name", "grpo_adamw",
                              "--gpu", "0"],
                             ["eval", "--model", "/kaggle/working/w/grpo_hybrid_muon/final_model",
                              "--name", "grpo_hybrid_muon", "--gpu", "1"]]],
                 "keep": ["prep", "smoke", "smoke_sft_adamw", "smoke_sft_hybrid", "smoke_grpo", "eval_smoke",
                          "sft_adamw", "sft_hybrid_muon", "eval_base", "eval_sft_adamw", "eval_sft_hybrid_muon",
                          "grpo_adamw", "grpo_hybrid_muon", "eval_grpo_adamw", "eval_grpo_hybrid_muon"]},
        "k0": {"title": "g10-e2e-k0-smoke", "sources": [],
               "groups": [[["prep"]], [["smoke"]]], "keep": ["prep", "smoke", "smoke_sft_adamw", "smoke_sft_hybrid",
                                                            "smoke_grpo", "eval_smoke"]},
        "k1": {"title": "g10-e2e-k1-sft", "sources": [],
               "groups": [[["prep"]],
                          [["sft", "--arm", "adamw", "--pack", "--gpu", "0"],
                           ["sft", "--arm", "hybrid_muon", "--pack", "--gpu", "1"]],
                          [["eval", "--model", sft.format("adamw"), "--name", "sft_adamw", "--gpu", "0"],
                           ["eval", "--model", sft.format("hybrid_muon"), "--name", "sft_hybrid_muon", "--gpu", "1"]],
                          [["eval", "--model", "/kaggle/working/w/src/model", "--name", "base", "--gpu", "0"]]],
               "keep": ["prep", "sft_adamw", "sft_hybrid_muon", "eval_sft_adamw", "eval_sft_hybrid_muon", "eval_base"]},
        "k3": {"title": "g10-e2e-k3-grpo", "sources": ["g10-e2e-k1-sft"],
               "groups": [[["grpo", "--sft-model", sft_model, "--optim", "adamw", "--steps", str(grpo_steps),
                            "--max-seconds", GRPO_SECONDS, "--gpu", "0"],
                           ["grpo", "--sft-model", sft_model, "--optim", "hybrid_muon", "--steps", str(grpo_steps),
                            "--max-seconds", GRPO_SECONDS, "--gpu", "1"]]],
               "keep": ["grpo_adamw", "grpo_hybrid_muon"]},
        "k5": {"title": "g10-e2e-k5-grpo", "sources": ["g10-e2e-full"], "link": ["prep", "sft_adamw"],
               "groups": [[["grpo", "--sft-model", sft_model, "--optim", "adamw", "--steps", str(grpo_steps),
                            "--max-seconds", GRPO_SECONDS, "--gpu", "0"],
                           ["grpo", "--sft-model", sft_model, "--optim", "hybrid_muon", "--steps", str(grpo_steps),
                            "--max-seconds", GRPO_SECONDS, "--gpu", "1"]],
                          [["eval", "--model", "/kaggle/working/w/grpo_adamw/final_model", "--name", "grpo_adamw",
                            "--gpu", "0"],
                           ["eval", "--model", "/kaggle/working/w/grpo_hybrid_muon/final_model",
                            "--name", "grpo_hybrid_muon", "--gpu", "1"]]],
               "keep": ["grpo_adamw", "grpo_hybrid_muon", "eval_grpo_adamw", "eval_grpo_hybrid_muon"]},
        "k4": {"title": "g10-e2e-k4-eval", "sources": ["g10-e2e-k1-sft", "g10-e2e-k3-grpo"],
               "groups": [[["eval", "--model", "/kaggle/working/w/grpo_adamw/final_model", "--name", "grpo_adamw",
                            "--gpu", "0"],
                           ["eval", "--model", "/kaggle/working/w/grpo_hybrid_muon/final_model",
                            "--name", "grpo_hybrid_muon", "--gpu", "1"]]],
               "keep": ["eval_grpo_adamw", "eval_grpo_hybrid_muon"]},
    }


KERNEL = '''# Generated by teams/10-post-training/capstone/kaggle_e2e/push.py ({kernel}); public sources only.
import json, os, pathlib, shutil, subprocess, sys, time
SHA = {sha!r}
GROUPS = {groups!r}
KEEP = {keep!r}
LINK = {link!r}
GRPO_CAP = {grpo_seconds}
SESSION_S, AFTER_GRPO_S, MIN_GRPO_S = {session}, {after_grpo}, {min_grpo}
GRPO_SECONDS, BLOCKING = {placeholder!r}, {blocking!r}
{helpers}
W = pathlib.Path("/kaggle/working/w")
R = pathlib.Path("/kaggle/repo")
def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)
t0 = time.time()
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("pip install -q " + {pip!r})
sh(f"git init -q {{R}} && cd {{R}} && git remote add origin {fork} && git fetch -q --depth 1 origin {{SHA}} "
   f"&& git checkout -q FETCH_HEAD && git log -1 --format=%H")
W.mkdir(parents=True, exist_ok=True)
for m in pathlib.Path("/kaggle/input").rglob("manifest.json"):  # earlier kernels' W folders
    d = m.parent
    if d.parent.name == "w" and not (W / d.name).exists() and (LINK is None or d.name in LINK):
        (W / d.name).symlink_to(d)
        print("linked", d, flush=True)
status = {{"sha": SHA, "groups": []}}
for group in GROUPS:
    if not (W / "src" / "model" / "model.safetensors").exists() and group[0][0] != "prep":
        sh(f"{{sys.executable}} {{R / {stage!r}}} fetch --work {{W}}")
    group, skip = resolve_group(group, time.time() - t0, GRPO_CAP)
    if skip:
        status["groups"].append({{"argv": group, "skipped": skip}})
        continue
    procs = [subprocess.Popen([sys.executable, str(R / {stage!r}), *argv, "--work", str(W)]) for argv in group]
    codes = [p.wait() for p in procs]
    status["groups"].append({{"argv": group, "exit": codes, "elapsed_s": round(time.time() - t0, 1)}})
    (pathlib.Path("/kaggle/working") / "status.json").write_text(json.dumps(status, indent=1))
    if stops_run(group, codes):
        break
for p in list(W.iterdir()):
    if p.is_symlink() or p.name not in KEEP:
        p.unlink() if p.is_symlink() or p.is_file() else shutil.rmtree(p)
for big in list(W.rglob("train_state.pt")) + list(W.rglob("state")):
    shutil.rmtree(big) if big.is_dir() else big.unlink()
status["seconds"] = round(time.time() - t0, 1)
(pathlib.Path("/kaggle/working") / "status.json").write_text(json.dumps(status, indent=1))
print(json.dumps(status), flush=True)
if any(any(g.get("exit", [1])) for g in status["groups"]):
    sys.exit(1)
'''


def kernel_files(kernel: str, sha: str, plan: dict) -> tuple[str, dict]:
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise SystemExit("--sha must be a full 40-hex commit id")
    grpo_seconds = plan.get("grpo_seconds", 16200)
    script = KERNEL.format(kernel=kernel, sha=sha, groups=plan["groups"], keep=plan["keep"], link=plan.get("link"),
                           pip=" ".join(PIP),
                           fork=FORK, stage=STAGE, session=SESSION_S, after_grpo=AFTER_GRPO_S, min_grpo=MIN_GRPO_S,
                           grpo_seconds=int(grpo_seconds), placeholder=GRPO_SECONDS, blocking=BLOCKING,
                           helpers="\n".join(inspect.getsource(f) for f in (resolve_group, stops_run)))
    meta = {"id": f"{USER}/{plan['title']}", "title": plan["title"], "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [f"{USER}/{s}" for s in plan["sources"]]}
    return script, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", required=True, choices=("full", "k0", "k1", "k3", "k4", "k5"))
    ap.add_argument("--sha", required=True)
    ap.add_argument("--dir", type=Path, required=True, help="scratch folder for the generated kernel (not the repo)")
    ap.add_argument("--grpo-steps", type=int, default=100)
    ap.add_argument("--grpo-seconds", type=int, default=16200, help="train.max_train_seconds per GRPO run (4.5 h)")
    ap.add_argument("--sft-model", default="/kaggle/working/w/sft_adamw/model")
    ap.add_argument("--kaggle", default="kaggle")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    plan = {**plans(args.grpo_steps, args.grpo_seconds, args.sft_model)[args.kernel], "grpo_seconds": args.grpo_seconds}
    script, meta = kernel_files(args.kernel, args.sha, plan)
    out = args.dir / args.kernel
    out.mkdir(parents=True, exist_ok=True)
    (out / "kernel.py").write_text(script)
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    compile(script, str(out / "kernel.py"), "exec")
    print(json.dumps({"kernel": meta["id"], "dir": str(out), "groups": len(plan["groups"])}))
    if not args.dry_run:
        subprocess.run([args.kaggle, "kernels", "push", "-p", str(out)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
