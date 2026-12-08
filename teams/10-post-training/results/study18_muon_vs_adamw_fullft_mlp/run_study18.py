"""Reproducible Study 18 arm definitions, Phase 2 selector, and local sft_g5.py command builder."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

CHECKPOINTS = (61, 122, 183, 243)
STEPS = 243
BATCH = 16
MAX_NEW = 1536
GREEDY_PROMPTS = 32
MARKER_LR = 0.01
DT_NLL_TARGET = 5.2705

PHASE1_ARMS = {
    "AdamW_1e4_s1234": {"seed": 1234, "optimizer": "adamw", "lr": 1e-4, "muon_lr": None},
    "Muon_1e3_s1234": {"seed": 1234, "optimizer": "hybrid_muon", "lr": 1e-4, "muon_lr": 1e-3},
    "Muon_2e3_s1234": {"seed": 1234, "optimizer": "hybrid_muon", "lr": 1e-4, "muon_lr": 2e-3},
    "Muon_6e3_s1234": {"seed": 1234, "optimizer": "hybrid_muon", "lr": 1e-4, "muon_lr": 6e-3},
}

PHASE2_FIXED_ARMS = {
    "AdamW_1e4_s4242": {"seed": 4242, "optimizer": "adamw", "lr": 1e-4, "muon_lr": None},
}


def select_phase2_muon_lr(phase1_results: dict[str, dict]) -> dict:
    """Deterministic preregistered selector for Phase 2 seed-4242 Muon confirmation."""
    qualifying: list[tuple[float, float, float, str]] = []
    fallback: list[tuple[float, int, float, str]] = []
    for name in ("Muon_1e3_s1234", "Muon_2e3_s1234", "Muon_6e3_s1234"):
        arm = phase1_results[name]
        if arm.get("status") != "COMPLETE":
            continue
        final = arm["checkpoints"][-1]
        nll = float(final["eval_nll"])
        closed = int(final["closed"])
        max_slice = float(final["max_slice"])
        lr = float(arm["plan"]["muon_lr"])
        if math.isfinite(nll):
            fallback.append((nll, -closed, lr, name))
            if closed >= 24 and nll <= DT_NLL_TARGET:
                qualifying.append((max_slice, nll, lr, name))
    if qualifying:
        qualifying.sort()
        _, _, lr, name = qualifying[0]
        return {
            "selected_source_arm": name,
            "selected_muon_lr": lr,
            "selected_reason": "qualified_min_max_slice",
        }
    if not fallback:
        raise RuntimeError("no finite Phase 1 Muon arm available")
    fallback.sort()
    _, _, lr, name = fallback[0]
    return {
        "selected_source_arm": name,
        "selected_muon_lr": lr,
        "selected_reason": "fallback_min_eval_nll_then_max_closed_then_muon_lr",
    }


def all_arm_configs(selected_muon_lr: float = 2e-3) -> dict[str, dict]:
    arms = dict(PHASE1_ARMS)
    arms.update(PHASE2_FIXED_ARMS)
    arms["Muon_best_s4242"] = {
        "seed": 4242,
        "optimizer": "hybrid_muon",
        "lr": 1e-4,
        "muon_lr": selected_muon_lr,
    }
    return arms


def build_sft_g5_command(
    arm_name: str,
    cfg: dict,
    *,
    adapter_config: str,
    train_path: str,
    eval_path: str,
    heldout_path: str,
    heldout_sources: str,
    out_dir: str,
    device: str = "cuda",
) -> list[str]:
    """Build the native capstone/sft_g5.py command for one Study 18 arm.

    Note: Study 18 enabled only the 408 g5_mlp matrices (same scope as --dt-target g5_mlp) plus
    9 --marker-rows on AdamW (marker_lr=0.01, wd=0.0), evaluating checkpoints at steps 61, 122, 183, 243
    with metrics_s18.SpectralReference and metrics_s18.loss_and_margin.
    """
    cmd = [
        sys.executable,
        "teams/10-post-training/capstone/sft_g5.py",
        "--adapter-config", adapter_config,
        "--train", train_path,
        "--eval", eval_path,
        "--heldout", heldout_path,
        "--heldout-sources", heldout_sources,
        "--out", str(Path(out_dir) / arm_name),
        "--device", device,
        "--method", "full",
        "--optimizer", cfg["optimizer"],
        "--lr", str(cfg["lr"]),
        "--wd", "0.0",
        "--marker-rows",
        "--marker-lr", str(MARKER_LR),
        "--steps", str(STEPS),
        "--batch", str(BATCH),
        "--seed", str(cfg["seed"]),
        "--gen-limit", str(GREEDY_PROMPTS),
        "--gen-max-new", str(MAX_NEW),
        "--save-every", "61",
    ]
    if cfg["optimizer"] == "hybrid_muon":
        cmd.extend(["--muon-lr", str(cfg["muon_lr"])])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 18 arm plan, Phase 2 selector, and command builder.")
    parser.add_argument("--print-commands", action="store_true", help="Print per-arm reproduction commands.")
    parser.add_argument("--replay-selector", action="store_true", help="Replay Phase 2 selector on out/summary.json.")
    parser.add_argument("--arm", choices=tuple(all_arm_configs().keys()), help="Run or print one specific arm.")
    parser.add_argument("--execute", action="store_true", help="Execute the selected --arm command locally.")
    parser.add_argument("--adapter-config", default="<adapter_config.json>")
    parser.add_argument("--train", default="<a4_train.jsonl>")
    parser.add_argument("--eval", default="<dev.jsonl>")
    parser.add_argument("--heldout", default="<heldout_v1.jsonl>")
    parser.add_argument("--heldout-sources", default="<heldout_v1_sources.jsonl>")
    parser.add_argument("--out-dir", default="out_rerun")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    summary_path = root / "out" / "summary.json"
    selected_lr = 2e-3
    if args.replay_selector or summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sel = select_phase2_muon_lr(summary["arms"])
        selected_lr = float(sel["selected_muon_lr"])
        if args.replay_selector:
            print(json.dumps(sel, sort_keys=True))
            if not args.print_commands and not args.arm:
                return

    arms = all_arm_configs(selected_lr)
    targets = [args.arm] if args.arm else list(arms.keys())
    for name in targets:
        cmd = build_sft_g5_command(
            name,
            arms[name],
            adapter_config=args.adapter_config,
            train_path=args.train,
            eval_path=args.eval,
            heldout_path=args.heldout,
            heldout_sources=args.heldout_sources,
            out_dir=args.out_dir,
            device=args.device,
        )
        print(f"# {name} (scope: 408 g5_mlp matrices + 9 marker rows; checkpoints={list(CHECKPOINTS)})")
        print(" ".join(shlex.quote(tok) for tok in cmd))
        if args.execute:
            if not args.arm:
                raise SystemExit("--execute requires --arm")
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
