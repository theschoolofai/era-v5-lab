#!/usr/bin/env python3
"""Materialize matched 3-arm GRPO configs for the #199 rerun on the #914 math pool (43a7fc0e...).

Reads ``config/dr2_matched_compare_template.yaml``, deep-merges ``base`` with each arm
(``full``, ``lora``, ``dt``), fills every ``REPLACE`` field, enforces ``dt.alpha_steps =
steps * ppo_epochs``, and writes ``full.yaml``, ``lora.yaml``, ``dt.yaml``, plus a
``run_all.sh`` launcher that runs ``rl-loop/train.py`` and checks ``lora_sync_guard``.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = HERE / "config" / "dr2_matched_compare_template.yaml"
POOL_914_NAME = "rl-math-omr-aops-v1"
POOL_914_SHA256_PREFIX = "43a7fc0e"


def deep_merge(base: dict, over: dict) -> dict:
    """Recursively merge ``over`` onto a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _find_replace(obj, prefix: str = "") -> list[str]:
    """Return dotted paths of any remaining ``REPLACE`` placeholder strings."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(_find_replace(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_find_replace(v, f"{prefix}[{i}]"))
    elif isinstance(obj, str) and "REPLACE" in obj:
        hits.append(f"{prefix}={obj}")
    return hits


def build_arm_configs(
    *,
    model_path: str,
    tasks_path: str,
    train_ids: str,
    heldout_ids: str,
    instruction_file: str,
    out_root: str,
    steps: int = 40,
    max_new: int = 1024,
    max_model_len: int = 2048,
    seed: int = 1234,
    dense: bool = False,
    template_path: Path = DEFAULT_TEMPLATE,
) -> dict[str, dict]:
    """Build concrete ``full``, ``lora``, and ``dt`` configs from the DR2 template."""
    if max_model_len <= max_new:
        raise ValueError(f"max_model_len ({max_model_len}) must exceed max_new ({max_new})")
    tpl = yaml.safe_load(template_path.read_text(encoding="utf-8"))
    root = out_root.rstrip("/")
    cfgs: dict[str, dict] = {}
    for arm in ("full", "lora", "dt"):
        cfg = deep_merge(tpl["base"], tpl["arms"][arm])
        cfg["seed"] = seed
        cfg["out_dir"] = f"{root}/{arm}"
        cfg["model"]["path"] = model_path
        cfg["model"]["dense"] = dense
        cfg["task"]["tasks"] = tasks_path
        cfg["task"]["train_ids"] = train_ids
        cfg["task"]["heldout_ids"] = heldout_ids
        cfg["task"]["instruction_file"] = instruction_file
        t = cfg["train"]
        t["steps"] = steps
        t["max_new"] = max_new
        t["vllm"]["max_model_len"] = max_model_len
        t["state_dir"] = f"{root}/{arm}/state"
        t["save_trainable"] = f"{root}/{arm}/trainable.pt"
        if arm == "dt":
            t["dt"]["alpha_steps"] = steps * int(t["ppo_epochs"])
        leftover = _find_replace(cfg)
        if leftover:
            raise ValueError(f"arm {arm} still has REPLACE placeholders: {leftover}")
        cfgs[arm] = cfg
    return cfgs


def write_bundle(out_dir: Path, cfgs: dict[str, dict], out_root: str) -> list[Path]:
    """Write ``full.yaml``, ``lora.yaml``, ``dt.yaml``, ``manifest.json``, and ``run_all.sh``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for arm, cfg in cfgs.items():
        p = out_dir / f"{arm}.yaml"
        p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        written.append(p)
    manifest = {
        "study": "g10_199_grpo_rerun",
        "pool": POOL_914_NAME,
        "pool_sha256_prefix": POOL_914_SHA256_PREFIX,
        "arms": list(cfgs.keys()),
        "out_root": out_root,
    }
    mp = out_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    written.append(mp)

    train_py = (HERE / "train.py").resolve()
    sh = out_dir / "run_all.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# G10-4: #199 GRPO matched-LR rerun on #914 pool ({POOL_914_NAME}, {POOL_914_SHA256_PREFIX}...)",
        f'DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"',
        "",
        "for arm in full lora dt; do",
        f'  echo "=== Running arm: $arm ==="',
        f'  python3 "{train_py}" --config "$DIR/$arm.yaml"',
        "done",
        "",
        "# Check LoRA retention (lora_sync_guard: retained_proj >= 0.5) in lora/metrics.jsonl",
        f'python3 -c \'import json, sys; rows=[json.loads(l) for l in open("{out_root}/lora/metrics.jsonl") if l.strip()]; '
        'ret=[r.get("retained") for r in rows if r.get("retained") is not None]; '
        'print("lora retained_proj samples:", ret); '
        'assert not ret or min(ret) >= 0.5, f"LoRA retention below 0.5: {min(ret)}"\'',
        "",
    ]
    sh.write_text("\n".join(lines), encoding="utf-8")
    sh.chmod(0o755)
    written.append(sh)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HF model path@revision (e.g. Qwen/Qwen2.5-0.5B-Instruct@main)")
    ap.add_argument("--tasks", required=True, help="Path to #914 math_tasks.jsonl (sha256 prefix 43a7fc0e...)")
    ap.add_argument("--train-ids", required=True, help="Path to screened 1-3/4 train_ids.txt")
    ap.add_argument("--heldout-ids", required=True, help="Path to unfiltered heldout_ids.txt")
    ap.add_argument("--instruction-file", required=True, help="Path to instruction.txt")
    ap.add_argument("--out-root", required=True, help="Output root directory for run artifacts")
    ap.add_argument("--config-dir", required=True, help="Directory to write full.yaml, lora.yaml, dt.yaml, run_all.sh")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dense", action="store_true", help="Set model.dense=true for a dense stand-in")
    args = ap.parse_args(argv)

    cfgs = build_arm_configs(
        model_path=args.model,
        tasks_path=args.tasks,
        train_ids=args.train_ids,
        heldout_ids=args.heldout_ids,
        instruction_file=args.instruction_file,
        out_root=args.out_root,
        steps=args.steps,
        max_new=args.max_new,
        max_model_len=args.max_model_len,
        seed=args.seed,
        dense=args.dense,
    )
    written = write_bundle(Path(args.config_dir), cfgs, args.out_root)
    for p in written:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
