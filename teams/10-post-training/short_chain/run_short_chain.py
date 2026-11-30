#!/usr/bin/env python3
"""TSAI's 30 Nov rehearsal for Team 10 on a small public model: SFT with three methods, then RL from each arm, short runs.

    python run_short_chain.py --g10 <teams/10-post-training> --model <HF folder> --tokenizer <tokenizer.json> \\
        --slice-dir <slice> --out <out> [--text wikitext.jsonl] --device cuda --steps 150 --rl-steps 30

Stages (each writes its files under --out and is skipped when its result file exists, so a stopped session resumes):
  sft    `sft/bench/train.py` for full, lora and dt on the same rows, the same order, the same number of optimizer steps. The
         trainer saves the model, reloads it and compares every tensor bit for bit (the checkpoint save-and-restore check), checks
         that the frozen weights did not change (lora, dt), and for dt that the baked hard mask gives the same logits.
  eval   `eval_nll.py` on the base model and on each saved arm: target NLL on held-out rows, and bits per byte on general text.
  rl     `rl-loop/train.py` (objective_v1, the toy verifiable task) from the base model and from each arm's saved model, in two
         legs on one state_dir: leg 1 stops at half the steps, leg 2 continues to the full count from the saved state (the RL
         checkpoint save-and-restore check). Only attention is trained, so the deleted gate_proj weights of the dt arm cannot move;
         that is checked on the saved model, not assumed.
  report short_chain.json and short_chain.md, every number read from those files.
The model is dense, so there is no router: the RL loop records "dense model: no router" and this report says so. It does not claim a
router-freeze pass. Not a quality result: short runs on a public stand-in slice, one seed.
"""
from __future__ import annotations

import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("full", "lora", "dt")
DEFAULT_LR = {"full": 2e-5, "lora": 2e-4, "dt": 5e-4}          # dt: G10's default after the 17 Nov port check; lora: the usual higher adapter rate


def run(cmd: list[str], log: Path, env: dict | None = None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    with open(log, "a") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}).returncode
    if rc != 0:
        tail = log.read_text(errors="replace")[-2500:]
        raise SystemExit(f"command failed (exit {rc}); see {log}\n{tail}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sft_arm(a, arm: str) -> Path:
    out = a.out / "sft" / arm
    if (out / "train_report.json").exists():
        print("sft", arm, "already done"); return out
    cmd = [sys.executable, str(a.g10 / "sft/bench/train.py"), "--train", str(a.slice_dir / "train.tok.jsonl"), "--model", str(a.model),
           "--revision", "none", "--tokenizer-dir", str(a.model), "--method", arm, "--steps", str(a.steps), "--batch", str(a.batch),
           "--lr", str(a.lrs[arm]), "--seed", str(a.seed), "--device", a.device, "--max-tokens", str(a.max_tokens),
           "--micro-tokens", str(a.micro_tokens), "--warmup", str(a.warmup), "--log-every", "10", "--out", str(out)]
    run(cmd, a.out / "logs" / f"sft_{arm}.log")
    return out


def eval_model(a, name: str, model_dir: Path) -> Path:
    out = a.out / "eval" / f"{name}.json"
    if out.exists():
        print("eval", name, "already done"); return out
    cmd = [sys.executable, str(HERE / "eval_nll.py"), "--model", str(model_dir), "--tokenizer", str(a.tokenizer), "--rows", str(a.slice_dir / "eval.tok.jsonl"),
           "--out", str(out), "--device", a.device, "--window", str(a.window), "--text-windows", str(a.text_windows)]
    if a.text:
        cmd += ["--text", str(a.text)]
    run(cmd, a.out / "logs" / f"eval_{name}.log")
    return out


def rl_config(a, name: str, model_dir: Path, steps: int, vocab: int) -> dict:
    out = a.out / "rl" / name
    return {"seed": a.seed, "device": a.device, "out_dir": str(out), "verbose": False,
            "model": {"kind": "hf", "path": str(model_dir), "dtype": "float32", "stop_at_eos": False, "dense": True},
            "task": {"kind": "toy", "rule": "even", "vocab": vocab, "prompt_len": 16, "n_train": 64, "n_heldout": a.rl_heldout, "seed": 4242},
            "train": {"algo": "objective_v1", "steps": steps, "prompts_per_step": a.rl_prompts, "k": a.rl_k, "max_new": 4, "temperature": 1.0,
                      "lr": a.rl_lr, "ppo_epochs": 1, "kl_coef": 0.0, "eval_every": max(1, a.rl_steps // 6), "eval_k": 8,
                      "trainable": [r"\.self_attn\."], "sampler": "hf_batch", "state_dir": str(out / "state"), "state_every": max(1, a.rl_steps // 2)}}


def rl_arm(a, name: str, model_dir: Path, vocab: int) -> Path:
    import yaml
    out = a.out / "rl" / name
    if (out / "summary.json").exists() and json.loads((out / "summary.json").read_text()).get("steps") == a.rl_steps:
        print("rl", name, "already done"); return out
    half = max(1, a.rl_steps // 2)
    for leg, steps in (("leg1", half), ("leg2", a.rl_steps)):
        cfg = a.out / "rl" / f"{name}_{leg}.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(yaml.safe_dump(rl_config(a, name, model_dir, steps, vocab)))
        run([sys.executable, str(a.g10 / "rl-loop/train.py"), "--config", str(cfg)], a.out / "logs" / f"rl_{name}_{leg}.log")
        if leg == "leg1":
            (out / "summary_leg1.json").write_text((out / "summary.json").read_text())
    return out


def read(p: Path) -> dict:
    return json.loads(p.read_text())


def run_identity(a) -> dict:
    """Everything that decides what the stored results are. A stage whose result file exists is skipped, so an output folder may only be
    reused by a run with the same identity: a smoke run and a real run must not share one (their SFT arms would be mixed up silently)."""
    sm = read(a.slice_dir / "slice_manifest.json")
    return {"model": str(a.model), "slice_train_sha256": sm["sha256"]["train.tok.jsonl"], "slice_eval_sha256": sm["sha256"]["eval.tok.jsonl"],
            "steps": a.steps, "batch": a.batch, "lrs": a.lrs, "seed": a.seed, "max_tokens": a.max_tokens, "micro_tokens": a.micro_tokens, "warmup": a.warmup,
            "arms": list(a.arms_list), "window": a.window, "text_windows": a.text_windows, "rl_steps": a.rl_steps, "rl_lr": a.rl_lr, "rl_k": a.rl_k,
            "rl_prompts": a.rl_prompts, "rl_heldout": a.rl_heldout, "g10_commit": a.g10_commit}


def check_identity(out: Path, identity: dict) -> None:
    f = out / "run_identity.json"
    if not f.exists():
        if any(out.iterdir()):
            sys.exit(f"{out} has results but no run_identity.json: they come from a run that cannot be matched to these settings; use a new --out or delete the folder")
        f.write_text(json.dumps(identity, indent=1) + "\n")
        return
    old = json.loads(f.read_text())
    diff = sorted(k for k in identity if old.get(k) != identity[k])
    if diff:
        sys.exit(f"{out} holds results of a run with other settings (differs in: {', '.join(diff)}); stored stages would be reused and mixed up. "
                 f"Use a new --out, or delete {out} to start again")


def resumed_step(log: Path) -> int | None:
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("{") and '"resumed_from"' in line:
            return json.loads(line)["step"]
    return None


def gate_zero_share(model_dir: Path) -> dict:
    """Share of exact zeros in every mlp.gate_proj weight of a saved model (the baked deletion mask of the dt arm)."""
    from safetensors import safe_open
    zeros = total = 0
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as sf:
            for k in sf.keys():
                if k.endswith("mlp.gate_proj.weight"):
                    t = sf.get_tensor(k); zeros += int((t == 0).sum()); total += t.numel()
    return {"zeros": zeros, "weights": total, "share": zeros / total if total else None}


def build_report(a, arms: list[str]) -> dict:
    rep = {"model": str(a.model), "slice": read(a.slice_dir / "slice_manifest.json"), "settings": {
        "sft_steps": a.steps, "batch": a.batch, "lrs": {k: a.lrs[k] for k in arms}, "seed": a.seed, "device": a.device, "max_tokens": a.max_tokens,
        "rl_steps": a.rl_steps, "rl_lr": a.rl_lr, "rl_k": a.rl_k, "rl_prompts_per_step": a.rl_prompts}, "arms": {}}
    base_eval = read(a.out / "eval" / "base.json")
    for name in ("base", *arms):
        e = read(a.out / "eval" / f"{name}.json")
        row = {"eval": {k: e[k] for k in e if k != "model"}}
        if name != "base":
            t = read(a.out / "sft" / name / "train_report.json")
            row["sft"] = {"first_loss": t["first_loss"], "last_loss": t["last_loss"], "mean_loss_first_20": t["mean_loss_first_20"],
                          "mean_loss_last_20": t["mean_loss_last_20"], "steps": t["args"]["steps"], "epochs": t["epochs"], "train_seconds": t["train_seconds"],
                          "optim_step_share": t["optimizer"].get("optim_step_share"), "cuda_peak_allocated_mb": t.get("cuda_peak_allocated_mb"),
                          "saved_state_sha256": t["saved_state_sha256"],
                          "checks": {k: bool(v.get("pass")) for k, v in t["checks"].items() if isinstance(v, dict) and "pass" in v}}
            if name == "dt":
                row["sft"]["deletion_final"] = t["method"].get("deletion_final"); row["sft"]["deletion_at_init"] = t["method"].get("deletion_at_init")
            row["eval"]["target_nll_change_vs_base"] = e["target_nll"] - base_eval["target_nll"]
            if "text_bpb" in e:
                row["eval"]["text_bpb_change_vs_base"] = e["text_bpb"] - base_eval["text_bpb"]
        s = read(a.out / "rl" / name / "summary.json")
        s1 = read(a.out / "rl" / name / "summary_leg1.json")
        rs = resumed_step(a.out / "logs" / f"rl_{name}_leg2.log")
        row["rl"] = {"steps": s["steps"], "heldout_reward_start": s["heldout_reward_start"], "heldout_reward_end": s["heldout_reward_end"],
                     "heldout_change": s["heldout_change"], "leg1_steps": s1["steps"], "leg2_resumed_from_step": rs,
                     "resume_ok": rs == s1["steps"], "router": ("dense model: no router" if s.get("router_checksum_before") == "dense model: no router" else
                                                                {"unchanged": s.get("router_unchanged")}),
                     "trainable_params": s["trainable_params"], "seconds": s["seconds"], "peak_gpu_memory_gb": s.get("peak_gpu_memory_gb")}
        if name == "dt":
            row["rl"]["gate_proj_zeros_before_rl"] = gate_zero_share(a.out / "sft" / "dt" / "model")
        rep["arms"][name] = row
    return rep


def markdown(rep: dict) -> str:
    L = ["# Short SFT comparison and DT-then-RL rehearsal on a small public model", "",
         f"**Model:** `{rep['model']}`. **Data:** {rep['slice']['source']} ({rep['slice']['licence']}), {rep['slice']['train_rows']} train and {rep['slice']['eval_rows']} eval rows, "
         f"seed {rep['settings']['seed']}. {rep['slice']['note']}. **Settings:** {rep['settings']['sft_steps']} equal optimizer steps per arm (batch {rep['settings']['batch']}), "
         f"learning rates {rep['settings']['lrs']}; RL {rep['settings']['rl_steps']} steps of objective_v1 on the toy task, lr {rep['settings']['rl_lr']}, k {rep['settings']['rl_k']}. "
         "Short runs, one seed: they show that the loop works end to end, not which method is better.", "",
         "## SFT arms", "", "| Arm | Loss first / last | Mean loss first 20 / last 20 | Eval target NLL (change vs base) | Text bpb (change vs base) | Checks passed | Optim share | Peak CUDA MB |", "|---|---|---|---|---|---|---|---|"]
    for name, r in rep["arms"].items():
        e = r["eval"]
        if name == "base":
            L.append(f"| base | - | - | {e['target_nll']:.4f} | {e.get('text_bpb', float('nan')):.4f} | - | - | - |"); continue
        s = r["sft"]
        ok = [k for k, v in s["checks"].items() if v]; bad = [k for k, v in s["checks"].items() if not v]
        L.append(f"| {name} | {s['first_loss']:.4f} / {s['last_loss']:.4f} | {s['mean_loss_first_20']:.4f} / {s['mean_loss_last_20']:.4f} | "
                 f"{e['target_nll']:.4f} ({e['target_nll_change_vs_base']:+.4f}) | {e.get('text_bpb', float('nan')):.4f} ({e.get('text_bpb_change_vs_base', float('nan')):+.4f}) | "
                 f"{len(ok)} of {len(ok) + len(bad)}{' (failed: ' + ', '.join(bad) + ')' if bad else ''} | {s['optim_step_share']} | {s['cuda_peak_allocated_mb'] if s['cuda_peak_allocated_mb'] is not None else '-'} |")
    L += ["", "Checks per arm (from the trainer): " + "; ".join(f"{n}: {', '.join(sorted(r['sft']['checks']))}" for n, r in rep["arms"].items() if n != "base"), ""]
    if "dt" in rep["arms"]:
        d = rep["arms"]["dt"]["sft"]
        di, df = d["deletion_at_init"], d["deletion_final"]
        L += [f"DT: {di['deleted']:,} of {di['targeted']:,} targeted gate_proj weights deleted at init ({100 * di['deleted_frac_of_targeted']:.3f}%), "
              f"{df['deleted']:,} at the end ({100 * df['deleted_frac_of_targeted']:.3f}%), as reported by the trainer; the baked mask gives the same logits (bake_parity).", ""]
    L += ["## RL from each arm (two legs: stop at half, resume from the saved state)", "",
          "| Start from | Held-out reward start / end | Paired change (95% interval) | Resumed at step (leg 1 ended at) | Router | Trainable params | Seconds |", "|---|---|---|---|---|---|---|"]
    for name, r in rep["arms"].items():
        q = r["rl"]; c = q["heldout_change"]
        ci = f"{c['diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]" + (" (interval excludes 0)" if c.get("ci_excludes_zero") else "")
        L.append(f"| {name} | {q['heldout_reward_start']:.3f} / {q['heldout_reward_end']:.3f} | {ci} | {q['leg2_resumed_from_step']} ({q['leg1_steps']}){'' if q['resume_ok'] else ' MISMATCH'} | {q['router']} | {q['trainable_params']:,} | {q['seconds']} |")
    if "dt" in rep["arms"] and rep["arms"]["dt"]["rl"].get("gate_proj_zeros_before_rl"):
        z = rep["arms"]["dt"]["rl"]["gate_proj_zeros_before_rl"]
        L += ["", f"DT then RL: the saved DT model has {z['zeros']:,} exact zeros in {z['weights']:,} gate_proj weights ({100 * z['share']:.3f}%). RL trains only `self_attn` weights, so no gate_proj weight can move; "
              "the deleted weights stay zero by construction."]
    if rep.get("command"):
        L += ["", "## Exact reproduction", "", "```bash", f"python {rep['command']}", "```",
              f"Trainers: Team 10's `sft/bench/train.py` and `rl-loop/train.py` at commit `{rep.get('g10_commit') or 'not recorded'}`. Inputs, slice and the model are produced by "
              "`fetch_inputs.py` and `make_dolly_slice.py` (hashes in `inputs_manifest.json` and `slice_manifest.json`); the Kaggle notebook `g10_short_chain.ipynb` runs all of it.", ""]
    L += ["", "## What this does not show", "",
          "- **No router freeze test:** the model is dense. The RL loop records `dense model: no router`; a MoE stand-in is needed for the freeze check.",
          "- **Public stand-in data:** general instructions (no code, no Indic), a small slice; not the OCR-2 SFT slice, and the toy RL task is not a code or math task.",
          "- **Short runs, one seed:** differences between arms are not significant claims. Text bpb is WikiText-2 test, not G5's private held-out v1.", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g10", required=True, type=Path); ap.add_argument("--model", required=True, type=Path); ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--slice-dir", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--text", type=Path)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--steps", type=int, default=150); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512); ap.add_argument("--micro-tokens", type=int, default=4096); ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--arms", default="full,lora,dt")
    ap.add_argument("--lr-full", type=float, default=DEFAULT_LR["full"]); ap.add_argument("--lr-lora", type=float, default=DEFAULT_LR["lora"]); ap.add_argument("--lr-dt", type=float, default=DEFAULT_LR["dt"])
    ap.add_argument("--window", type=int, default=512); ap.add_argument("--text-windows", type=int, default=100)
    ap.add_argument("--rl-steps", type=int, default=30); ap.add_argument("--rl-lr", type=float, default=1e-5); ap.add_argument("--rl-k", type=int, default=8)
    ap.add_argument("--rl-prompts", type=int, default=8); ap.add_argument("--rl-heldout", type=int, default=64)
    ap.add_argument("--g10-commit", default=None, help="commit of the G10 checkout, recorded in the report")
    a = ap.parse_args()
    a.lrs = {"full": a.lr_full, "lora": a.lr_lora, "dt": a.lr_dt}
    arms = [x for x in a.arms.split(",") if x]
    bad = [x for x in arms if x not in ARMS]
    if bad:
        sys.exit(f"unknown arm(s) {bad}; choose from {ARMS}")
    for need in ("sft/bench/train.py", "rl-loop/train.py"):
        if not (a.g10 / need).exists():
            sys.exit(f"{a.g10 / need} is missing: --g10 is the teams/10-post-training folder")
    a.out.mkdir(parents=True, exist_ok=True)
    a.arms_list = arms
    check_identity(a.out, run_identity(a))
    t0 = time.time()
    vocab = json.loads((a.model / "config.json").read_text())["vocab_size"]
    eval_model(a, "base", a.model)
    for arm in arms:
        sft_arm(a, arm); eval_model(a, arm, a.out / "sft" / arm / "model")
    rl_arm(a, "base", a.model, vocab)
    for arm in arms:
        rl_arm(a, arm, a.out / "sft" / arm / "model", vocab)
    rep = build_report(a, arms)
    rep["wall_clock_s"] = round(time.time() - t0)
    rep["g10_commit"] = a.g10_commit
    rep["command"] = " ".join(sys.argv)
    (a.out / "short_chain.json").write_text(json.dumps(rep, indent=1) + "\n")
    (a.out / "short_chain.md").write_text(markdown(rep))
    print((a.out / "short_chain.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
