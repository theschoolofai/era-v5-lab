"""One Part A arm through Team 10's `sft/bench/train.py`, optionally killed after a saved state and resumed, then the
fresh-process restore check (prereg 5.4, C-A5, C-A6).

    python run_sft_arm.py train --prep W/prep --model-dir M --arm A2 --out W/sft/A2 --device cuda
        [--selection W/selection.json] [--steps N --batch-target-tokens T] [--save-every 40 --kill-after-state-step 80]
    python run_sft_arm.py restore-check --arm-dir W/sft/A2 --split-file W/prep/sft_test.tok.jsonl --device cuda
    python run_sft_arm.py shim --kill-after-state-step K -- <train.py arguments>     (internal: the killed process)

The kill: the trainer runs in-process through runpy with os.replace wrapped; straight after the state file of step K
is renamed into place the process calls os._exit(86). The same command is then run again in a new process.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reh_common as C  # noqa: E402  (not "common": that name is Team 7's package)

TRAIN_PY = C.TEAM / "sft" / "bench" / "train.py"
KILL_CODE = 86


def arm_args(arm: str, selection: dict | None) -> dict:
    spec = dict(C.ARMS[arm])
    if spec["method"] is None:
        raise SystemExit(f"{arm} is evaluation only")
    if spec["method"] in ("dt", "lora") and spec.get("lr") is None:
        if not selection or spec["method"] not in selection:
            raise SystemExit(f"{arm} needs the selected {spec['method']} rate (selection.json)")
        spec["lr"] = selection[spec["method"]]["lr"]
    return spec


def build_cmd(arm: str, prep: Path, model_dir: Path, out: Path, device: str, selection: dict | None = None,
              steps: int | None = None, batch_target_tokens: int | None = None, save_every: int = 0,
              grad_checkpointing: bool = False) -> list[str]:
    spec = arm_args(arm, selection)
    s = dict(C.SFT_COMMON)
    if steps is not None:
        s["steps"] = steps
    if batch_target_tokens is not None:
        s["batch_target_tokens"] = batch_target_tokens
    cmd = ["--train", str(prep / "sft_train.tok.jsonl"), "--model", str(model_dir), "--revision", "none",
           "--tokenizer-dir", str(model_dir), "--method", spec["method"], "--steps", str(s["steps"]),
           "--batch-target-tokens", str(s["batch_target_tokens"]), "--max-tokens", str(s["max_tokens"]),
           "--micro-tokens", str(s["micro_tokens"]), "--warmup", str(s["warmup"]), "--min-lr-ratio",
           str(s["min_lr_ratio"]), "--clip", str(s["clip"]), "--wd", str(s["wd"]), "--seed", str(s["seed"]),
           "--device", device, "--log-every", str(s["log_every"]), "--out", str(out)]
    if spec["method"] != "markers":
        cmd += ["--lr", repr(float(spec["lr"]))]
    if device.startswith("cuda"):
        cmd += ["--autocast", "bf16", "--adam-fused"]
    if spec["method"] == "lora":
        cmd += ["--lora-r", str(C.LORA["lora_r"]), "--lora-alpha", str(C.LORA["lora_alpha"])]
    if spec["method"] == "dt":
        cmd += ["--dt-targets", C.DT["dt_targets"], "--dt-eta", repr(C.DT["dt_eta"]), "--dt-alpha-start",
                str(C.DT["dt_alpha_start"]), "--dt-alpha-end", str(C.DT["dt_alpha_end"]), "--dt-lambda",
                repr(C.DT["dt_lambda"]), "--dt-prior-strength", str(C.DT["dt_prior_strength"]), "--dt-calib-rows",
                str(C.DT["dt_calib_rows"])]
    if spec.get("markers"):
        cmd += ["--train-marker-rows", "--marker-lr", repr(C.MARKER_LR)]
    if save_every:
        cmd += ["--save-every", str(save_every)]
    if grad_checkpointing:
        cmd += ["--grad-checkpointing"]
    return cmd


def shim(k: int, argv: list[str], script: Path = TRAIN_PY) -> None:
    """Run train.py in this process; exit with KILL_CODE right after the state file of step k is in place."""
    real = os.replace

    def wrapped(src, dst, *a, **kw):
        real(src, dst, *a, **kw)
        if Path(dst).name == "train_state.pt":
            step = sys._getframe(1).f_locals.get("step")
            if step is None:
                raise RuntimeError("kill shim: caller has no `step` local (train.py changed?)")
            if step + 1 == k:
                sys.stdout.flush()
                os._exit(KILL_CODE)

    os.replace = wrapped
    sys.argv = [str(script), *argv]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        os.replace = real


def write_arm_sums(out: Path) -> None:
    names = [n for n in ("model/model.safetensors", "train_report.json", "dt_mask.bin", "dt_mask.json",
                         "lora_adapter.pt") if (out / n).is_file()]
    C.write_sha256sums(out, names)


def cmd_train(a) -> int:
    selection = json.loads(a.selection.read_text()) if a.selection else None
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    args = build_cmd(a.arm, a.prep, a.model_dir, out, a.device, selection, a.steps, a.batch_target_tokens,
                     a.save_every, a.grad_checkpointing)
    log = out / "train.log"
    rec = {"arm": a.arm, "spec": arm_args(a.arm, selection), "train_args": args, "calls": []}
    if a.kill_after_state_step:
        if not a.save_every or a.kill_after_state_step % a.save_every:
            raise SystemExit("--kill-after-state-step must be a multiple of --save-every")
        r1 = C.run([C.PY, str(Path(__file__).resolve()), "shim", "--kill-after-state-step",
                    str(a.kill_after_state_step), "--", *args], log, check=False)
        rec["calls"].append({**r1, "role": "killed"})
        if r1["rc"] != KILL_CODE or not (out / "train_state.pt").is_file():
            raise SystemExit(f"kill shim: expected exit {KILL_CODE} with a state file, got {r1['rc']}")
        n_lines = len(log.read_text().splitlines())
        r2 = C.run([C.PY, str(TRAIN_PY), *args], log, check=False)
        rec["calls"].append({**r2, "role": "resumed"})
        tail = log.read_text().splitlines()[n_lines:]
        rec["resumed_from_step"] = next((json.loads(x)["resumed_from_step"] for x in tail
                                         if x.startswith('{"resumed_from_step"')), None)
        if r2["rc"] != 0:
            raise SystemExit(f"resumed call exited {r2['rc']}")
    else:
        r = C.run([C.PY, str(TRAIN_PY), *args], log, check=False)
        rec["calls"].append(r)
        if r["rc"] != 0:
            C.write_json(out / "arm_run.json", rec)
            raise SystemExit(f"train.py exited {r['rc']} (see {log})")
    write_arm_sums(out)
    C.write_json(out / "arm_run.json", rec)
    print(json.dumps({"arm": a.arm, "done": True, "resumed_from_step": rec.get("resumed_from_step"),
                      "seconds": sum(c["seconds"] for c in rec["calls"])}))
    return 0


def cmd_restore(a) -> int:
    """Fresh process: the saved folder's state hash, its file hash against SHA256SUMS, and evaluate.py's own NLL sum."""
    import torch  # noqa: PLC0415

    ev = C.load_module("g10_bench_evaluate_reh", C.TEAM / "sft" / "bench" / "evaluate.py")
    bench = C.load_module("g10_bench_train", C.TEAM / "sft" / "bench" / "train.py")
    rep = json.loads((a.arm_dir / "train_report.json").read_text())
    if a.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = ev.load_model(str(a.arm_dir / "model"), None, a.device)
    state = bench.state_sha256(model)
    bad = C.check_sha256sums(a.arm_dir)
    rows = ev.load_eval_rows(a.split_file)
    nll = ev.target_bpb(model, rows, a.device, a.token_budget)
    res = {"arm_dir": a.arm_dir.name, "state_sha256": state, "saved_state_sha256": rep["saved_state_sha256"],
           "state_equal": state == rep["saved_state_sha256"], "sha256sums_bad": bad,
           "model_safetensors_sha256": C.sha256_file(a.arm_dir / "model" / "model.safetensors"),
           "nll_nats": nll["nll_nats"], "target_tokens": nll["target_tokens"],
           "split_file_sha256": C.sha256_file(a.split_file), "device": a.device, "token_budget": a.token_budget,
           "pass": state == rep["saved_state_sha256"] and not bad}
    C.write_json(a.out, res)
    print(json.dumps({k: res[k] for k in ("arm_dir", "state_equal", "sha256sums_bad", "pass")}))
    return 0 if res["pass"] else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "shim":
        i = argv.index("--")
        k = int(argv[argv.index("--kill-after-state-step") + 1])
        shim(k, argv[i + 1:])
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--prep", type=Path, required=True)
    t.add_argument("--model-dir", type=Path, required=True)
    t.add_argument("--arm", choices=sorted(a for a in C.ARMS if C.ARMS[a]["method"]), required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--device", default="cuda")
    t.add_argument("--selection", type=Path)
    t.add_argument("--steps", type=int)
    t.add_argument("--batch-target-tokens", type=int)
    t.add_argument("--save-every", type=int, default=0)
    t.add_argument("--kill-after-state-step", type=int, default=0)
    t.add_argument("--grad-checkpointing", action="store_true")
    r = sub.add_parser("restore-check")
    r.add_argument("--arm-dir", type=Path, required=True)
    r.add_argument("--split-file", type=Path, required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--token-budget", type=int, default=8192)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return cmd_train(a) if a.cmd == "train" else cmd_restore(a)


if __name__ == "__main__":
    raise SystemExit(main())
