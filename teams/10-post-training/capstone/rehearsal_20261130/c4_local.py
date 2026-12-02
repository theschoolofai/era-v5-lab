"""C-C4 rerun without private inputs: router freeze under RL on Team 5's dryrun2 arm (kas_v2, live router_bias, DT keep mask).

    python c4_local.py --out OUT --device cuda [--rule even --lr 1e-3]   # Part C's recipe (control)
    python c4_local.py --out OUT --device cuda --seed 7                  # second seed
    python c4_local.py --out OUT --device cuda --router-trainable-control  # negative control: must fail

Why: Part C's C-C4 failed on its update-count condition only (3/40 CPU, 5/40 GPU optimizer updates). The toy task
saturated (held-out reward 1.0 by step 10; 612 of 640 groups all-one) and objective_v1 drops equal-reward groups, so
the router freeze was tested under 5 updates, not 40. This script reruns the same RL call with the same check, so the
freeze is tested under at least 0.75 x 40 updates.

What differs from Part C (all recorded in OUT/c4_summary.json):
  model      Team 5's LanguageModel built in-process from configs/arms/dryrun2.yaml (head_mode kas_v2, bias_gamma
             0.001), shrunk; random init with rl-loop/train.py's seeded stand-in KE2 code table, not 40 steps of
             train_week2.py on private pre-training rows (no p1536 tokenizer, byte table or rows on this machine).
  router_bias seeded uniform in [-0.04, 0.04] per layer (Part C's trained bias had max |bias| 0.04000), so the bias is
             live and a frozen-bias failure would show.
  DT mask    the bottom 1% |w| of every g5_gate tensor is deleted (set to exact 0) and written as a keep mask in
             dt/mask.py's packbits+zlib format; Part C's mask came from a DT SFT arm.
  sampler    train.py's default batched sampler (g5_batch is for model.kind team5_adapter only); it draws the
             rollouts, it does not touch the router or the mask.
  task / lr  set on the command line; the defaults are Part C's (rule even, lr 1e-3).
Everything else is Part C's: reh_common.PARTC rl_train (40 steps, 16 prompts x k 8, max_new 2, g5_batch, state_every 10),
objective_v1 from task11_code_canary.yaml, keep_zero enforce false, one pause at step 20 and a resume from rl_state.
OUT/c4_summary.json carries FIXTURE_SMOKE_NOT_A_RESULT (train.py's kind team5 writes no label in rl/summary.json): mechanics only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reh_common as C  # noqa: E402  (not "common": that name is Team 7's package)

RL_LOOP = C.TEAM / "rl-loop"
GATE_RX = re.compile(r"blocks\.\d+\.moe\.(experts|shared)\.\d+\.gate")  # dt/mask.py TARGETS["g5_gate"]
MODEL = {"kind": "team5", "arm": "configs/arms/dryrun2.yaml", "resolution": "configs/small/smoke_resolution.yaml",
         "overrides": {"vocab_size": 131072, "n_embd": 64, "n_layer": 2, "n_head": 4, "n_kv_head": 2, "block_size": 16,
                       "mtp": False, "mtp_weight": 0.0,
                       "moe": {"num_experts": 16, "top_k": 2, "num_shared": 1, "ffn_hidden": 64}}}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_init(out: Path, seed: int, delete_frac: float) -> dict:
    """Seeded Team 5 model -> init_state safetensors + DT keep mask; returns what was built."""
    sys.path.insert(0, str(RL_LOOP))
    import train  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415
    spec_path = Path(C.TEAM.parents[0] / "05-architecture" / MODEL["arm"])
    torch.manual_seed(seed)
    policy, _ = train.build_model(copy.deepcopy(MODEL), "cpu")
    model = policy.model
    gen = torch.Generator().manual_seed(seed)
    bias = {}
    for name, buf in model.named_buffers():
        if name.endswith("router_bias"):
            buf.copy_((torch.rand(buf.shape, generator=gen) * 0.08 - 0.04).to(buf.dtype))
            bias[name] = {"nonzero": int((buf != 0).sum()), "max_abs": round(float(buf.abs().max()), 5)}
    if not bias:
        raise SystemExit("STOP: the dryrun2 arm built no router_bias buffer")
    keep, deleted, masked = {}, 0, 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not GATE_RX.search(name) or p.ndim != 2:
                continue
            k = max(1, int(delete_frac * p.numel()))
            cut = p.abs().flatten().kthvalue(k).values
            m = p.abs() > cut  # True = keep
            p[~m] = 0.0
            keep[name] = m.cpu()
            deleted += int((~m).sum())
            masked += p.numel()
    if not keep:
        raise SystemExit("STOP: no g5_gate tensor matched")
    sys.path.insert(0, str(C.TEAM / "dt"))
    import mask as dt_mask  # noqa: PLC0415
    blob, meta = dt_mask.pack_masks(keep)
    (out / "dt_keep_masks.bin").write_bytes(blob)
    (out / "dt_keep_masks.bin.json").write_text(json.dumps(meta, sort_keys=True))
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(out / "model.safetensors"))
    return {"arm": str(spec_path.relative_to(C.REPO)), "params": sum(p.numel() for p in model.parameters()),
            "router_bias": bias, "dt": {"masked_entries": masked, "deleted": deleted,
                                        "deleted_share": round(deleted / masked, 6), "tensors": len(keep)}}


def rl_cfg(out: Path, device: str, rule: str, lr: float, pause: int | None, router_trainable: bool = False) -> dict:
    tpl = yaml.safe_load((RL_LOOP / "config" / "task11_code_canary.yaml").read_text())
    tpl.update(device=device, out_dir=str(out / "rl"), seed=1)
    tpl["model"] = {**copy.deepcopy(MODEL), "init_state": str(out / "model.safetensors"),
                    "init_state_sha256": sha256(out / "model.safetensors")}
    tpl["task"] = {**C.PARTC["rl_task"], "rule": rule}
    t = tpl["train"]
    for k in ("screen", "reward_pool", "reward_workers", "deadline_unix"):
        t.pop(k, None)
    t.update(C.PARTC["rl_train"])
    t.pop("sampler", None)  # g5_batch needs model.kind team5_adapter; kind team5 uses train.py's default batched sampler
    t.pop("sampler_max_rows", None)
    t.update(lr=lr, state_dir=str(out / "rl" / "rl_state"),
             keep_zero={"path": str(out / "dt_keep_masks.bin"), "sha256": sha256(out / "dt_keep_masks.bin"),
                        "metadata_sha256": sha256(out / "dt_keep_masks.bin.json"), "enforce": False})
    if router_trainable:  # negative control: the check must fail when the router is allowed to train
        t["router_trainable"] = True
    if not device.startswith("cuda"):
        t.pop("autocast", None)
    if pause:
        t["max_steps_this_call"] = pause
    return tpl


def c4(smoke: dict) -> dict:
    """collect.py's C-C4 condition, verbatim in meaning."""
    obj, kz = smoke.get("objective") or {}, smoke.get("keep_zero") or {}
    parts = {
        "router_checksum_equal": smoke.get("router_checksum_before") == smoke.get("router_checksum_after"),
        "router_unchanged": bool(smoke.get("router_unchanged")),
        "router_bias_unchanged": bool(smoke.get("router_bias_unchanged")),
        "max_deleted_nonzero_0": kz.get("max_deleted_nonzero") == 0,
        "deleted_at_start_gt_0": kz.get("deleted_at_start", 0) > 0,
        "updates_ge_75pct": obj.get("steps_with_optimizer_update", 0) >= 0.75 * (smoke.get("steps") or 40),
        "resumed_at_pause": smoke.get("resumed_from_step") == C.PARTC["rl_pause_at"],
    }
    return {"pass": all(parts.values()), "parts": parts,
            "steps_with_optimizer_update": obj.get("steps_with_optimizer_update"), "steps": smoke.get("steps"),
            "group_kinds_total": obj.get("group_kinds_total"), "heldout_curve": smoke.get("heldout_curve"),
            "resumed_from_step": smoke.get("resumed_from_step"), "keep_zero": {k: kz.get(k) for k in (
                "deleted_at_start", "max_deleted_nonzero", "deleted_zero_end")}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rule", default=C.PARTC["rl_task"]["rule"], choices=("even", "parity", "exact"))
    ap.add_argument("--lr", type=float, default=C.PARTC["rl_train"]["lr"])
    ap.add_argument("--seed", type=int, default=1130)
    ap.add_argument("--delete-frac", type=float, default=0.01)
    ap.add_argument("--router-trainable-control", action="store_true",
                    help="negative control: train the router; C-C4 must fail")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    built = build_init(a.out, a.seed, a.delete_frac)
    calls = []
    for name, pause in (("config_call1.yaml", C.PARTC["rl_pause_at"]), ("config.yaml", None)):
        cfg = rl_cfg(a.out, a.device, a.rule, a.lr, pause, a.router_trainable_control)
        (a.out / name).write_text(yaml.safe_dump(cfg, sort_keys=False))
        with open(a.out / "train.log", "a", encoding="utf-8") as log:
            rc = subprocess.run([sys.executable, str(RL_LOOP / "train.py"), "--config", str(a.out / name)],
                                stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        calls.append({"config": name, "rc": rc})
    smoke = json.loads((a.out / "rl" / "summary.json").read_text())
    res = {"label": "FIXTURE_SMOKE_NOT_A_RESULT", "device": a.device,
           "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
           "rule": a.rule, "lr": a.lr, "seed": a.seed, "router_trainable_control": a.router_trainable_control, "calls": calls, "built": built, "C-C4": c4(smoke)}
    (a.out / "c4_summary.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps({"C-C4": res["C-C4"]["pass"], "parts": res["C-C4"]["parts"],
                      "updates": res["C-C4"]["steps_with_optimizer_update"]}))
    return 0 if all(c["rc"] in (0, 4) for c in calls) else 1


if __name__ == "__main__":
    raise SystemExit(main())
