#!/usr/bin/env python3
"""C-C4 (router freeze under RL) on TSAI's real dry run 2 checkpoint (dryrun2-1234, step 1,221).

Same RL call and C-C4 condition as teams/10-post-training/capstone/rehearsal_20261130/c4_local.py (Part C recipe:
40 steps, 16 prompts x k 8, max_new 2, objective_v1, keep_zero enforce false, pause at 20 and resume). Differences:
  model       Team 5 LanguageModel built from the checkpoint manifest's model config (8 layers, n_embd 512, 16 experts
              top-2 + 1 shared, kas_v2), loaded strictly from model.safetensors exported by Team 12's
              export_dryrun2_checkpoint.py (G5 model hash 8d1600b2... checked there and again here)
  router_bias the checkpoint's own learned values (not seeded)
  DT mask     bottom delete_frac |w| of every g5_gate tensor, as c4_local.py (no DT SFT arm on this machine)

TSAI shared checkpoint.pt, manifest.json and summary.json by a time-limited link (2 Dec); no weights are committed.
Check them against TSAI's sha256.txt, then export with Team 12's script (teams/12-quantization/scripts/, #1220):

    sha256sum -c sha256.txt
    python export_dryrun2_checkpoint.py --checkpoint checkpoint.pt --out model.safetensors \
        --expect-sha 8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47
    python c4_real.py --weights model.safetensors --manifest manifest.json --out OUT [--rule parity] [--seed 7] \
        [--router-trainable-control]

The model needs rl-loop/train.py's model.ke_table init_state (the code table comes from the checkpoint).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

C4_PATH = Path(__file__).resolve().parent / "c4_local.py"
EXPECT = "8d1600b278a3d8e15c3d7af408a86e7c47acd987a899bf5eeee6b2c72192eb47"


def model_hash(sd) -> str:  # G5 model_hash (same bytes as Team 12's export script)
    h = hashlib.sha256()
    for name, value in sorted(sd.items()):
        h.update(name.encode()); h.update(str(value.dtype).encode()); h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1130)
    ap.add_argument("--delete-frac", type=float, default=0.01)
    ap.add_argument("--rule", default="even", choices=("even", "parity", "exact"))
    ap.add_argument("--rl-seed", type=int, default=1, help="train.py seed (c4_local.py fixes it at 1); --seed only seeds the model build, which loads the checkpoint")
    ap.add_argument("--router-trainable-control", action="store_true")
    a = ap.parse_args(argv)

    spec = importlib.util.spec_from_file_location("c4_local", C4_PATH)
    c4l = importlib.util.module_from_spec(spec)
    sys.modules["c4_local"] = c4l
    spec.loader.exec_module(c4l)
    mcfg = json.loads(a.manifest.read_text())["config"]["model"]
    c4l.MODEL["overrides"] = copy.deepcopy(mcfg)
    c4l.MODEL["ke_table"] = "init_state"
    c4l.MODEL["init_state"] = str(a.weights)  # build_init needs it to size the table; rl_cfg points it at the masked copy

    from safetensors.torch import load_file, save_file
    sd_in = load_file(str(a.weights))
    got = model_hash(sd_in)
    if got != EXPECT:
        raise SystemExit(f"STOP: model hash {got} != {EXPECT}")

    def build_init(out: Path, seed: int, delete_frac: float) -> dict:
        sys.path.insert(0, str(c4l.RL_LOOP))
        import train  # noqa: PLC0415
        torch.manual_seed(seed)
        policy, _ = train.build_model(copy.deepcopy(c4l.MODEL), "cpu")
        model = policy.model
        missing, unexpected = model.load_state_dict(sd_in, strict=False)
        if missing or unexpected:
            raise SystemExit(f"STOP: state dict mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
        if model_hash(model.state_dict()) != EXPECT:
            raise SystemExit("STOP: the loaded model's hash differs from the checkpoint's")
        bias = {n: {"nonzero": int((b != 0).sum()), "max_abs": round(float(b.abs().max()), 5)}
                for n, b in model.named_buffers() if n.endswith("router_bias")}
        if not bias:
            raise SystemExit("STOP: no router_bias buffer")
        keep, deleted, masked = {}, 0, 0
        with torch.no_grad():
            for name, p in model.named_parameters():
                if not c4l.GATE_RX.search(name) or p.ndim != 2:
                    continue
                k = max(1, int(delete_frac * p.numel()))
                cut = p.abs().flatten().kthvalue(k).values
                m = p.abs() > cut
                p[~m] = 0.0
                keep[name] = m.cpu()
                deleted += int((~m).sum()); masked += p.numel()
        if not keep:
            raise SystemExit("STOP: no g5_gate tensor matched")
        sys.path.insert(0, str(c4l.C.TEAM / "dt"))
        import mask as dt_mask  # noqa: PLC0415
        blob, meta = dt_mask.pack_masks(keep)
        (out / "dt_keep_masks.bin").write_bytes(blob)
        (out / "dt_keep_masks.bin.json").write_text(json.dumps(meta, sort_keys=True))
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
        return {"checkpoint": "dryrun2-1234 step 1221", "model_hash": got, "params": sum(p.numel() for p in model.parameters()),
                "router_bias": {"layers": len(bias), "max_abs": max(v["max_abs"] for v in bias.values()),
                                "nonzero": sum(v["nonzero"] for v in bias.values())},
                "dt": {"masked_entries": masked, "deleted": deleted, "deleted_share": round(deleted / masked, 6),
                       "tensors": len(keep)}}

    c4l.build_init = build_init
    rl_cfg0 = c4l.rl_cfg

    def rl_cfg(*args, **kw):
        cfg = rl_cfg0(*args, **kw)
        cfg["seed"] = a.rl_seed
        return cfg
    c4l.rl_cfg = rl_cfg
    argv2 = ["--out", str(a.out), "--device", a.device, "--seed", str(a.seed), "--delete-frac", str(a.delete_frac), "--rule", a.rule]
    if a.router_trainable_control:
        argv2.append("--router-trainable-control")
    return c4l.main(argv2)


if __name__ == "__main__":
    raise SystemExit(main())
