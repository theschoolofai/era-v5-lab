"""The keep canary between Team 10's HF SFT bench and the RL loop (prereg 5.5 item 1, defect B1), and the regrowth
counter (C-B5, C-B6).

    python canary.py export --arm-dir W/sft/A5 --out W/keep_canary/dt
    python canary.py verify --canary W/keep_canary/dt [--report W/sft/A5/train_report.json] --out verify.json
    python canary.py count-regrown --canary W/keep_canary/dt --weights <state.pt | trainable.pt | model dir> --out c.json

export copies, byte for byte, model/model.safetensors, dt_mask.bin as dt_keep_masks.bin and dt_mask.json as
dt_keep_masks.bin.json (the pair rl-loop/keep_zero.py reads), and writes SHA256SUMS in shasum format.
count-regrown: per masked tensor one boolean reduction kept on the device; one host read for the whole file.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reh_common as C  # noqa: E402  (not "common": that name is Team 7's package)

FILES = ("model.safetensors", "dt_keep_masks.bin", "dt_keep_masks.bin.json")


def export(arm_dir: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    pairs = {"model.safetensors": arm_dir / "model" / "model.safetensors", "dt_keep_masks.bin": arm_dir / "dt_mask.bin",
             "dt_keep_masks.bin.json": arm_dir / "dt_mask.json"}
    for dst, src in pairs.items():
        if not src.is_file():
            raise SystemExit(f"canary export: {src} is missing")
        shutil.copyfile(src, out / dst)
    C.write_sha256sums(out, list(FILES))
    same = {d: C.sha256_file(out / d) == C.sha256_file(s) for d, s in pairs.items()}
    return {"files": {d: C.sha256_file(out / d) for d in FILES}, "byte_identical_to_bench": same}


def load_masks(canary: Path):
    kz = C.load_module("g10_keep_zero_reh", C.TEAM / "rl-loop" / "keep_zero.py")
    return kz.load_masks_with_digests(canary / "dt_keep_masks.bin")


def load_weights(path: Path, names: list[str], device: str = "cpu") -> dict:
    """{name: tensor} for the masked names, from a model folder or .safetensors file (Hugging Face or Team 5), an RL
    state file (payload['trainable']) or a save_trainable file."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.safetensors"))
    elif path.suffix == ".safetensors":
        files = [path]
    else:
        files = []
    if files:
        out = {}
        for f in files:
            with safe_open(str(f), "pt", device=device) as sf:
                for k in sf.keys():
                    if k in names:
                        out[k] = sf.get_tensor(k)
        return out
    obj = torch.load(path, map_location=device, weights_only=False)
    if isinstance(obj, dict) and "trainable" in obj and isinstance(obj["trainable"], dict):
        obj = obj["trainable"]
    return {k: v for k, v in obj.items() if k in names}


def verify(canary: Path, report: Path | None = None) -> dict:
    """Fresh-process check of an exported canary; every failure is listed (pass only when the list is empty)."""
    from safetensors import safe_open  # noqa: PLC0415

    fails = []
    if not (canary / "SHA256SUMS").is_file():
        return {"pass": False, "failures": ["SHA256SUMS missing"]}
    bad = C.check_sha256sums(canary)
    if bad:
        fails.append(f"SHA256SUMS mismatch: {bad}")
    if not (canary / "dt_keep_masks.bin.json").is_file():
        return {"pass": False, "failures": fails + ["dt_keep_masks.bin.json missing"]}
    masks, digests = load_masks(canary)
    with safe_open(str(canary / "model.safetensors"), "pt") as sf:
        shapes = {k: tuple(sf.get_slice(k).get_shape()) for k in sf.keys()}
    missing = [n for n in masks if n not in shapes]
    wrong = [n for n in masks if n in shapes and tuple(masks[n].shape) != shapes[n]]
    if missing:
        fails.append(f"{len(missing)} mask names are not tensors of the model, e.g. {missing[:2]}")
    if wrong:
        fails.append(f"{len(wrong)} mask shapes differ from the tensors, e.g. {wrong[:2]}")
    deleted = sum(int((~m).sum()) for m in masks.values())
    nonzero = None
    if not missing and not wrong:
        w = load_weights(canary / "model.safetensors", list(masks))
        nonzero = count(masks, w)["deleted_nonzero"]
        if nonzero:
            fails.append(f"{nonzero} deleted entries are not exactly 0")
    rec = {"layers": len(masks), "masked_entries": sum(m.numel() for m in masks.values()), "deleted": deleted,
           "deleted_nonzero": nonzero, **digests}
    if report is not None:
        rep = json.loads(Path(report).read_text())
        want = (rep.get("method", {}).get("deletion_final") or {}).get("deleted")
        if want is None:
            want = (rep.get("method", {}).get("keep_masks") or {}).get("deleted_final")
        rec["report_deleted"] = want
        if want != deleted:
            fails.append(f"deleted {deleted} != report {want}")
    if deleted == 0:
        fails.append("no entry is deleted (vacuous canary)")
    return {**rec, "pass": not fails, "failures": fails}


def count(masks: dict, weights: dict, reference: dict | None = None) -> dict:
    """Vectorised: per tensor one reduction on its device, summed into device scalars, one host read at the end."""
    import torch  # noqa: PLC0415

    absent = [n for n in masks if n not in weights]
    if absent:
        raise ValueError(f"{len(absent)} masked tensors are not in the weights, e.g. {absent[:2]}")
    dev = next(iter(weights.values())).device
    regrown = torch.zeros((), dtype=torch.long, device=dev)
    kept_changed = torch.zeros((), dtype=torch.long, device=dev)
    kept = torch.zeros((), dtype=torch.long, device=dev)
    for n, k in masks.items():
        w = weights[n]
        k = k.to(w.device)
        regrown += ((w != 0) & ~k).sum()
        if reference is not None:
            kept_changed += ((w != reference[n].to(w.device)) & k).sum()
            kept += k.sum()
    vals = torch.stack([regrown, kept_changed, kept]).cpu().tolist()
    out = {"deleted_nonzero": int(vals[0]), "tensors": len(masks)}
    if reference is not None:
        out.update(kept_changed=int(vals[1]), kept=int(vals[2]),
                   kept_changed_share=vals[1] / vals[2] if vals[2] else None)
    return out


def count_loop(masks: dict, weights: dict) -> int:
    """Reference (slow): one host read per tensor and per row. Kept for the matched timing and as a test oracle."""
    total = 0
    for n, k in masks.items():
        w = weights[n]
        k = k.to(w.device)
        for r in range(w.shape[0]):
            total += int(((w[r] != 0) & ~k[r]).sum().item())
    return total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--arm-dir", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--canary", type=Path, required=True)
    v.add_argument("--report", type=Path)
    v.add_argument("--out", type=Path)
    c = sub.add_parser("count-regrown")
    c.add_argument("--canary", type=Path, required=True)
    c.add_argument("--weights", type=Path, required=True)
    c.add_argument("--device", default="cpu")
    c.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "export":
        res = export(a.arm_dir, a.out)
        C.write_json(a.out.parent / f"{a.out.name}.export.json", res)
    elif a.cmd == "verify":
        res = verify(a.canary, a.report)
    else:
        masks, digests = load_masks(a.canary)
        w = load_weights(a.weights, list(masks), a.device)
        ref = load_weights(a.canary / "model.safetensors", list(masks), a.device)
        res = {"weights": a.weights.name, **count(masks, w, ref), **digests}
    if a.cmd != "export" and getattr(a, "out", None):
        C.write_json(a.out, res)
    print(json.dumps(res))
    return 0 if res.get("pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
