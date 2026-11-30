import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _detach_state_dict_to_cpu(obj: Any) -> Any:
    """Recursively detach tensors and move copies to CPU for safe staging."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu").contiguous()
    if isinstance(obj, dict):
        return {k: _detach_state_dict_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        converted = [_detach_state_dict_to_cpu(v) for v in obj]
        return tuple(converted) if isinstance(obj, tuple) else converted
    return obj


def capture_rng_states(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Capture Python, NumPy, CPU Torch, and local CUDA RNG states."""
    import random

    rng: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
        rng["cuda_device_index"] = idx
        rng["torch_cuda"] = torch.cuda.get_rng_state(idx)
    return rng


def restore_rng_states(rng: Dict[str, Any]) -> None:
    """Restore Python, NumPy, CPU Torch, and local CUDA RNG states."""
    import random

    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "torch_cpu" in rng:
        torch.set_rng_state(rng["torch_cpu"].cpu())
    if "torch_cuda" in rng and torch.cuda.is_available():
        idx = rng.get("cuda_device_index", torch.cuda.current_device())
        torch.cuda.set_rng_state(rng["torch_cuda"].cpu(), device=idx)


def save_rank_shard(
    shard_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: Optional[Any],
    ledger_state: Dict[str, Any],
    device: Optional[torch.device] = None,
) -> str:
    """Serialize rank state to a binary shard file and return its sha256 hex digest."""
    payload: Dict[str, Any] = {
        "model": _detach_state_dict_to_cpu(model.state_dict()),
        "optimizer": _detach_state_dict_to_cpu(optimizer.state_dict()),
        "scheduler": _detach_state_dict_to_cpu(scheduler.state_dict()) if scheduler is not None else None,
        "scaler": _detach_state_dict_to_cpu(scaler.state_dict()) if scaler is not None else None,
        "rng": capture_rng_states(device=device),
        "ledger": ledger_state,
    }

    buf = io.BytesIO()
    torch.save(payload, buf)
    raw_bytes = buf.getvalue()

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.with_suffix(shard_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(raw_bytes)
        f.flush()
    tmp_path.replace(shard_path)

    return sha256_bytes(raw_bytes)


def load_rank_shard(
    shard_path: Path,
    expected_sha256: Optional[str],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    scaler: Optional[Any],
    device: torch.device,
    strict: bool = True,
) -> Dict[str, Any]:
    """Verify shard checksum, strictly load model/optimizer/RNG state, and return ledger state."""
    if expected_sha256 is not None:
        actual_sha = sha256_file(shard_path)
        if actual_sha != expected_sha256:
            raise ValueError(f"Shard checksum mismatch for {shard_path}: expected {expected_sha256}, got {actual_sha}")

    payload = torch.load(shard_path, map_location="cpu", weights_only=False)

    load_res = model.load_state_dict(payload["model"], strict=strict)
    if strict and (load_res.missing_keys or load_res.unexpected_keys):
        raise RuntimeError(
            f"Strict model load mismatch: missing={load_res.missing_keys}, unexpected={load_res.unexpected_keys}"
        )

    optimizer.load_state_dict(payload["optimizer"])
    # Ensure optimizer tensor states sit on the target training device
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device=device, non_blocking=True)

    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])

    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])

    if payload.get("rng") is not None:
        restore_rng_states(payload["rng"])

    return payload.get("ledger", {})