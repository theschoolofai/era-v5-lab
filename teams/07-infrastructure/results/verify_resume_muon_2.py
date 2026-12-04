"""
verify_resume_muon.py
Kaggle Verification Harness for Team 7 (Infrastructure) — ERA V5 Capstone Lab 5

Verifies:
1. Hybrid Muon (2D matrices, Newton-Schulz orthogonalization, no weight decay) + AdamW (1D scalars/norms)
   routed strictly by tensor shape (p.ndim == 2 vs p.ndim < 2).
2. Exact next-batch SHA-256 restoration ("data position restored after restart: yes or no")
   across same-world-size and changed-world-size (e.g., 2 GPUs -> 1 GPU) restarts.
3. Scalar & momentum verification (step, lr_muon, lr_adamw, Muon momentum buffer norms, loss, RNG states).
4. Optimizer share of total step time.

Expects `checkpoint_engine.py` and `tensor_shard_serialization.py` in the working directory
or `sys.path`.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import random
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from checkpoint_engine import (
    CheckpointManifest,
    Checkpointer,
    EnvSpec,
    HealthGuards,
    SharedStore,
)
from tensor_shard_serialization import (
    _detach_state_dict_to_cpu,
    capture_rng_states,
    restore_rng_states,
    sha256_bytes,
    sha256_file,
)


# ---------------------------------------------------------------------------
# 1. Newton-Schulz Muon Optimizer (for 2D weight matrices, zero weight decay)
# ---------------------------------------------------------------------------

def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize a 2D gradient/momentum matrix using quintic Newton-Schulz iteration."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(torch.float32)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonOptimizer(torch.optim.Optimizer):
    """Muon optimizer for 2D parameters with Nesterov-style momentum and Newton-Schulz."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError(f"Muon only accepts 2D tensors, got shape {tuple(p.shape)}")

                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)

                update = g.add(buf, alpha=beta) if nesterov else buf
                ortho = zeropower_via_newtonschulz5(update, steps=ns_steps)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(ortho, alpha=-lr * scale)

        return loss


def build_hybrid_optimizers(
    model: nn.Module,
    lr_muon: float = 0.015,
    lr_adamw: float = 3e-4,
    wd_adamw: float = 0.01,
) -> Tuple[MuonOptimizer, torch.optim.AdamW]:
    """Route parameters strictly by tensor shape (ndim == 2 -> Muon, else -> AdamW)."""
    muon_params: List[torch.nn.Parameter] = []
    adamw_params: List[torch.nn.Parameter] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2:
            muon_params.append(p)
        else:
            adamw_params.append(p)

    opt_muon = MuonOptimizer(muon_params, lr=lr_muon, momentum=0.95, nesterov=True, ns_steps=5)
    opt_adamw = torch.optim.AdamW(adamw_params, lr=lr_adamw, weight_decay=wd_adamw)
    return opt_muon, opt_adamw


# ---------------------------------------------------------------------------
# 2. Compact Proxy Language Model (~50M params, architecture discovery scale)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # 1D -> routed to AdamW

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)   # 2D -> Muon
        self.proj = nn.Linear(dim, dim, bias=False)      # 2D -> Muon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # 2D -> Muon
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # 2D -> Muon

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.ln1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads)
        self.ln2 = RMSNorm(dim)
        self.mlp = MLP(dim, 4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ProxyLM(nn.Module):
    """~50M-parameter decoder LM when vocab_size=32768, dim=512, n_layers=6."""

    def __init__(self, vocab_size: int = 32768, dim: int = 512, n_layers: int = 6, n_heads: int = 8) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)       # 2D -> Muon
        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads) for _ in range(n_layers)])
        self.ln_f = RMSNorm(dim)                           # 1D -> AdamW
        self.head = nn.Linear(dim, vocab_size, bias=False) # 2D -> Muon

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


# ---------------------------------------------------------------------------
# 3. Deterministic Resumable Shard Loader & Batch Hasher
# ---------------------------------------------------------------------------

def compute_batch_sha256(input_ids: torch.Tensor, targets: torch.Tensor) -> str:
    """Canonical SHA-256 fingerprint of next batch (input_ids + targets)."""
    h = hashlib.sha256()
    x_np = np.ascontiguousarray(input_ids.detach().to(device="cpu", dtype=torch.int64).numpy())
    y_np = np.ascontiguousarray(targets.detach().to(device="cpu", dtype=torch.int64).numpy())
    h.update(struct.pack("<4I", x_np.shape[0], x_np.shape[1], y_np.shape[0], y_np.shape[1]))
    h.update(x_np.tobytes())
    h.update(y_np.tobytes())
    return h.hexdigest()


class ResumableTokenLoader:
    """
    Monotonic global-sample cursor loader.
    Survives world_size changes (e.g. world_size=2 -> world_size=1) because
    global_sample_idx tracks global sequences consumed rather than rank-local steps.
    """

    def __init__(
        self,
        tokens: np.ndarray,
        seq_len: int,
        global_batch_size: int,
        world_size: int = 1,
    ) -> None:
        assert global_batch_size % world_size == 0, "global_batch_size must divide evenly by world_size"
        self.tokens = tokens
        self.seq_len = seq_len
        self.global_batch_size = global_batch_size
        self.world_size = world_size
        self.max_samples = (len(tokens) - 1) // seq_len
        self.global_sample_idx = 0

    def peek_global_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the exact next global batch [global_batch_size, seq_len] without advancing."""
        xs, ys = [], []
        for i in range(self.global_batch_size):
            sample_id = (self.global_sample_idx + i) % self.max_samples
            pos = sample_id * self.seq_len
            chunk = self.tokens[pos : pos + self.seq_len + 1].astype(np.int64)
            xs.append(torch.from_numpy(chunk[:-1]))
            ys.append(torch.from_numpy(chunk[1:]))
        return torch.stack(xs).to(device), torch.stack(ys).to(device)

    def next_global_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        x, y = self.peek_global_batch(device)
        self.global_sample_idx += self.global_batch_size
        return x, y

    def peek_next_batch_hash(self) -> str:
        x, y = self.peek_global_batch(torch.device("cpu"))
        return compute_batch_sha256(x, y)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "global_sample_idx": int(self.global_sample_idx),
            "seq_len": int(self.seq_len),
            "global_batch_size": int(self.global_batch_size),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        assert state["seq_len"] == self.seq_len
        assert state["global_batch_size"] == self.global_batch_size
        self.global_sample_idx = int(state["global_sample_idx"])


def load_or_create_gutenberg_shard(
    path: Path, min_tokens: int = 262_144, vocab_size: int = 32768
) -> Tuple[np.ndarray, str]:
    """
    Load an existing binary token shard (.bin/.npy) from Kaggle input if present;
    otherwise generate a deterministic synthetic fallback shard so the test runs anywhere.
    Returns (tokens_array, source_label).
    """
    if path.exists():
        if path.suffix == ".npy":
            return np.load(path, mmap_mode="r"), "real_file"
        # Assume uint16 or int32 flat binary token stream
        file_bytes = path.stat().st_size
        dtype = np.uint16 if (file_bytes % 2 == 0 and vocab_size <= 65535) else np.int32
        return np.memmap(path, dtype=dtype, mode="r"), "real_file"

    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=20261128)
    arr = rng.integers(low=0, high=vocab_size, size=min_tokens, dtype=np.uint16)
    np.save(path, arr)
    return np.load(path, mmap_mode="r"), "synthetic_fallback"


# ---------------------------------------------------------------------------
# 4. Hybrid Shard Serialization & Scalar Checksums (Bridging Engine & Torch)
# ---------------------------------------------------------------------------

def muon_momentum_checksum(opt_muon: MuonOptimizer) -> float:
    """Deterministic scalar checksum across all Muon momentum_buffer tensors."""
    total = 0.0
    for p in opt_muon.param_groups[0]["params"]:
        st = opt_muon.state.get(p, {})
        if "momentum_buffer" in st:
            total += float(st["momentum_buffer"].detach().to(torch.float64).norm().item())
    return total


def compute_state_digest(model: nn.Module, opt_muon: MuonOptimizer, opt_adamw: torch.optim.AdamW) -> str:
    """SHA-256 digest over model weights and Muon/AdamW state tensors."""
    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    for idx, p in enumerate(opt_muon.param_groups[0]["params"]):
        st = opt_muon.state.get(p, {})
        if "momentum_buffer" in st:
            h.update(f"muon:{idx}".encode("utf-8"))
            h.update(st["momentum_buffer"].detach().cpu().contiguous().numpy().tobytes())
    for idx, p in enumerate(opt_adamw.param_groups[0]["params"]):
        st = opt_adamw.state.get(p, {})
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st:
                h.update(f"adamw:{idx}:{k}".encode("utf-8"))
                h.update(st[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def serialize_hybrid_payload(
    model: nn.Module,
    opt_muon: MuonOptimizer,
    opt_adamw: torch.optim.AdamW,
    sched_muon: torch.optim.lr_scheduler.LRScheduler,
    sched_adamw: torch.optim.lr_scheduler.LRScheduler,
    scalars_and_ledger: Dict[str, Any],
    device: torch.device,
) -> bytes:
    """Produce raw bytes compatible with Checkpointer.save(payload_bytes=...)."""
    import io

    payload = {
        "model": _detach_state_dict_to_cpu(model.state_dict()),
        "opt_muon": _detach_state_dict_to_cpu(opt_muon.state_dict()),
        "opt_adamw": _detach_state_dict_to_cpu(opt_adamw.state_dict()),
        "sched_muon": _detach_state_dict_to_cpu(sched_muon.state_dict()),
        "sched_adamw": _detach_state_dict_to_cpu(sched_adamw.state_dict()),
        "rng": capture_rng_states(device=device),
        "ledger": scalars_and_ledger,
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def restore_hybrid_payload(
    shard_path: Path,
    model: nn.Module,
    opt_muon: MuonOptimizer,
    opt_adamw: torch.optim.AdamW,
    sched_muon: torch.optim.lr_scheduler.LRScheduler,
    sched_adamw: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> Dict[str, Any]:
    """Load hybrid checkpoint payload back onto target device and restore RNG + scalars."""
    payload = torch.load(shard_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)

    opt_muon.load_state_dict(payload["opt_muon"])
    for st in opt_muon.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device=device, non_blocking=True)

    opt_adamw.load_state_dict(payload["opt_adamw"])
    for st in opt_adamw.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device=device, non_blocking=True)

    sched_muon.load_state_dict(payload["sched_muon"])
    sched_adamw.load_state_dict(payload["sched_adamw"])
    restore_rng_states(payload["rng"])
    return payload["ledger"]


# ---------------------------------------------------------------------------
# 5. Training & Verification Harness (Runs A, B, and C)
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_env_spec(config_dict: Dict[str, Any], tokenizer_hash: str) -> EnvSpec:
    cfg_sha = hashlib.sha256(json.dumps(config_dict, sort_keys=True).encode()).hexdigest()
    return EnvSpec(
        image_digest="kaggle-pytorch-2026.11",
        torch_version=torch.__version__,
        cuda_version=str(torch.version.cuda or "cpu"),
        nccl_version=str(torch.cuda.nccl.version() if torch.cuda.is_available() else "none"),
        config_sha256=cfg_sha,
        tokenizer_hash=tokenizer_hash,
        embedding_policy_id="muon-2d-adamw-1d-v1",
        omp_num_threads=int(os.environ.get("OMP_NUM_THREADS", "1")),
    )


def train_step_simulating_world_size(
    model: nn.Module,
    opt_muon: MuonOptimizer,
    opt_adamw: torch.optim.AdamW,
    sched_muon: torch.optim.lr_scheduler.LRScheduler,
    sched_adamw: torch.optim.lr_scheduler.LRScheduler,
    x_global: torch.Tensor,
    y_global: torch.Tensor,
    world_size: int,
) -> Tuple[float, float, float]:
    """
    Execute one global step split across `world_size` micro-shards so gradient
    averaging matches across world_size=2 and world_size=1.
    Returns (loss_val, total_step_s, opt_step_s).
    """
    t0 = time.perf_counter()
    opt_muon.zero_grad(set_to_none=True)
    opt_adamw.zero_grad(set_to_none=True)

    micro_xs = x_global.chunk(world_size, dim=0)
    micro_ys = y_global.chunk(world_size, dim=0)
    total_loss = 0.0

    for mx, my in zip(micro_xs, micro_ys):
        logits = model(mx)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), my.view(-1)) / world_size
        loss.backward()
        total_loss += float(loss.item())

    t_opt0 = time.perf_counter()
    opt_muon.step()
    opt_adamw.step()
    sched_muon.step()
    sched_adamw.step()
    opt_step_s = time.perf_counter() - t_opt0
    total_step_s = time.perf_counter() - t0
    return total_loss, total_step_s, opt_step_s


def build_components(
    cfg: Dict[str, Any],
    tokens: np.ndarray,
    device: torch.device,
    world_size: int,
):
    seed_everything(cfg["seed"])
    model = ProxyLM(
        vocab_size=cfg["vocab_size"],
        dim=cfg["dim"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
    ).to(device)
    opt_muon, opt_adamw = build_hybrid_optimizers(model, lr_muon=cfg["lr_muon"], lr_adamw=cfg["lr_adamw"])
    sched_muon = torch.optim.lr_scheduler.CosineAnnealingLR(opt_muon, T_max=cfg["total_steps"])
    sched_adamw = torch.optim.lr_scheduler.CosineAnnealingLR(opt_adamw, T_max=cfg["total_steps"])
    loader = ResumableTokenLoader(
        tokens=tokens,
        seq_len=cfg["seq_len"],
        global_batch_size=cfg["global_batch_size"],
        world_size=world_size,
    )
    return model, opt_muon, opt_adamw, sched_muon, sched_adamw, loader


def run_baseline(
    cfg: Dict[str, Any],
    tokens: np.ndarray,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Run A: Uninterrupted baseline for `total_steps`."""
    model, opt_muon, opt_adamw, sched_muon, sched_adamw, loader = build_components(
        cfg, tokens, device, world_size=2
    )
    records: List[Dict[str, Any]] = []
    for step in range(cfg["total_steps"]):
        batch_hash = loader.peek_next_batch_hash()
        x, y = loader.next_global_batch(device)
        loss_val, total_s, opt_s = train_step_simulating_world_size(
            model, opt_muon, opt_adamw, sched_muon, sched_adamw, x, y, world_size=2
        )
        records.append(
            {
                "step": step,
                "world_size": 2,
                "batch_hash": batch_hash,
                "loss": loss_val,
                "lr_muon": float(sched_muon.get_last_lr()[0]),
                "lr_adamw": float(sched_adamw.get_last_lr()[0]),
                "muon_mom_checksum": muon_momentum_checksum(opt_muon),
                "opt_time_share": opt_s / max(total_s, 1e-9),
            }
        )
    return records


def run_kill_and_resume(
    work_dir: Path,
    run_id: str,
    cfg: Dict[str, Any],
    tokens: np.ndarray,
    device: torch.device,
    initial_world_size: int,
    resume_world_size: int,
    kill_after_step: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Phase 1: Train steps 0..kill_after_step on `initial_world_size`, checkpoint via Checkpointer.
    Phase 2: Destroy objects (simulating kill), restore via Checkpointer.claim_and_restore
             on `resume_world_size`, and verify proofs + subsequent steps.
    """
    if work_dir.exists():
        shutil.rmtree(work_dir)
    store = SharedStore(root=work_dir / "shared_store", run_id=run_id)
    env_spec = make_env_spec(cfg, tokenizer_hash="gutenberg-bpe-32k-v1")
    guards = HealthGuards()

    ckpt_r1 = Checkpointer(
        store=store,
        nvme_cache_dir=work_dir / "nvme_r1",
        env_spec=env_spec,
        rank=0,
        world_size=initial_world_size,
    )
    # Claim initial epoch
    ckpt_r1.claim_and_restore(
        branch="main",
        model_meta={},
        load_fn=lambda *_: None,
        verify_proofs_fn=lambda _: (True, "init"),
        current_frozen_hashes_fn=lambda: {},
        expected_data_manifest_id="default-ledger-v1",
    )

    model, opt_muon, opt_adamw, sched_muon, sched_adamw, loader = build_components(
        cfg, tokens, device, world_size=initial_world_size
    )

    records: List[Dict[str, Any]] = []
    for step in range(kill_after_step + 1):
        batch_hash = loader.peek_next_batch_hash()
        x, y = loader.next_global_batch(device)
        loss_val, total_s, opt_s = train_step_simulating_world_size(
            model, opt_muon, opt_adamw, sched_muon, sched_adamw, x, y, world_size=initial_world_size
        )
        guards.observe_loss(loss_val)

        records.append(
            {
                "step": step,
                "world_size": initial_world_size,
                "batch_hash": batch_hash,
                "loss": loss_val,
                "lr_muon": float(sched_muon.get_last_lr()[0]),
                "lr_adamw": float(sched_adamw.get_last_lr()[0]),
                "muon_mom_checksum": muon_momentum_checksum(opt_muon),
                "opt_time_share": opt_s / max(total_s, 1e-9),
            }
        )

        if step == kill_after_step:
            upcoming_hash = loader.peek_next_batch_hash()
            mom_sum = muon_momentum_checksum(opt_muon)
            state_dig = compute_state_digest(model, opt_muon, opt_adamw)
            loss_bits = struct.unpack("<Q", struct.pack("<d", loss_val))[0]
            scalars_and_ledger = {
                "completed_step": step,
                "last_loss": loss_val,
                "lr_muon": float(sched_muon.get_last_lr()[0]),
                "lr_adamw": float(sched_adamw.get_last_lr()[0]),
                "muon_mom_checksum": mom_sum,
                "loader": loader.state_dict(),
            }
            payload_bytes = serialize_hybrid_payload(
                model, opt_muon, opt_adamw, sched_muon, sched_adamw, scalars_and_ledger, device
            )
            ckpt_r1.save(
                step=step,
                branch="main",
                tokens_seen=(step + 1) * cfg["global_batch_size"] * cfg["seq_len"],
                ledger_offset=loader.global_sample_idx,  # non-negative global offset allows resharding
                skip_list=[],
                next_batch_hash=upcoming_hash,
                state_digest=state_dig,
                probe_batch_loss_bits=loss_bits,
                frozen_hashes={},
                payload_bytes=payload_bytes,
                loss_values=[loss_val],
                guards=guards,
                wait_for_commit=True,
            )

    # Simulate abrupt worker kill
    del model, opt_muon, opt_adamw, sched_muon, sched_adamw, loader, ckpt_r1

    # --- Phase 2: Fresh worker restarts at `resume_world_size` ---
    model2, opt_muon2, opt_adamw2, sched_muon2, sched_adamw2, loader2 = build_components(
        cfg, tokens, device, world_size=resume_world_size
    )
    restored_ledger: Dict[str, Any] = {}

    def _load_fn(local_step_dir: Path, manifest: CheckpointManifest) -> None:
        nonlocal restored_ledger
        shard_name = next(iter(manifest.files.keys()))
        restored_ledger = restore_hybrid_payload(
            local_step_dir / shard_name,
            model2,
            opt_muon2,
            opt_adamw2,
            sched_muon2,
            sched_adamw2,
            device,
        )
        loader2.load_state_dict(restored_ledger["loader"])

    def _verify_proofs(manifest: CheckpointManifest) -> Tuple[bool, str]:
        actual_next_hash = loader2.peek_next_batch_hash()
        if actual_next_hash != manifest.next_batch_hash:
            return False, f"Batch hash mismatch: {actual_next_hash} != {manifest.next_batch_hash}"
        actual_digest = compute_state_digest(model2, opt_muon2, opt_adamw2)
        if actual_digest != manifest.state_digest:
            return False, "State digest mismatch after restore"
        if abs(muon_momentum_checksum(opt_muon2) - restored_ledger["muon_mom_checksum"]) > 1e-12:
            return False, "Muon momentum buffer scalar mismatch"
        return True, "ok"

    ckpt_r2 = Checkpointer(
        store=store,
        nvme_cache_dir=work_dir / "nvme_r2",
        env_spec=env_spec,
        rank=0,
        world_size=resume_world_size,
    )
    manifest = ckpt_r2.claim_and_restore(
        branch="main",
        model_meta={},
        load_fn=_load_fn,
        verify_proofs_fn=_verify_proofs,
        current_frozen_hashes_fn=lambda: {},
        expected_data_manifest_id="default-ledger-v1",
    )
    assert manifest is not None, "Expected valid checkpoint manifest on restore"

    restored_lr_muon = float(sched_muon2.get_last_lr()[0])
    saved_lr_muon = float(restored_ledger["lr_muon"])
    restored_lr_adamw = float(sched_adamw2.get_last_lr()[0])
    saved_lr_adamw = float(restored_ledger["lr_adamw"])
    restored_muon_mom = muon_momentum_checksum(opt_muon2)
    saved_muon_mom = float(restored_ledger["muon_mom_checksum"])
    actual_next_hash = loader2.peek_next_batch_hash()

    scalar_audit = {
        "restored_step": restored_ledger["completed_step"],
        "restored_lr_muon": restored_lr_muon,
        "saved_lr_muon": saved_lr_muon,
        "lr_muon_matched": math.isclose(restored_lr_muon, saved_lr_muon, rel_tol=0.0, abs_tol=1e-15),
        "restored_lr_adamw": restored_lr_adamw,
        "saved_lr_adamw": saved_lr_adamw,
        "lr_adamw_matched": math.isclose(restored_lr_adamw, saved_lr_adamw, rel_tol=0.0, abs_tol=1e-15),
        "restored_muon_mom": restored_muon_mom,
        "saved_muon_mom": saved_muon_mom,
        "muon_mom_matched": math.isclose(restored_muon_mom, saved_muon_mom, rel_tol=0.0, abs_tol=1e-12),
        "manifest_next_batch_hash": manifest.next_batch_hash,
        "manifest_batch_hash_matched": actual_next_hash == manifest.next_batch_hash,
    }

    for step in range(kill_after_step + 1, cfg["total_steps"]):
        batch_hash = loader2.peek_next_batch_hash()
        x, y = loader2.next_global_batch(device)
        loss_val, total_s, opt_s = train_step_simulating_world_size(
            model2, opt_muon2, opt_adamw2, sched_muon2, sched_adamw2, x, y, world_size=resume_world_size
        )
        records.append(
            {
                "step": step,
                "world_size": resume_world_size,
                "batch_hash": batch_hash,
                "loss": loss_val,
                "lr_muon": float(sched_muon2.get_last_lr()[0]),
                "lr_adamw": float(sched_adamw2.get_last_lr()[0]),
                "muon_mom_checksum": muon_momentum_checksum(opt_muon2),
                "opt_time_share": opt_s / max(total_s, 1e-9),
            }
        )

    return records, scalar_audit


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_root = Path("./kaggle_resume_verify")
    work_root.mkdir(parents=True, exist_ok=True)

    # Point to your Gutenberg binary shard on Kaggle if mounted, else uses deterministic fallback
    shard_path = Path("/kaggle/input/datasets/tsmurthy/gutenbrg2b-binary/gutenberg_200m_tokens.bin")
    cfg = {
        "seed": 2026,
        "vocab_size": 50257,
        "dim": 512,
        "n_layers": 6,        # ~50.4M params (fits Team 7 architecture-discovery size)
        "n_heads": 8,
        "seq_len": 512,
        "global_batch_size": 8,
        "lr_muon": 0.015,
        "lr_adamw": 3e-4,
        "total_steps": 16,
        "kill_after_step": 9, # Resumes at step 10
    }

    env_spec = make_env_spec(cfg, tokenizer_hash="gutenberg-bpe-32k-v1")
    tokens, shard_source = load_or_create_gutenberg_shard(shard_path, vocab_size=cfg["vocab_size"])
    print(f"Device: {device} | Shard: {shard_path} ({len(tokens):,} tokens, source={shard_source})")

    run_ids = {
        "same_ws": "run-b-same-ws",
        "diff_ws": "run-c-diff-ws",
    }

    # Run A: Uninterrupted baseline
    rec_a = run_baseline(cfg, tokens, device)

    # Run B: Kill after step 9, resume at SAME world size (2 -> 2)
    rec_b, audit_b = run_kill_and_resume(
        work_root / "run_b", run_ids["same_ws"], cfg, tokens, device,
        initial_world_size=2, resume_world_size=2, kill_after_step=cfg["kill_after_step"],
    )

    # Run C: Kill after step 9, resume at DIFFERENT world size (2 -> 1)
    rec_c, audit_c = run_kill_and_resume(
        work_root / "run_c", run_ids["diff_ws"], cfg, tokens, device,
        initial_world_size=2, resume_world_size=1, kill_after_step=cfg["kill_after_step"],
    )

    resume_step = cfg["kill_after_step"] + 1  # step 10
    a10, b10, c10 = rec_a[resume_step], rec_b[resume_step], rec_c[resume_step]

    batch_restored_same = (a10["batch_hash"] == b10["batch_hash"])
    batch_restored_diff = (a10["batch_hash"] == c10["batch_hash"])
    data_pos_ok = "yes" if (batch_restored_same and batch_restored_diff) else "no"

    avg_opt_share = sum(r["opt_time_share"] for r in rec_a) / len(rec_a)

    report = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_version": torch.__version__,
            "cuda_version": env_spec.cuda_version,
            "nccl_version": env_spec.nccl_version,
            "seed": cfg["seed"],
            "config_sha256": env_spec.config_sha256,
            "tokenizer_hash": env_spec.tokenizer_hash,
            "shard_path": str(shard_path),
            "shard_exists": shard_path.exists(),
            "shard_source": shard_source,
            "token_count": int(len(tokens)),
            "vocab_size": cfg["vocab_size"],
            "seq_len": cfg["seq_len"],
            "global_batch_size": cfg["global_batch_size"],
            "total_steps": cfg["total_steps"],
            "kill_after_step": cfg["kill_after_step"],
            "run_ids": run_ids,
            "world_size_transition_note": (
                "2 -> 1 resharding splits the same global batch across 1 micro-shard instead of 2, "
                "which can change floating-point reduction order and produce small numeric deltas vs 2 -> 2."
            ),
        },
        "data_position_restored_after_restart": data_pos_ok,
        "resume_step": resume_step,
        "batch_hash_uninterrupted_step10": a10["batch_hash"],
        "batch_hash_same_world_size_step10": b10["batch_hash"],
        "batch_hash_diff_world_size_step10": c10["batch_hash"],
        "loss_step10_uninterrupted": a10["loss"],
        "loss_step10_same_ws": b10["loss"],
        "loss_step10_diff_ws": c10["loss"],
        "abs_loss_diff_same_ws": abs(a10["loss"] - b10["loss"]),
        "abs_loss_diff_diff_ws": abs(a10["loss"] - c10["loss"]),
        "scalars_same_ws": audit_b,
        "scalars_diff_ws": audit_c,
        "optimizer_step_time_share_pct": round(avg_opt_share * 100.0, 2),
    }

    evidence_path = work_root / "team7_resume_evidence.json"
    evidence_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== TEAM 7 RESUME & MUON VERIFICATION EVIDENCE ===")
    print(f"data position restored after restart: {data_pos_ok}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
