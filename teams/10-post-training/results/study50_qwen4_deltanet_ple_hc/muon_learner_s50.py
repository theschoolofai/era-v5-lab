"""Study 50: 100% Muon-only FP32-master learner for Qwen/Qwen4-35B-A3B
(3:1 Gated DeltaNet + Qwen Sparse Attention + 256E MoE + Shared Expert +
20B CPU-resident N-gram PLE + 4-branch Gated Residual Hyper-Connections)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
for _cand in (
    _HERE,
    _HERE.parent / "study28_qwen36_35b_deltanet_muon_rlvr",
    _HERE.parent.parent / "capstone",
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.append(str(_cand))

from muon_learner_s28 import (  # noqa: E402
    PartitionedMuonOptimizer,
    fast_frozen_digest,
    infer_qkv_partitions,
)


def classify_qwen4_param(name: str, param: torch.Tensor) -> str:
    """Classify Qwen4MoeForConditionalGeneration / Qwen4MoeForCausalLM parameters into clean families."""
    if ".visual." in name or name.startswith("visual.") or name.startswith("model.visual."):
        return "vision"
    if name.startswith("mtp.") or ".mtp." in name:
        return "mtp"
    if "ple_embedding.ngram_embedding" in name:
        return "ple_embed"
    if name.endswith(("embed_tokens.weight", "lm_head.weight")):
        return "embed_head"
    if param.ndim < 2:
        return "norm_or_1d"
    if name.endswith(".mlp.gate.weight"):
        return "gate"
    if name.endswith(".mlp.shared_expert_gate.weight"):
        return "shared_gate"
    if ".mlp.shared_expert." in name:
        return "shared"
    if ".mlp.experts." in name:
        return "routed"
    if "hyper_connection" in name:
        return "hyper_connection"
    if ".ple." in name:
        return "ple_proj"
    if ".self_attn.indexer." in name:
        return "indexer"
    if ".linear_attn." in name:
        return "linear_attn"
    if ".self_attn." in name:
        return "self_attn"
    return "other"


def fast_cpu_embed_digest(named_tensors: list[tuple[str, torch.Tensor]]) -> str:
    """Fast O(1)-memory sampled digest for the CPU-resident 20B PLE n-gram embedding table."""
    h = hashlib.sha256()
    for name, t in sorted(named_tensors, key=lambda kv: kv[0]):
        flat = t.detach().reshape(-1)
        n = flat.numel()
        stride = max(1, n // 8192)
        sample = flat[::stride].view(torch.int16).cpu().numpy().tobytes()
        h.update(f"{name}:{tuple(t.shape)}:{t.device.type}:{n}:".encode("utf-8"))
        h.update(sample)
    return h.hexdigest()


class MuonLearnerQwen4:
    """100% Muon-only (zero AdamW) FP32-master learner for Qwen4-35B-A3B with FreezeShared and FreezeHC toggles."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.qkv_partitions_by_name = infer_qkv_partitions(model)
        self.core_named: list[tuple[str, str, torch.nn.Parameter]] = []
        self.hc_named: list[tuple[str, str, torch.nn.Parameter]] = []
        self.shared_named: list[tuple[str, str, torch.nn.Parameter]] = []
        self.routed_named: list[tuple[str, torch.nn.Parameter]] = []
        self.ple_embed_named: list[tuple[str, torch.nn.Parameter]] = []
        self.kind_by_name: dict[str, str] = {}

        for name, param in model.named_parameters():
            kind = classify_qwen4_param(name, param)
            self.kind_by_name[name] = kind
            if kind == "ple_embed":
                self.ple_embed_named.append((name, param))
                param.requires_grad_(False)
                continue
            if kind == "routed":
                self.routed_named.append((name, param))
                param.requires_grad_(False)
                continue
            if kind == "shared" and name.endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight")):
                if param.ndim != 2:
                    raise ValueError(f"Expected 2D shared weight {name}")
                self.shared_named.append((name, kind, param))
                param.requires_grad_(False)
                continue
            if kind == "hyper_connection" and param.ndim == 2:
                self.hc_named.append((name, kind, param))
                param.requires_grad_(False)
                continue
            is_core = (
                kind == "gate"
                or (kind == "linear_attn" and name.endswith(("in_proj_qkv.weight", "out_proj.weight")))
                or (kind == "self_attn" and name.endswith(("q_proj.weight", "v_proj.weight")))
                or (kind == "indexer" and param.ndim == 2)
                or (kind == "ple_proj" and param.ndim == 2 and name.endswith(("key_proj.weight", "value_proj.weight")))
            )
            if is_core:
                if param.ndim != 2:
                    raise ValueError(f"Expected 2D core matrix {name} shape={tuple(param.shape)}")
                self.core_named.append((name, kind, param))
            else:
                param.requires_grad_(False)

        self.all_selectable = [*self.core_named, *self.hc_named, *self.shared_named]
        self.initial = {name: p.detach().clone() for name, _, p in self.all_selectable}
        self.initial_norms = {name: float(p.detach().double().norm().item()) for name, _, p in self.all_selectable}

        self.routed_digest_before = fast_frozen_digest(self.routed_named)
        self.shared_digest_before = fast_frozen_digest([(n, p) for n, _, p in self.shared_named])
        self.hc_digest_before = fast_frozen_digest([(n, p) for n, _, p in self.hc_named])
        self.ple_embed_digest_before = fast_cpu_embed_digest(self.ple_embed_named)

        self.active_names: list[str] = []
        self.params: list[torch.nn.Parameter] = []
        self.masters: list[torch.nn.Parameter] = []
        self.optimizer: PartitionedMuonOptimizer | None = None
        self.muon_lr: float = 0.0
        self.freeze_shared: bool = True
        self.freeze_hc: bool = False
        self.partition_qkv: bool = True
        self.zero_grad_skipped_total: int = 0
        self.configure(muon_lr=1e-4, freeze_shared=True, freeze_hc=False, partition_qkv=True)

    @torch.no_grad()
    def configure(
        self,
        *,
        muon_lr: float,
        freeze_shared: bool = True,
        freeze_hc: bool = False,
        partition_qkv: bool = True,
        muon_wd: float = 0.0,
        ns_steps: int = 5,
    ) -> dict[str, Any]:
        self.muon_lr = float(muon_lr)
        self.freeze_shared = bool(freeze_shared)
        self.freeze_hc = bool(freeze_hc)
        self.partition_qkv = bool(partition_qkv)
        self.zero_grad_skipped_total = 0
        self.active_names = []
        self.params = []
        self.masters = []
        part_map: dict[int, tuple[int, ...]] = {}

        for name, _, p in self.all_selectable:
            p.copy_(self.initial[name])
            p.grad = None
            p.requires_grad_(False)

        chosen = list(self.core_named)
        if not self.freeze_hc:
            chosen.extend(self.hc_named)
        if not self.freeze_shared:
            chosen.extend(self.shared_named)

        for name, _, p in chosen:
            p.requires_grad_(True)
            master = torch.nn.Parameter(self.initial[name].float().clone())
            self.active_names.append(name)
            self.params.append(p)
            self.masters.append(master)
            if self.partition_qkv and name in self.qkv_partitions_by_name:
                part_map[id(master)] = self.qkv_partitions_by_name[name]

        self.optimizer = PartitionedMuonOptimizer(
            self.masters,
            lr=self.muon_lr,
            momentum=0.95,
            nesterov=True,
            ns_steps=int(ns_steps),
            weight_decay=float(muon_wd),
            skip_zero_grad=True,
            use_muonh=False,
            param_partitions=part_map,
        )
        return self.routing_summary()

    @torch.no_grad()
    def load_snapshot_and_fresh_muon(
        self,
        snap: dict[str, torch.Tensor],
        *,
        muon_lr: float,
        freeze_shared: bool = True,
        freeze_hc: bool = False,
        partition_qkv: bool = True,
        muon_wd: float = 0.0,
        ns_steps: int = 5,
    ) -> dict[str, Any]:
        routing = self.configure(
            muon_lr=muon_lr,
            freeze_shared=freeze_shared,
            freeze_hc=freeze_hc,
            partition_qkv=partition_qkv,
            muon_wd=muon_wd,
            ns_steps=ns_steps,
        )
        for name, param, master in zip(self.active_names, self.params, self.masters, strict=True):
            if name not in snap:
                raise KeyError(f"Snapshot missing active parameter {name}")
            master.copy_(snap[name].to(device=master.device, dtype=master.dtype))
            param.copy_(snap[name].to(device=param.device, dtype=param.dtype))
            param.grad = None
        return routing

    @torch.no_grad()
    def snapshot_active_weights(self) -> dict[str, torch.Tensor]:
        return {
            name: master.detach().to("cpu", dtype=torch.float32).clone()
            for name, master in zip(self.active_names, self.masters, strict=True)
        }

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None
        for m in self.masters:
            m.grad = None

    @torch.no_grad()
    def update(self) -> tuple[float, int]:
        if self.optimizer is None:
            raise RuntimeError("MuonLearnerQwen4 optimizer not configured")
        sq_norm = 0.0
        skipped = 0
        for p, m in zip(self.params, self.masters, strict=True):
            if p.grad is None:
                m.grad = None
                skipped += 1
                continue
            g = p.grad.detach().float()
            gn2 = float((g * g).sum().item())
            if gn2 == 0.0:
                m.grad = None
                skipped += 1
            else:
                sq_norm += gn2
                m.grad = g
            p.grad = None
        self.zero_grad_skipped_total += skipped
        self.optimizer.step()
        for p, m in zip(self.params, self.masters, strict=True):
            p.copy_(m.to(dtype=p.dtype))
            m.grad = None
        return math.sqrt(sq_norm), skipped

    @torch.no_grad()
    def delta_frobenius(self) -> float:
        sq = 0.0
        for name, m in zip(self.active_names, self.masters, strict=True):
            d = m.detach().double() - self.initial[name].to(device=m.device, dtype=torch.float64)
            sq += float((d * d).sum().item())
        return math.sqrt(max(sq, 0.0))

    @torch.no_grad()
    def displacement_by_family(self, ref_snap: dict[str, torch.Tensor] | None = None) -> dict[str, Any]:
        """Exact FP64 7-family weight displacement anatomy unique to Qwen4."""
        buckets: dict[str, list[float]] = {
            "linear_attn": [0.0, 0.0, 0],
            "self_attn": [0.0, 0.0, 0],
            "indexer": [0.0, 0.0, 0],
            "hyper_connection": [0.0, 0.0, 0],
            "ple_proj": [0.0, 0.0, 0],
            "gate": [0.0, 0.0, 0],
            "shared": [0.0, 0.0, 0],
        }
        for name, m in zip(self.active_names, self.masters, strict=True):
            kind = self.kind_by_name.get(name, "other")
            if kind not in buckets:
                continue
            ref = ref_snap[name] if (ref_snap is not None and name in ref_snap) else self.initial[name]
            ref64 = ref.to(device=m.device, dtype=torch.float64)
            diff = m.detach().double() - ref64
            buckets[kind][0] += float((diff * diff).sum().item())
            buckets[kind][1] += float((ref64 * ref64).sum().item())
            buckets[kind][2] += 1

        out: dict[str, Any] = {}
        for k, (dsq, rsq, cnt) in buckets.items():
            df = math.sqrt(max(dsq, 0.0))
            rf = math.sqrt(max(rsq, 1e-30))
            out[k] = {
                "count": int(cnt),
                "delta_frob": round(df, 6),
                "delta_sq": round(dsq, 6),
                "rel_delta": round(df / rf, 6) if cnt > 0 else 0.0,
            }
        la_sq = buckets["linear_attn"][0]
        sa_sq = buckets["self_attn"][0]
        out["linear_to_self_attn_sq_ratio"] = round(la_sq / sa_sq, 4) if sa_sq > 0.0 else None
        out["total_delta_frob"] = round(math.sqrt(sum(v[0] for v in buckets.values())), 6)
        return out

    @torch.no_grad()
    def freeze_checks(self) -> dict[str, Any]:
        routed_after = fast_frozen_digest(self.routed_named)
        shared_after = fast_frozen_digest([(n, p) for n, _, p in self.shared_named])
        hc_after = fast_frozen_digest([(n, p) for n, _, p in self.hc_named])
        ple_after = fast_cpu_embed_digest(self.ple_embed_named)
        ple_devices = sorted({p.device.type for _, p in self.ple_embed_named})
        ple_req_grad = any(p.requires_grad for _, p in self.ple_embed_named)
        return {
            "routed_unchanged": routed_after == self.routed_digest_before,
            "shared_unchanged": shared_after == self.shared_digest_before,
            "hc_unchanged": hc_after == self.hc_digest_before,
            "ple_embed_unchanged": ple_after == self.ple_embed_digest_before,
            "ple_embed_devices": ple_devices,
            "ple_embed_requires_grad": ple_req_grad,
            "freeze_shared": self.freeze_shared,
            "freeze_hc": self.freeze_hc,
        }

    def routing_summary(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for name in self.active_names:
            k = self.kind_by_name[name]
            by_kind[k] = by_kind.get(k, 0) + 1
        return {
            "optimizer_kind": "muon_only",
            "adamw_param_count": 0,
            "active_matrix_count": len(self.active_names),
            "active_param_count": int(sum(p.numel() for p in self.params)),
            "active_by_family": by_kind,
            "routed_frozen_count": len(self.routed_named),
            "shared_frozen_count": len(self.shared_named) if self.freeze_shared else 0,
            "hc_frozen_count": len(self.hc_named) if self.freeze_hc else 0,
            "ple_embed_count": len(self.ple_embed_named),
            "ple_embed_devices": sorted({p.device.type for _, p in self.ple_embed_named}),
            "partitioned_qkv_count": sum(1 for n in self.active_names if self.partition_qkv and n in self.qkv_partitions_by_name),
            "freeze_shared": self.freeze_shared,
            "freeze_hc": self.freeze_hc,
            "muon_lr": self.muon_lr,
        }
