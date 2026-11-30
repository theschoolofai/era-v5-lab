"""CPU source/boundary audit of pinned V4; no model patches or CUDA execution.

Source: https://github.com/The-School-of-AI/LLM
Integration: models.v4_kas (#995). Window/padding semantics: lab PR #890.
The mathematical reference is diagnostic only, not a production backend.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import platform
import subprocess
from pathlib import Path
from typing import Optional

import torch
import yaml
from models.v4_kas import V4_MODEL_FILE, check_v4_checkout

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/v4_baseline_1b.yaml"


def verified_source(root):
    root = Path(root).expanduser().resolve()
    provenance = check_v4_checkout(root)
    source = (root / V4_MODEL_FILE).read_text(encoding="utf-8")
    return ast.parse(source), provenance


def mask_normalizer(tree):
    """Execute V4's unchanged helper AST, not the full CUDA model stack.

    The caller must supply verified_source()'s AST. No source is vendored.
    """
    node = next((n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "_token_keep_mask"), None)
    if node is None:
        raise ValueError("V4 source has no _token_keep_mask helper")
    namespace = {"torch": torch, "Optional": Optional}
    module = ast.Module(body=[copy.deepcopy(node)], type_ignores=[])
    exec(compile(module, V4_MODEL_FILE, "exec"), namespace)
    return namespace["_token_keep_mask"]


def document_causal_mask(doc_ids):
    """#890: positive window IDs; zero padding attends only causal padding.

    [B,T] -> [B,T,T]. Quadratic masks are only for small CPU diagnostics.
    """
    if doc_ids.ndim != 2 or doc_ids.shape[1] < 1:
        raise ValueError("doc_ids must be [batch, positive sequence length]")
    if doc_ids.dtype not in (torch.int32, torch.int64) or bool((doc_ids < 0).any()):
        raise ValueError("doc_ids must be nonnegative integer IDs")
    pos = torch.arange(doc_ids.shape[1], device=doc_ids.device)
    return (doc_ids[:, :, None] == doc_ids[:, None, :]) & (pos[:, None] >= pos)


def sparse_reference(q, k, v, indices, keep):
    """Fixed-selection softmax; Q/K/V [B,T,H,D], indices/keep [B,T,S].

    Does not implement indexer, gates, projections, RoPE or adaptive budgets.
    Every query must retain a key. Checks may synchronize; never time this code.
    Duplicate indices have their literal repeated-key meaning.
    """
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or min(q.shape) < 1:
        raise ValueError("q/k/v must share positive [B,T,H,D] dimensions")
    if q.device != k.device or q.device != v.device or q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q/k/v must share device and dtype")
    if not q.is_floating_point():
        raise ValueError("q/k/v must be floating point")
    if indices.ndim != 3 or indices.shape[:2] != q.shape[:2] or indices.shape[2] < 1:
        raise ValueError("indices must be [B,T,positive selection count]")
    if indices.dtype not in (torch.int32, torch.int64) or keep.dtype != torch.bool or keep.shape != indices.shape:
        raise ValueError("indices must be integers and keep a matching boolean mask")
    if indices.device != q.device or keep.device != q.device:
        raise ValueError("selection and q/k/v must share device")
    if bool(((indices < 0) | (indices >= q.shape[1])).any()) or not bool(keep.any(-1).all()):
        raise ValueError("indices must be in bounds and each query must retain a key")
    batch = torch.arange(q.shape[0], device=q.device)[:, None, None]
    selected_k, selected_v = k[batch, indices.long()], v[batch, indices.long()]
    scores = torch.einsum("bthd,btshd->bths", q, selected_k) / q.shape[-1] ** .5
    probability = scores.masked_fill(~keep[:, :, None, :], -torch.inf).softmax(-1)
    return torch.einsum("bths,btshd->bthd", probability, selected_v)


def boundary_probe(normalize):
    """V4 helper plus a fixed-selection mathematical leakage witness on CPU.

    Uses #890 window IDs, not full pieces; no piece_check compliance claim.
    Positions, RoPE, actual index selection and full GSA are not executed.
    """
    docs = torch.tensor([[1, 1, 2, 2, 2, 0]], dtype=torch.int32)
    desired = document_causal_mask(docs)
    normalized = normalize(desired[:, None], 1, 6, torch.device("cpu"))
    additive = torch.zeros_like(desired, dtype=torch.float64).masked_fill(~desired, -torch.inf)
    norm_additive = normalize(additive[:, None], 1, 6, torch.device("cpu"))
    causal = torch.ones(6, 6, dtype=torch.bool).tril()[None]
    effective = causal & normalized[:, :, None] & normalized[:, None, :]
    indices = torch.arange(6).view(1, 1, 6).expand(1, 6, 6)
    q = torch.zeros(1, 6, 1, 2, dtype=torch.float64)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    v[:, :2] = 1
    v.requires_grad_()
    baseline = sparse_reference(q, k, v, indices, effective)
    isolated = sparse_reference(q, k, v, indices, desired)
    baseline_grad = torch.autograd.grad(baseline[:, 2:5].sum(), v, retain_graph=True)[0]
    isolated_grad = torch.autograd.grad(isolated[:, 2:5].sum(), v)[0]
    cross = (docs[:, :, None] != docs[:, None, :]) & (docs[:, :, None] > 0) & (docs[:, None, :] > 0)
    return {
        "execution": "CPU helper + fixed-selection reference; not full GSA",
        "doc_ids": docs.tolist(),
        "normalized_bool_keep": normalized.tolist(),
        "normalized_additive_keep": norm_additive.tolist(),
        "cross_document_edges_after_normalization": int((effective & cross).sum()),
        "cross_document_edges_in_intended_mask": int((desired & cross).sum()),
        "reference_last_doc2_output_without_isolation": baseline[0, 4, 0].detach().tolist(),
        "reference_last_doc2_output_with_isolation": isolated[0, 4, 0].detach().tolist(),
        "cross_document_value_gradient_without_isolation": float(baseline_grad[:, :2].abs().max()),
        "cross_document_value_gradient_with_isolation": float(isolated_grad[:, :2].abs().max()),
    }


def source_evidence(tree):
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GatedSparseAttention")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    calls = []
    for node in ast.walk(forward):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {
            "_token_keep_mask", "fused_indexer_topk", "triton_sparse_attention"}:
            calls.append({"line": node.lineno, "callee": node.func.id,
                          "arguments": [ast.unparse(a) for a in node.args],
                          "keywords": {kw.arg: ast.unparse(kw.value) for kw in node.keywords}})
    return {"class": cls.name, "line": cls.lineno,
            "forward_arguments": [arg.arg for arg in forward.args.args],
            "calls": sorted(calls, key=lambda c: c["line"]),
            "interpretation": [
                "Pairwise masks become token validity before index selection.",
                "Indexer has causal=True, is_training=False, no document metadata.",
                "Sparse attention receives selected-key masks; actual execution requires CUDA.",
                "Indexer gradients and fused correctness need a separate runtime check.",
                "The Model1B baseline is non-reversible; do not confuse it with experimental models.",
            ]}


def inspect(root, config=DEFAULT_CONFIG):
    root = Path(root).expanduser().resolve()
    tree, provenance = verified_source(root)
    config = Path(config).resolve()
    raw = config.read_bytes()
    cfg = yaml.safe_load(raw)
    probe = boundary_probe(mask_normalizer(tree))
    if probe["cross_document_edges_after_normalization"] == 0:
        raise RuntimeError("Pinned helper behavior changed; re-audit before reporting")
    git_root = ROOT.parents[1]
    git = lambda *a: subprocess.check_output(["git", "-C", str(git_root), *a], text=True).strip()
    kernels = ("lightninglm/kernels/__init__.py", "lightninglm/kernels/triton_indexer_streaming.py",
               "lightninglm/kernels/triton_sparse_attn.py")
    return {
        "schema": "g6-gsa-audit-v1", "mode": "cpu-inspect", "provenance": provenance,
        "g6": {"head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "device": "cpu"},
        "config": {"path": config.name, "sha256": hashlib.sha256(raw).hexdigest(),
                   "shape": cfg["model"]["shape"], "data": cfg["data"], "seeds": cfg["run"]["seeds"],
                   "status": "confirmed final 1(b) pin 4c65fc06; Sunil confirmation 2026-11-30"},
        "source": source_evidence(tree), "boundary_probe": probe,
        "kernel_sha256": {p: hashlib.sha256((Path(root) / p).read_bytes()).hexdigest() for p in kernels},
        "timing": None, "full_model_correctness": "not tested",
        "next": ["Confirm non-GSA isolation ownership with Raj/Sunil.",
                 "Run actual GSA isolation/gradient checks on CUDA via import_model1b().",
                 "Separate clean GSA timing from indexer/mask/compile instrumentation.",
                 "Keep 1(b) unchanged; mask patches are experimental arms."],
    }


def selected_attention_reference(q, k, v, indices, mask, scale):
    """FP64 definition at the CUDA boundary; supports per-head/duplicate keys.

    Q/K/V are [B,T,H,D]; indices and mask [B,H,T,S]. This deliberately
    materializes selected keys and is restricted to small correctness cases.
    Inactive slots may hold sentinel indices; active slots must be in bounds.
    """
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q/k/v must share [B,T,H,D]")
    b, t, h, d = q.shape
    if indices.ndim != 4 or indices.shape[:3] != (b, h, t) or mask.shape != indices.shape:
        raise ValueError("indices/mask must share [B,H,T,S]")
    active = mask > .5
    if not bool(active.any(-1).all()):
        raise ValueError("every query/head must retain a key")
    if bool((active & ((indices < 0) | (indices >= t))).any()):
        raise ValueError("active selected index out of bounds")
    safe = indices.long().clamp(0, t - 1)
    batch = torch.arange(b, device=q.device)[:, None, None, None]
    head = torch.arange(h, device=q.device)[None, :, None, None]
    keys = k.double().permute(0, 2, 1, 3)[batch, head, safe]
    values = v.double().permute(0, 2, 1, 3)[batch, head, safe]
    query = q.double().permute(0, 2, 1, 3)
    scores = (query[..., None, :] * keys).sum(-1) * scale
    probability = scores.masked_fill(~active, -torch.inf).softmax(-1)
    return (probability[..., None] * values).sum(-2).permute(0, 2, 1, 3)


def selection_summary(indices, mask, doc_ids):
    """Small-case diagnostics at the actual sparse-kernel boundary; synchronizes."""
    b, h, t, slots = indices.shape
    if mask.shape != indices.shape or doc_ids.shape != (b, t):
        raise ValueError("selection/document shapes do not match")
    active = mask > .5
    if bool((active & ((indices < 0) | (indices >= t))).any()):
        raise AssertionError("GSA selected an out-of-bounds active key")
    safe = indices.long().clamp(0, t - 1)
    query = torch.arange(t, device=indices.device)[None, None, :, None]
    future = int((active & (indices > query)).sum())
    counts = active.sum(-1)
    key_docs = doc_ids[:, None, None, :].expand(b, h, t, t).gather(-1, safe)
    query_docs = doc_ids[:, None, :, None]
    cross = active & (query_docs > 0) & (key_docs > 0) & (query_docs != key_docs)
    padded_keys = active & (query_docs > 0) & (key_docs == 0)
    sorted_ids = indices.long().masked_fill(~active, t).sort(-1).values
    duplicates = ((sorted_ids[..., 1:] == sorted_ids[..., :-1])
                  & (sorted_ids[..., 1:] != t))
    return {
        "shape": list(indices.shape), "active_min": int(counts.min()),
        "active_max": int(counts.max()), "empty_rows": int((counts == 0).sum()),
        "future_edges": future, "cross_document_edges": int(cross.sum()),
        "real_query_to_padding_edges": int(padded_keys.sum()),
        "active_sink_slots": int((active & (indices < 4)).sum()),
        "duplicate_active_slots": int(duplicates.sum()),
    }


def capture_gsa(module, x, attention_mask, *, reference=False):
    """Instrument a single forward in this process, restoring the symbol afterward.

    The real indexer and surrounding V4 operations still run. Only the sparse
    attention boundary is replaced in the reference arm. Not thread-safe, not
    a training backend and never suitable for performance measurements.
    """
    import sys
    from unittest.mock import patch

    owner = sys.modules[type(module).__module__]
    kernel = owner.triton_sparse_attention
    calls = []

    def boundary(q, k, v, indices, mask, scale, **kwargs):
        call = {"q": q, "k": k, "v": v, "indices": indices.detach().clone(),
                "mask": mask.detach().clone(), "scale": scale}
        if reference:
            out = selected_attention_reference(q, k, v, indices, mask, scale).to(q.dtype)
        else:
            out = kernel(q, k, v, indices, mask, scale, **kwargs)
        call["output"] = out
        calls.append(call)
        return out

    with patch.object(owner, "triton_sparse_attention", boundary):
        output = module(x, attention_mask=attention_mask)
    if len(calls) != 1:
        raise AssertionError(f"expected one GSA sparse call, got {len(calls)}")
    return output, calls[0]