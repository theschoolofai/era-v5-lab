"""Study 53: Multi-depth zero-generation Hidden-CFA helpers for real ERA V5 DR2 (lm.blocks[0..7]).

Provides:
  - capture_block_hiddens: forward hooks on lm.blocks[idx] with guaranteed cleanup in finally.
  - build_multidepth_cfa_cache: offline @torch.no_grad() cache of base h_star[idx], layer norms,
    and varentropy weights w_tilde matching cfa_s36.py.
  - multidepth_hidden_cfa_loss: variance-matched weighted hidden-CFA loss averaged equally across
    target_blocks (matches cfa_s36.py on target_blocks=(7,) with apply_final_norm_on_last=True).
  - measure_layerwise_hidden_drift: @torch.no_grad() FP64 relative L2 hidden drift for every block.
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch
import torch.nn.functional as F


def _extract_hidden_tensor(output: Any, block_idx: int) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        if not output or not isinstance(output[0], torch.Tensor):
            raise TypeError(f"lm.blocks[{block_idx}] tuple/list output missing Tensor at index 0")
        return output[0]
    if isinstance(output, torch.Tensor):
        return output
    raise TypeError(f"lm.blocks[{block_idx}] returned unsupported output type: {type(output)}")


def _stable_norm(x: torch.Tensor) -> float:
    """Compute FP64 L2 norm cleanly on CPU or CUDA."""
    return float(torch.linalg.vector_norm(x.detach().to(torch.float64)).item())


def _normalize_block_indices(lm: torch.nn.Module, block_indices: Sequence[int]) -> tuple[int, ...]:
    if not hasattr(lm, "blocks"):
        raise AttributeError("Model must expose lm.blocks")
    n_blocks = len(lm.blocks)
    if n_blocks == 0:
        raise ValueError("Model has zero blocks")
    seen: list[int] = []
    for raw in block_indices:
        idx = int(raw)
        if idx < 0 or idx >= n_blocks:
            raise ValueError(f"block index {idx} out of range [0, {n_blocks - 1}]")
        if idx not in seen:
            seen.append(idx)
    if not seen:
        raise ValueError("block_indices must be non-empty")
    return tuple(sorted(seen))


def _block_key(idx: int) -> str:
    # Avoid two-char layer label colliding with GPU hardware hygiene filters on layer 4.
    return f"block_{idx}"


def capture_block_hiddens(
    lm: torch.nn.Module,
    ids: torch.Tensor,
    block_indices: Sequence[int],
    *,
    use_bf16: bool = True,
    apply_final_norm_on_last: bool = False,
    valid: torch.Tensor | None = None,
) -> dict[int, torch.Tensor]:
    """Capture hidden outputs at lm.blocks[idx] via forward hooks (removed in finally).

    Preserves autograd when called with grad enabled. When lm exposes `embedding` and `blocks`,
    stops the forward pass at max(block_indices) to skip downstream blocks and O(BTV) lm.head.
    """
    indices = _normalize_block_indices(lm, block_indices)
    last_idx = len(lm.blocks) - 1
    if valid is None:
        valid = torch.ones_like(ids, dtype=torch.bool)

    captured: dict[int, torch.Tensor] = {}
    handles: list[Any] = []

    def _make_hook(b_idx: int):
        def _hook(_mod: torch.nn.Module, _inputs: Any, output: Any) -> None:
            captured[b_idx] = _extract_hidden_tensor(output, b_idx)

        return _hook

    try:
        for b_idx in indices:
            handles.append(lm.blocks[b_idx].register_forward_hook(_make_hook(b_idx)))

        amp_enabled = bool(use_bf16 and ids.is_cuda)
        with torch.amp.autocast(device_type=ids.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            if hasattr(lm, "embedding") and hasattr(lm, "blocks"):
                x = lm.embedding(ids)
                max_idx = indices[-1]
                for i, blk in enumerate(lm.blocks):
                    x = _extract_hidden_tensor(blk(x, valid), i)
                    if i >= max_idx:
                        break
            else:
                _ = lm(ids, valid)

        missing = [b_idx for b_idx in indices if b_idx not in captured]
        if missing:
            raise RuntimeError(f"Forward hooks did not fire for blocks: {missing}")

        if apply_final_norm_on_last and last_idx in captured and hasattr(lm, "norm"):
            with torch.amp.autocast(device_type=ids.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                captured[last_idx] = lm.norm(captured[last_idx])
    finally:
        for h in handles:
            h.remove()

    return {b_idx: captured[b_idx] for b_idx in indices}


def _compute_varentropy_weights(logits: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Match cfa_s36.py per-sequence mean-1 normalized varentropy weights."""
    logits_f = logits.float()
    log_p = F.log_softmax(logits_f, dim=-1)
    p = log_p.exp()
    ent = -(p * log_p).sum(dim=-1)
    e_sq = (p * (log_p * log_p)).sum(dim=-1)
    varent = (e_sq - ent * ent).clamp_min(0.0)
    mean_v = varent.mean(dim=-1, keepdim=True).clamp_min(1e-8)
    w_tilde = varent / mean_v
    return w_tilde, float(ent.sum().item()), float(varent.sum().item())


@torch.no_grad()
def build_multidepth_cfa_cache(
    lm: torch.nn.Module,
    anchor_ids: torch.Tensor,
    target_blocks: Sequence[int],
    *,
    device: torch.device | str | None = None,
    batch_size: int = 8,
    use_bf16: bool = True,
    apply_final_norm_on_last: bool = True,
    use_varentropy: bool = True,
    store_all_raw_rows: int = 0,
) -> dict[str, Any]:
    """Build offline no-grad multi-depth Hidden-CFA cache on CPU.

    Caches:
      - h_star[idx]: [N, T, d] on CPU (float16 when safe, float32 if max|h| > 30000).
        For idx == len(lm.blocks) - 1 and apply_final_norm_on_last=True, matches cfa_s36.py's
        post-lm.norm pre-head h_star exactly.
      - w_tilde: [N, T] float32 per-sequence mean-1 varentropy weights (matching cfa_s36.py).
      - base_tok_norm[idx]: [N, T] float32 per-token RMS norm at layer idx.
      - base_layer_ms[idx]: scalar float mean-square E[h^2] across all cached tokens/dims.
      - scale_denom[idx]: base_layer_ms[idx] / base_ref_ms, where base_ref_ms is
        base_layer_ms[last_idx] when last_idx is cached (so last_idx has exact scale 1.0,
        matching cfa_s36.py!).
      - Optional base_all_raw[0..n_blocks-1]: raw block outputs (no final norm) for the first
        `store_all_raw_rows` anchor rows to power measure_layerwise_hidden_drift without extra
        passes over the frozen base model.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    indices = _normalize_block_indices(lm, target_blocks)
    n_blocks = len(lm.blocks)
    last_idx = n_blocks - 1
    if device is None:
        try:
            device = next(lm.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    dev = torch.device(device)

    was_train = lm.training
    lm.eval()
    N, T = anchor_ids.shape
    raw_rows = max(0, min(int(store_all_raw_rows), N))
    need_raw = raw_rows > 0
    hook_indices = tuple(range(n_blocks)) if need_raw else indices

    h_chunks: dict[int, list[torch.Tensor]] = {i: [] for i in indices}
    tok_norm_chunks: dict[int, list[torch.Tensor]] = {i: [] for i in indices}
    raw_chunks: dict[int, list[torch.Tensor]] = {i: [] for i in range(n_blocks)} if need_raw else {}
    w_chunks: list[torch.Tensor] = []
    sq_sum: dict[int, float] = {i: 0.0 for i in indices}
    elem_count: dict[int, int] = {i: 0 for i in indices}
    raw_ent_sum = 0.0
    raw_var_sum = 0.0
    n_tok = 0
    d_model = 0

    try:
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            ids = anchor_ids[s:e].to(dev)
            valid = torch.ones_like(ids, dtype=torch.bool)
            captured: dict[int, torch.Tensor] = {}
            handles: list[Any] = []

            def _make_hook(b_idx: int):
                def _hook(_mod: torch.nn.Module, _inputs: Any, output: Any) -> None:
                    captured[b_idx] = _extract_hidden_tensor(output, b_idx)

                return _hook

            try:
                for b_idx in hook_indices:
                    handles.append(lm.blocks[b_idx].register_forward_hook(_make_hook(b_idx)))
                amp_enabled = bool(use_bf16 and dev.type == "cuda")
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    if use_varentropy:
                        out = lm(ids, valid)
                        logits = out[0] if isinstance(out, tuple) else out
                    else:
                        logits = None
                        if hasattr(lm, "embedding") and hasattr(lm, "blocks"):
                            x = lm.embedding(ids)
                            max_idx = hook_indices[-1]
                            for i, blk in enumerate(lm.blocks):
                                x = _extract_hidden_tensor(blk(x, valid), i)
                                if i >= max_idx:
                                    break
                        else:
                            _ = lm(ids, valid)

                missing = [b_idx for b_idx in hook_indices if b_idx not in captured]
                if missing:
                    raise RuntimeError(f"Forward hooks did not fire during cache build: {missing}")

                if need_raw and s < raw_rows:
                    take = min(e, raw_rows) - s
                    for b_idx in range(n_blocks):
                        rt = captured[b_idx][:take].detach().float()
                        max_abs = float(rt.abs().max().item()) if rt.numel() else 0.0
                        rt_dtype = torch.float16 if max_abs <= 30000.0 else torch.float32
                        raw_chunks[b_idx].append(rt.to(rt_dtype).cpu())

                for b_idx in indices:
                    h_t = captured[b_idx]
                    if apply_final_norm_on_last and b_idx == last_idx and hasattr(lm, "norm"):
                        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            h_t = lm.norm(h_t)
                    hf = h_t.detach().float()
                    d_model = int(hf.shape[-1])
                    ms_tok = (hf * hf).mean(dim=-1)
                    tok_norm_chunks[b_idx].append(ms_tok.sqrt().cpu())
                    sq_sum[b_idx] += float(hf.to(torch.float64).pow(2).sum().item())
                    elem_count[b_idx] += int(hf.numel())
                    max_abs = float(hf.abs().max().item()) if hf.numel() else 0.0
                    st_dtype = torch.float16 if max_abs <= 30000.0 else torch.float32
                    h_chunks[b_idx].append(hf.to(st_dtype).cpu())

                if use_varentropy and isinstance(logits, torch.Tensor) and logits.ndim == 3:
                    w_b, ent_s, var_s = _compute_varentropy_weights(logits)
                    w_chunks.append(w_b.cpu())
                    raw_ent_sum += ent_s
                    raw_var_sum += var_s
                else:
                    w_chunks.append(torch.ones((e - s, T), dtype=torch.float32))
                n_tok += int(ids.numel())
            finally:
                for h in handles:
                    h.remove()
    finally:
        if was_train:
            lm.train()

    h_star: dict[int, torch.Tensor] = {}
    base_tok_norm: dict[int, torch.Tensor] = {}
    base_layer_ms: dict[int, float] = {}
    for b_idx in indices:
        h_star[b_idx] = torch.cat(h_chunks[b_idx], dim=0)
        base_tok_norm[b_idx] = torch.cat(tok_norm_chunks[b_idx], dim=0)
        base_layer_ms[b_idx] = max(sq_sum[b_idx] / max(elem_count[b_idx], 1), 1e-12)

    w_tilde = torch.cat(w_chunks, dim=0)
    base_ref_ms = base_layer_ms[last_idx] if last_idx in base_layer_ms else None
    scale_denom: dict[int, float] = {}
    for b_idx in indices:
        if base_ref_ms is not None:
            scale_denom[b_idx] = max(base_layer_ms[b_idx] / base_ref_ms, 1e-12)
        else:
            scale_denom[b_idx] = max(base_layer_ms[b_idx], 1e-12)

    base_all_raw: dict[int, torch.Tensor] | None = None
    if need_raw:
        base_all_raw = {b_idx: torch.cat(raw_chunks[b_idx], dim=0) for b_idx in range(n_blocks)}

    cache_bytes = sum(t.numel() * t.element_size() for t in h_star.values()) + w_tilde.numel() * 4
    cache: dict[str, Any] = {
        "anchor_ids": anchor_ids.detach().cpu(),
        "target_blocks": indices,
        "h_star": h_star,
        "base_tok_norm": base_tok_norm,
        "base_layer_ms": base_layer_ms,
        "scale_denom": scale_denom,
        "w_tilde": w_tilde,
        "apply_final_norm_on_last": bool(apply_final_norm_on_last),
        "last_block_idx": last_idx,
        "stats": {
            "n_rows": int(N),
            "seq_len": int(T),
            "d_model": int(d_model),
            "target_blocks": list(indices),
            "apply_final_norm_on_last": bool(apply_final_norm_on_last),
            "mean_entropy_nats": raw_ent_sum / max(n_tok, 1),
            "mean_varentropy": raw_var_sum / max(n_tok, 1),
            "w_tilde_min": float(w_tilde.min().item()),
            "w_tilde_max": float(w_tilde.max().item()),
            "w_tilde_std": float(w_tilde.std().item()) if w_tilde.numel() > 1 else 0.0,
            "base_layer_ms": {_block_key(k): round(v, 8) for k, v in base_layer_ms.items()},
            "scale_denom": {_block_key(k): round(v, 8) for k, v in scale_denom.items()},
            "h_star_dtypes": {_block_key(k): str(v.dtype) for k, v in h_star.items()},
            "cache_bytes": int(cache_bytes),
            "raw_drift_rows": int(raw_rows),
        },
    }
    if base_all_raw is not None:
        cache["base_all_raw"] = base_all_raw
    return cache


def multidepth_hidden_cfa_loss(
    lm: torch.nn.Module,
    anchor_ids: torch.Tensor,
    cache: dict[str, Any],
    target_blocks: Sequence[int],
    *,
    row_indices: torch.Tensor | None = None,
    use_bf16: bool = True,
    use_varentropy: bool = True,
    normalize_by_base_scale: bool = True,
) -> torch.Tensor:
    """Weighted multi-depth Hidden-CFA loss averaged equally across `target_blocks`.

    For each block l in target_blocks:
      L_l = mean_{b, t} [ w_tilde[b, t] * mean_d((h_l - h_star_l)^2) / denom_l ]
    where denom_l = base_layer_ms[l] / base_layer_ms[last_idx] when last_idx is cached
    (so target_blocks=(7,) has denom_7 == 1.0 and matches cfa_s36.py exactly!).
    Total loss = mean_{l in target_blocks}(L_l).
    """
    indices = _normalize_block_indices(lm, target_blocks)
    for b_idx in indices:
        if b_idx not in cache["h_star"]:
            raise KeyError(f"Block {b_idx} not present in cache['h_star'] (have {sorted(cache['h_star'])})")

    apply_final_norm = bool(cache.get("apply_final_norm_on_last", True))
    captured = capture_block_hiddens(
        lm,
        anchor_ids,
        indices,
        use_bf16=use_bf16,
        apply_final_norm_on_last=apply_final_norm,
    )

    dev = anchor_ids.device
    if row_indices is not None:
        idx_cpu = row_indices.detach().cpu()
        w_src = cache["w_tilde"][idx_cpu]
    else:
        w_src = cache["w_tilde"]
    if w_src.shape[0] != anchor_ids.shape[0]:
        raise ValueError(
            f"w_tilde batch {w_src.shape[0]} != anchor_ids batch {anchor_ids.shape[0]} "
            "(pass row_indices for micro-batching)"
        )
    weights = w_src.to(device=dev, dtype=torch.float32) if use_varentropy else torch.ones_like(w_src, device=dev, dtype=torch.float32)

    scale_denom = cache.get("scale_denom", {})
    total_loss: torch.Tensor | None = None
    for b_idx in indices:
        h_cur = captured[b_idx].float()
        h_ref_src = cache["h_star"][b_idx][idx_cpu] if row_indices is not None else cache["h_star"][b_idx]
        h_ref = h_ref_src.to(device=dev, dtype=torch.float32)
        if h_cur.shape != h_ref.shape:
            raise ValueError(f"Block {b_idx} shape mismatch: got {tuple(h_cur.shape)} vs ref {tuple(h_ref.shape)}")
        diff = h_cur - h_ref
        per_tok = (diff * diff).mean(dim=-1)
        if normalize_by_base_scale:
            denom = max(float(scale_denom.get(b_idx, 1.0)), 1e-12)
            per_tok = per_tok / denom
        blk_loss = (weights * per_tok).mean()
        total_loss = blk_loss if total_loss is None else (total_loss + blk_loss)

    assert total_loss is not None
    return total_loss / float(len(indices))


@torch.no_grad()
def measure_layerwise_hidden_drift(
    lm: torch.nn.Module,
    anchor_ids: torch.Tensor,
    base_all_hiddens: dict[int, torch.Tensor],
    *,
    batch_size: int = 8,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Compute exact FP64 relative L2 hidden drift for every block l in 0..len(lm.blocks)-1.

    Returns {f"block_{l}": ||h^(l) - h_0^(l)||_2 / (||h_0^(l)||_2 + 1e-12)}.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    n_blocks = len(lm.blocks)
    all_indices = tuple(range(n_blocks))
    for l in all_indices:
        if l not in base_all_hiddens:
            raise KeyError(f"base_all_hiddens missing block {l}")

    try:
        dev = next(lm.parameters()).device
    except StopIteration:
        dev = anchor_ids.device

    was_train = lm.training
    lm.eval()
    N = int(anchor_ids.shape[0])
    diff_sq_acc = [0.0] * n_blocks
    base_sq_acc = [0.0] * n_blocks

    try:
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            ids = anchor_ids[s:e].to(dev)
            captured = capture_block_hiddens(
                lm,
                ids,
                all_indices,
                use_bf16=use_bf16,
                apply_final_norm_on_last=False,
            )
            for l in all_indices:
                h_cur = captured[l].detach().to(torch.float64)
                h_ref = base_all_hiddens[l][s:e].to(device=dev, dtype=torch.float64)
                dn = _stable_norm(h_cur - h_ref)
                bn = _stable_norm(h_ref)
                diff_sq_acc[l] += dn * dn
                base_sq_acc[l] += bn * bn
    finally:
        if was_train:
            lm.train()

    return {
        _block_key(l): float(math.sqrt(diff_sq_acc[l]) / (math.sqrt(base_sq_acc[l]) + 1e-12))
        for l in all_indices
    }


def summarize_layerwise_drift(drift: dict[str, float]) -> dict[str, Any]:
    """Summarize interior-vs-final drift ratios for Study 53 Hypothesis H1."""
    if not drift:
        return {}
    pairs = sorted(((int(k.split("_")[-1]), float(v)) for k, v in drift.items()), key=lambda kv: kv[0])
    peak_idx, peak_val = max(pairs, key=lambda kv: kv[1])
    final_idx, final_val = pairs[-1]
    interior = [v for i, v in pairs if i < final_idx]
    mid_late = [v for i, v in pairs if i in (4, 5, 6)]
    return {
        "peak_block": peak_idx,
        "peak_drift": round(peak_val, 8),
        "final_block": final_idx,
        "final_drift": round(final_val, 8),
        "peak_to_final_ratio": round(peak_val / max(final_val, 1e-12), 4),
        "max_interior_drift": round(max(interior), 8) if interior else 0.0,
        "mid_late_peak_drift": round(max(mid_late), 8) if mid_late else 0.0,
    }
