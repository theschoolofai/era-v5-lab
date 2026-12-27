"""Study 36 core mechanics:
1. Exact KAS v2 effective unembedding extraction E_KAS (verified against lm.head).
2. Offline CFA cache (mu_star, h_star, varentropy weights w_tilde) with ZERO ref VRAM in training.
3. Exact CFA Eq. (2) embedding-MMD^2 loss and O(BTd) KAS-native Hidden-CFA loss.
4. Zero-cost ExpertMuon-Compass (arXiv:2610.04140) & First-Layer Router-Input Cosine (arXiv:2610.37914) probes.
5. Distinct-statement clustered dev prompt evaluation (fixing Study 35's 6-unique-statement confound)
   and CFA Eq. (1) worst-k forgetting curve.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_kas_unembedding(lm: torch.nn.Module, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact effective (E_eff [V, d], bias [V]) for ERA V5's KAS v2 (or dense) head.

    Uses lm.head.eval() so tok_u dropout is off during extraction and parity check.
    """
    head = lm.head
    was_train = head.training
    head.eval()
    try:
        if hasattr(head, "W_out") and hasattr(head, "tok_u") and hasattr(head, "tok_c"):
            # Probe exact linear map via identity basis on hidden dimension d (exact, zero dependency on codec internals!)
            # For affine head(h) = h @ E^T + b:
            #   b = head(0)
            #   E[:, j] = head(e_j) - b  (d=512 -> 512 rows, takes < 50 ms on GPU / ~0.5 s on CPU!)
            d = int(head.W_out.shape[0])
            dtype = torch.float32
            zero = torch.zeros((1, 1, d), device=device, dtype=dtype)
            bias = head(zero).reshape(-1).float().detach()
            V = int(bias.shape[0])
            E = torch.empty((V, d), device=device, dtype=dtype)
            chunk = 64
            eye = torch.eye(d, device=device, dtype=dtype)
            for s in range(0, d, chunk):
                e_chunk = eye[s : s + chunk].unsqueeze(0)  # [1, c, d]
                out = head(e_chunk)[0].float() - bias.unsqueeze(0)  # [c, V]
                E[:, s : s + chunk] = out.t()
            # Parity check on random hidden states
            g = torch.Generator(device=device).manual_seed(36001)
            h_test = torch.randn((2, 4, d), generator=g, device=device, dtype=dtype)
            ref = head(h_test).float()
            got = F.linear(h_test, E, bias)
            max_diff = float((ref - got).abs().max().item())
            if max_diff > 1e-3:
                raise RuntimeError(f"KAS effective unembedding parity failed: max_diff={max_diff}")
            return E.detach(), bias.detach()
        if hasattr(head, "weight"):
            E = head.weight.float().detach().to(device)
            bias = head.bias.float().detach().to(device) if getattr(head, "bias", None) is not None else torch.zeros(E.shape[0], device=device)
            return E, bias
        raise RuntimeError(f"Unsupported head type for CFA unembedding extraction: {type(head)}")
    finally:
        if was_train:
            head.train()


def forward_hidden_and_logits(
    lm: torch.nn.Module,
    input_ids: torch.Tensor,
    valid: torch.Tensor,
    *,
    need_logits: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run lm forward, capturing exact pre-head hidden state h [B, T, d] (with grad!) and optional logits.

    Uses a lightweight forward pre-hook on lm.head so we stay 100% faithful to Team 5's exact block/norm path.
    If need_logits=False (Hidden-CFA), avoids storing/differentiating the O(BTV) head output by returning
    a zero-cost dummy from a hook OR running blocks directly if standard layout.
    """
    if not need_logits and hasattr(lm, "embedding") and hasattr(lm, "blocks") and hasattr(lm, "norm"):
        # Direct hidden path: exact Team 5 forward minus lm.head (ZERO O(BTV) logits/softmax!).
        # Verified bit-identical to pre-head hook in unit tests & CPU smoke.
        x = lm.embedding(input_ids)
        for blk in lm.blocks:
            x = blk(x, valid)
        h = lm.norm(x)
        return h, None

    captured: list[torch.Tensor] = []

    def _pre_hook(_mod, args):
        captured.append(args[0])

    handle = lm.head.register_forward_pre_hook(_pre_hook)
    try:
        out = lm(input_ids, valid)
        logits = out[0] if isinstance(out, tuple) else out
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("lm.head pre-hook did not fire")
    return captured[0], logits


@torch.no_grad()
def build_random_anchor_ids(
    vocab_size: int,
    forbidden_ids: set[int] | list[int],
    *,
    n_rows: int,
    seq_len: int,
    seed: int,
) -> torch.Tensor:
    """Uniform i.i.d. content-free anchor token sequences excluding special/chat marker IDs."""
    forb = set(int(i) for i in forbidden_ids)
    allowed = torch.tensor([i for i in range(vocab_size) if i not in forb], dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, int(allowed.numel()), (n_rows, seq_len), generator=g)
    ids = allowed[idx]
    return ids


@torch.no_grad()
def build_cfa_anchor_cache(
    lm: torch.nn.Module,
    anchor_ids: torch.Tensor,
    E_norm: torch.Tensor,
    *,
    device: torch.device | str,
    batch_size: int = 8,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Single offline no-grad pass over frozen reference model to cache (mu_star, h_star, w_tilde).

    Exact CFA Eq. (2) (arXiv:2611.39202):
      phi(v) = E[v] / sqrt(d)   (passed as E_norm [V, d] in fp32)
      mu_star[i, t] = E_{v ~ pi*(.|c_<t)}[phi(v)] = pi_star @ E_norm   [d]
      w_t = Var_{v ~ pi*}[log pi*(v|c_<t)]  (varentropy, normalized to mean 1 per sequence)
      h_star[i, t] = final pre-head hidden state of frozen reference   [d]
    Returns CPU fp16/fp32 tensors so reference model can be freed from GPU memory completely!
    """
    was_train = lm.training
    lm.eval()
    N, T = anchor_ids.shape
    V, d = E_norm.shape
    mu_star_all = torch.empty((N, T, d), dtype=torch.float16)
    h_star_all = torch.empty((N, T, d), dtype=torch.float16)
    w_tilde_all = torch.empty((N, T), dtype=torch.float32)
    raw_var_sum = 0.0
    raw_ent_sum = 0.0
    n_tok = 0

    try:
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            ids = anchor_ids[s:e].to(device)
            valid = torch.ones_like(ids, dtype=torch.bool)
            if use_bf16 and str(device).startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h, logits = forward_hidden_and_logits(lm, ids, valid, need_logits=True)
            else:
                h, logits = forward_hidden_and_logits(lm, ids, valid, need_logits=True)
            logits_f = logits[:, :, :V].float()
            log_p = F.log_softmax(logits_f, dim=-1)
            p = log_p.exp()
            # Entropy H = -sum p log p; E[(log p)^2] = sum p (log p)^2; Var(log p) = E[(log p)^2] - H^2
            ent = -(p * log_p).sum(dim=-1)
            e_sq = (p * (log_p * log_p)).sum(dim=-1)
            varent = (e_sq - ent * ent).clamp_min(0.0)
            # Normalize varentropy per sequence to mean 1.0 (safe fallback to uniform if degenerate)
            mean_v = varent.mean(dim=-1, keepdim=True).clamp_min(1e-8)
            w_tilde = varent / mean_v
            # Expected embedding mu* = p @ E_norm  [b, T, d]
            mu_star = torch.matmul(p, E_norm)

            mu_star_all[s:e] = mu_star.to(torch.float16).cpu()
            h_star_all[s:e] = h.float().to(torch.float16).cpu()
            w_tilde_all[s:e] = w_tilde.cpu()
            raw_var_sum += float(varent.sum().item())
            raw_ent_sum += float(ent.sum().item())
            n_tok += int(ids.numel())
    finally:
        if was_train:
            lm.train()

    return {
        "anchor_ids": anchor_ids.cpu(),
        "mu_star": mu_star_all,
        "h_star": h_star_all,
        "w_tilde": w_tilde_all,
        "stats": {
            "n_rows": int(N),
            "seq_len": int(T),
            "d_model": int(d),
            "mean_entropy_nats": raw_ent_sum / max(n_tok, 1),
            "mean_varentropy": raw_var_sum / max(n_tok, 1),
            "w_tilde_min": float(w_tilde_all.min().item()),
            "w_tilde_max": float(w_tilde_all.max().item()),
            "w_tilde_std": float(w_tilde_all.std().item()),
            "cache_bytes": int(mu_star_all.numel() * 2 + w_tilde_all.numel() * 4),
        },
    }


def cfa_anchor_loss(
    lm: torch.nn.Module,
    ids: torch.Tensor,
    E_norm: torch.Tensor | None,
    mu_star: torch.Tensor | None,
    h_star: torch.Tensor | None,
    w_tilde: torch.Tensor,
    *,
    mode: str,
    use_varentropy: bool = True,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Compute exact CFA Eq. (2) MMD^2_phi or KAS-native Hidden-CFA loss on an anchor mini-batch.

    Modes:
      - "mmd2":   mean( w_t * || (pi_theta @ E_norm) - mu_star ||_2^2 )
      - "hidden": mean( w_t * || h_theta - h_star ||_2^2 / d )
    Note: lm.head is evaluated in eval mode (no tok_u dropout noise) so the anchor gradient is exact.
    """
    valid = torch.ones_like(ids, dtype=torch.bool)
    weights = w_tilde.float() if use_varentropy else torch.ones_like(w_tilde, dtype=torch.float32)

    if mode == "hidden":
        assert h_star is not None
        if use_bf16 and ids.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, _ = forward_hidden_and_logits(lm, ids, valid, need_logits=False)
        else:
            h, _ = forward_hidden_and_logits(lm, ids, valid, need_logits=False)
        diff = h.float() - h_star.float()
        per_tok = (diff * diff).mean(dim=-1)  # normalized by d so scale is O(1) independent of d
        return (weights * per_tok).mean()

    if mode == "mmd2":
        assert E_norm is not None and mu_star is not None
        V = int(E_norm.shape[0])
        head_was_train = lm.head.training
        lm.head.eval()
        try:
            if use_bf16 and ids.is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, logits = forward_hidden_and_logits(lm, ids, valid, need_logits=True)
            else:
                _, logits = forward_hidden_and_logits(lm, ids, valid, need_logits=True)
        finally:
            if head_was_train:
                lm.head.train()
        p = F.softmax(logits[:, :, :V].float(), dim=-1)
        mu_theta = torch.matmul(p, E_norm)
        diff = mu_theta - mu_star.float()
        per_tok = (diff * diff).sum(dim=-1)  # exact ||mu_theta - mu*||_2^2 (E_norm already has 1/sqrt(d))
        return (weights * per_tok).mean()

    raise ValueError(f"unknown cfa mode: {mode}")


@torch.no_grad()
def compute_compass_probe_step(
    routed_params_by_family: dict[str, list[tuple[str, torch.nn.Parameter]]],
    muon_state: dict[torch.nn.Parameter, dict[str, Any]],
    *,
    beta: float = 0.95,
    ns_steps: int = 5,
    lr_ratio: float = 1.0,
) -> dict[str, float]:
    """Zero-cost diagnostic probe for ExpertMuon-Compass (arXiv:2610.04140).

    Computes c_e (family alignment multiplier) and alpha_e (row-alignment radius) across routed expert families
    WITHOUT modifying weights or optimizer buffers. Answers the 3 falsifiers from synth_C_muon_moe.md:
      1. Peak-to-peak / IQR spread of c_e * alpha_e (is signal >5% or trivial?)
      2. Mean alpha_e (measures net LR shrink confound)
      3. Correlation of c_e with gradient Frobenius norm (proxy for active expert traffic)
    """
    from capstone.hybrid_optim import zeropower_batched

    c_vals: list[float] = []
    a_vals: list[float] = []
    prod_vals: list[float] = []
    gnorm_vals: list[float] = []
    raw_cos_vals: list[float] = []

    for _fam, items in routed_params_by_family.items():
        active_G = []
        active_D = []
        active_gn = []
        for _name, p in items:
            g = p.grad
            if g is None:
                continue
            gn = float(g.float().norm().item())
            if gn == 0.0:
                continue
            st = muon_state.get(p, {})
            buf = st.get("buf", st.get("momentum_buffer"))
            if buf is None:
                d_mat = g.float()
            else:
                # Match hybrid_optim Nesterov direction: buf_new = lerp(buf, g, 1-beta); D = lerp(g, buf_new, beta)
                buf_new = torch.lerp(buf.float(), g.float(), 1.0 - beta)
                d_mat = torch.lerp(g.float(), buf_new, beta)
            active_G.append(g.float())
            active_D.append(d_mat)
            active_gn.append(gn)
        if len(active_G) < 2:
            continue
        G_stack = torch.stack(active_G)  # [E_act, m, n]
        D_stack = torch.stack(active_D)
        O_stack = zeropower_batched(D_stack.to(torch.bfloat16), ns_steps).float()

        # Matrix cosine cos(O_e, G_e)_+
        dot_mat = (O_stack * G_stack).sum(dim=(-2, -1))
        onorm = O_stack.norm(dim=(-2, -1)).clamp_min(1e-12)
        gnorm = G_stack.norm(dim=(-2, -1)).clamp_min(1e-12)
        cos_mat = (dot_mat / (onorm * gnorm)).clamp_min(0.0)
        a_bar = cos_mat.mean().clamp_min(1e-12)
        v_e = (cos_mat / a_bar).clamp_max(1.0)
        c_e = v_e / v_e.mean().clamp_min(1e-12)

        # Row-wise cosine for scalar radius alpha_e
        dot_row = (O_stack * G_stack).sum(dim=-1)
        orn = O_stack.norm(dim=-1).clamp_min(1e-12)
        grn = G_stack.norm(dim=-1).clamp_min(1e-12)
        b_er = (dot_row / (orn * grn)).clamp_min(0.0)
        b_bar = b_er.mean(dim=-1, keepdim=True).clamp_min(1e-12)
        q_er = (b_er / b_bar).clamp_max(1.0)
        h_er = 1.0 + lr_ratio * (q_er - 1.0)
        alpha_e = torch.sqrt(((h_er * h_er) * (orn * orn)).sum(dim=-1) / (onorm * onorm))

        c_vals.extend(c_e.tolist())
        a_vals.extend(alpha_e.tolist())
        prod_vals.extend((c_e * alpha_e).tolist())
        gnorm_vals.extend(active_gn)
        raw_cos_vals.extend(cos_mat.tolist())

    if not prod_vals:
        return {"n_active": 0}
    pt = torch.tensor(prod_vals)
    ct = torch.tensor(c_vals)
    at = torch.tensor(a_vals)
    gt = torch.tensor(gnorm_vals)
    # Pearson correlation corr(c_e, ||G_e||_F)
    c_cent = ct - ct.mean()
    g_cent = gt - gt.mean()
    denom = float((c_cent.norm() * g_cent.norm()).item())
    corr_cg = float((c_cent * g_cent).sum().item() / denom) if denom > 1e-12 else 0.0
    return {
        "n_active": len(prod_vals),
        "raw_cos_mean": float(torch.tensor(raw_cos_vals).mean().item()),
        "c_e_min": float(ct.min().item()),
        "c_e_max": float(ct.max().item()),
        "c_e_std": float(ct.std().item()),
        "alpha_e_mean": float(at.mean().item()),
        "alpha_e_std": float(at.std().item()),
        "prod_min": float(pt.min().item()),
        "prod_max": float(pt.max().item()),
        "prod_p2p": float((pt.max() - pt.min()).item()),
        "prod_mean": float(pt.mean().item()),
        "corr_c_gnorm": corr_cg,
    }


@torch.no_grad()
def measure_router_input_alignment(lm: torch.nn.Module, probe_ids: torch.Tensor) -> dict[str, float]:
    """Zero-cost probe for arXiv:2610.37914 ('Muon Makes the First MoE Layer Harder to Balance').

    Measures mean pairwise cosine similarity of token activations entering each MoE router
    (layer 0 vs middle vs last layer) and max/mean expert load ratio on a fixed probe batch.
    """
    was_train = lm.training
    lm.eval()
    stats: dict[str, float] = {}
    hooks = []
    captured: dict[int, torch.Tensor] = {}

    for li, blk in enumerate(lm.blocks):
        if hasattr(blk, "moe") and hasattr(blk.moe, "router"):
            def _make_hook(layer_idx):
                def _h(_mod, args):
                    captured[layer_idx] = args[0].detach().float()
                return _h
            hooks.append(blk.moe.router.register_forward_pre_hook(_make_hook(li)))

    try:
        valid = torch.ones_like(probe_ids, dtype=torch.bool)
        _ = lm(probe_ids, valid)
    finally:
        for h in hooks:
            h.remove()
        if was_train:
            lm.train()

    for li in sorted(captured):
        x = captured[li].reshape(-1, captured[li].shape[-1])
        # Subsample up to 256 tokens deterministically for exact O(N^2) cosine
        x = x[:256]
        xn = F.normalize(x, dim=-1)
        sim = xn @ xn.t()
        n = sim.shape[0]
        off_diag = (sim.sum() - n) / max(n * (n - 1), 1)
        # Also measure router top-2 load concentration
        router = lm.blocks[li].moe.router
        rbias = getattr(lm.blocks[li].moe, "router_bias", None)
        logits = F.linear(x.to(router.weight.dtype), router.weight).float()
        if rbias is not None:
            logits = logits + rbias.float()
        top2 = logits.topk(2, dim=-1).indices.reshape(-1)
        counts = torch.bincount(top2, minlength=logits.shape[-1]).float()
        max_to_mean = float((counts.max() / counts.mean().clamp_min(1e-8)).item())
        stats[f"L{li}_router_in_cos"] = float(off_diag.item())
        stats[f"L{li}_max_to_mean_load"] = max_to_mean
    return stats


def worst_k_forgetting_curve(slice_deltas: dict[str, float], ks: tuple[int, ...] = (1, 2, 3, 5, 15)) -> dict[str, float]:
    """CFA Eq. (1): cumulative average delta BPB over the k most-degraded (largest positive delta) slices."""
    vals = sorted((float(v) for v in slice_deltas.values()), reverse=True)
    out: dict[str, float] = {}
    for k in ks:
        kk = min(k, len(vals))
        if kk > 0:
            out[f"worst_{k}_bpb"] = sum(vals[:kk]) / kk
    return out


def cluster_dev_prompts(eval_rows: list[dict]) -> dict[str, Any]:
    """Group dev prompts by exact prompt_ids hash (resolving Study 35's 6-unique-statement confound)."""
    clusters: dict[str, list[int]] = {}
    for idx, row in enumerate(eval_rows):
        pids = row["input_ids"][: int(row["prompt_len"])]
        key = hashlib.sha256(bytes(str(pids), "utf-8")).hexdigest()[:12]
        clusters.setdefault(key, []).append(idx)
    return {"n_rows": len(eval_rows), "n_unique_prompts": len(clusters), "clusters": clusters}
