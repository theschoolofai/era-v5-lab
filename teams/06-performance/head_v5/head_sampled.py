"""Sampled-softmax training loss for the production KAS head over a very large vocabulary (E2 option 1). Exact evaluation stays head_ce.fused_kas_ce (kas_v10).

MATH. The production head scores every row v of the dictionary for a hidden h:
    z_v(h) = beta[len_v] * len_v^-1/2 * sum_{p<len_v} S[row_v[p]*32 + p]  +  unigram_v  +  (tok_c h)^T tok_u_v ,     S = h W_out   (cell (p, b) -> column b*32 + p)
    loss   = CE( softcap(z) ) with softcap(z) = c tanh(z / c), c = 15.
Sampled softmax (Jean et al. 2015, TF sampled_softmax_loss with subtract_log_q): draw M units s_1..s_M i.i.d. from a proposal q (shared by the whole batch).
For a position n with target t_n:   logit_t = zc_t - log(M q_t),  logit_s = zc_s - log(M q_s) (an accidental hit s == t_n is masked to -inf),
    loss_n = -logit_t + logsumexp({logit_t} U {logit_s}).      (zc = softcapped z)
E[sum_s exp(logit_s)] = sum_{v != t} exp(zc_v)  (importance weights 1/(M q_v)), so the denominator is an unbiased estimate of the exact one and the loss is consistent as M grows;
with the candidate set equal to the whole vocabulary and q = 1/V, M q = 1 ... see tests: with M = V candidates enumerated (no sampling) and no correction the loss and gradients equal the exact CE.
NOTE (3 Dec, found by the gate test): with target_correct=True (the E2 setting, TF sampled_softmax_loss) the target logit also has log(M q_t) subtracted, so as M -> infinity the loss converges to the CE whose
denominator EXCLUDES the target, not to the exact CE. With target_correct=False the denominator is exp(z_t) + the unbiased estimate of the rest, and the loss converges to the exact CE (the log of the estimate is
still biased at finite M, Jensen). The E2 runs used target_correct=True; which one trains better is open.
Candidate logits use the incidence form: S[:, cells] summed over positions = S @ B with B [8192, M] holding len^-1/2 at the row's cells (fp32, TF32 matmul off in tests).
"""
import torch

CELLS = 8192


def _incidence(rows, lens, cand, dt=torch.float32):
    """B [8192, M]: B[row[p]*32+p, j] = len^-1/2 for candidate j (positions beyond len are masked). rows uint8 [V,32], lens long [V]."""
    r = rows[cand].long()                                      # [M, 32]
    ln = lens[cand]                                            # [M]
    pos = torch.arange(32, device=rows.device)[None, :]
    valid = pos < ln[:, None]
    cell = r * 32 + pos                                        # column index in S (cell (p, b) -> b*32 + p)
    B = torch.zeros(CELLS, len(cand), device=rows.device, dtype=dt)
    col = torch.arange(len(cand), device=rows.device)[:, None].expand_as(cell)
    B.index_put_((cell[valid], col[valid]), (ln.double().rsqrt().to(dt)[:, None].expand_as(cell))[valid], accumulate=True)
    return B


def sample_candidates(q_probs, m, generator=None):
    """Draw the sampled-softmax candidate IDs once for an optimizer step.

    Reuse the returned tensor for every microbatch and head in that step, then
    call this function again for the next step. Passing ``cand`` explicitly
    avoids drawing a different negative set for each loss invocation.
    """
    return torch.multinomial(q_probs, m, replacement=True, generator=generator)


def _resolve_candidates(q_probs, m, generator, cand):
    if m <= 0:
        raise ValueError("m must be positive")
    if cand is None:
        cand = sample_candidates(q_probs, m, generator)
    if cand.ndim != 1 or cand.numel() != m:
        raise ValueError("cand must be a 1D tensor with exactly m candidate IDs")
    if cand.dtype not in (torch.int32, torch.int64):
        raise TypeError("cand must contain integer token IDs")
    return cand


def logits_rows(head, h, S, rows, lens, cand, B=None):
    """z for candidate rows (shared by all positions): [N, M] (before softcap)."""
    dt = h.dtype
    if B is None: B = _incidence(rows, lens, cand, dt)
    z = (S @ B) * head.beta.to(dt)[lens[cand]][None, :] + head.unigram.to(dt)[cand][None, :]
    z = z + (h @ head.tok_c.to(dt).t()) @ head.tok_u.to(dt)[cand].t()
    return z


def target_logit(head, h, S, rows, lens, y):
    r = rows[y].long(); ln = lens[y]
    pos = torch.arange(32, device=y.device)[None, :]
    cell = r * 32 + pos; valid = pos < ln[:, None]
    dt = h.dtype
    g = torch.gather(S, 1, cell) * valid * ln.double().rsqrt().to(dt)[:, None]
    z = g.sum(1) * head.beta.to(dt)[ln] + head.unigram.to(dt)[y] + ((h @ head.tok_c.to(dt).t()) * head.tok_u.to(dt)[y]).sum(1)
    return z


@torch.compiler.disable
def sampled_ce(head, rows, lens, h, y, q_probs, m, generator=None, softcap=15.0, cand=None, correct=True, target_correct=True):
    """h [N, d], y [N] -> mean sampled-softmax loss (scalar, fp32).

    ``q_probs`` is the [V] proposal (sums to 1). Supply ``cand`` to reuse one
    candidate set across multiple microbatch losses in the same optimizer step.
    """
    h = h if h.dtype == torch.float64 else h.float()
    S = h @ head.W_out.to(h.dtype)                                 # [N, 8192]
    cand = _resolve_candidates(q_probs, m, generator, cand)
    zc = softcap * torch.tanh(logits_rows(head, h, S, rows, lens, cand) / softcap)            # [N, M]
    zt = softcap * torch.tanh(target_logit(head, h, S, rows, lens, y) / softcap)              # [N]
    if correct:
        lq = torch.log(m * q_probs.to(h.dtype))
        zc = zc - lq[cand][None, :]
        if target_correct: zt = zt - lq[y]
    hit = cand[None, :] == y[:, None]
    zc = zc.masked_fill(hit, float("-inf"))
    lse = torch.logsumexp(torch.cat([zt[:, None], zc], 1), 1)
    return (lse - zt).mean()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Row-sparse variant (E2): tok_u [V, 64] and unigram [V] are NOT optimizer parameters. Only the rows touched by a step (the candidates and the targets, about 16k of 8.47M)
# are gathered into small leaf tensors, get a gradient, and are updated by a row-wise lazy RMS update (one second-moment scalar per row, per-row step count for the bias correction).
# EXCEPTION to the Muon-only policy, tok_u and unigram only (V5 policy is Muon-only; a dense AdamW state for this table is 6.5 GiB and Muon on it about 0.5 s per step).
@torch.compiler.disable
def sampled_ce_sparse(head, rows, lens, h, y, q_probs, m, generator=None, softcap=15.0, target_correct=True, cand=None):
    """Sparse-row sampled loss; ``cand`` may be reused across one optimizer step."""
    dt = torch.float64 if h.dtype == torch.float64 else torch.float32
    h = h.to(dt)
    S = h @ head.W_out.to(dt)
    cand = _resolve_candidates(q_probs, m, generator, cand)
    U = torch.unique(torch.cat([cand, y]))
    tu = head.tok_u.data[U].to(dt).clone().requires_grad_(True)
    un = head.unigram.data[U].to(dt).clone().requires_grad_(True)
    cl = torch.searchsorted(U, cand); yl = torch.searchsorted(U, y)
    B = _incidence(rows, lens, cand, dt)
    tc = h @ head.tok_c.to(dt).t()
    zc = (S @ B) * head.beta.to(dt)[lens[cand]][None, :] + un[cl][None, :] + tc @ tu[cl].t()
    zc = softcap * torch.tanh(zc / softcap)
    zt = target_logit_rows(head, h, S, rows, lens, y, un[yl], tu[yl], tc)
    zt = softcap * torch.tanh(zt / softcap)
    lq = torch.log(m * q_probs.to(dt))
    zc = (zc - lq[cand][None, :]).masked_fill(cand[None, :] == y[:, None], float("-inf"))
    ztc = zt - lq[y] if target_correct else zt
    lse = torch.logsumexp(torch.cat([ztc[:, None], zc], 1), 1)
    head._pending.append((U, tu, un))
    return (lse - ztc).mean()


def target_logit_rows(head, h, S, rows, lens, y, un_y, tu_y, tc):
    dt = h.dtype
    r = rows[y].long(); ln = lens[y]
    pos = torch.arange(32, device=y.device)[None, :]
    cell = r * 32 + pos; valid = pos < ln[:, None]
    g = torch.gather(S, 1, cell) * valid * ln.double().rsqrt().to(dt)[:, None]
    return g.sum(1) * head.beta.to(dt)[ln] + un_y + (tc * tu_y).sum(1)


def init_sparse_state(head):
    V = head.out_features
    head._pending = []
    head.register_buffer("_v_tu", torch.zeros(V, device=head.tok_u.device), persistent=False)
    head.register_buffer("_v_un", torch.zeros(V, device=head.tok_u.device), persistent=False)
    head.register_buffer("_n_row", torch.zeros(V, dtype=torch.int32, device=head.tok_u.device), persistent=False)
    head.tok_u.requires_grad_(False); head.unigram.requires_grad_(False)


def sparse_state_dict(head):
    """Sparse optimizer moments and row counters (#1888). Not in nn.Module state_dict (persistent=False)."""
    return {
        "_v_tu": head._v_tu.detach().clone(),
        "_v_un": head._v_un.detach().clone(),
        "_n_row": head._n_row.detach().clone(),
    }


def load_sparse_state_dict(head, state):
    """Restore the three sparse buffers from sparse_state_dict (or an equivalent mapping)."""
    head._v_tu.copy_(state["_v_tu"])
    head._v_un.copy_(state["_v_un"])
    head._n_row.copy_(state["_n_row"])


@torch.no_grad()
def sparse_apply(head, lr, beta2=0.95, eps=1e-8, clip=1.0):
    """One lazy row-wise update per optimizer step from all pending microbatch grads (#1888).

    Pending entries are merged per row (active grads summed) so accumulation does not apply the RMS step twice
    on a shared row. Call once after the optimizer step for the full accumulation window.
    """
    entries = []
    for pending in head._pending:
        if len(pending) == 3:  # sampled_ce_sparse: every sampled/target row is active.
            U, tu, un = pending
            active = torch.ones(U.shape[0], dtype=torch.bool, device=U.device)
        else:
            U, tu, un, active = pending
        if tu.grad is None:
            continue
        entries.append((U, tu.grad, un.grad, active))
    head._pending = []
    if not entries:
        return

    all_U = torch.unique(torch.cat([e[0] for e in entries]))
    width = entries[0][1].shape[1]
    g_tu = torch.zeros(all_U.shape[0], width, device=all_U.device, dtype=entries[0][1].dtype)
    g_un = torch.zeros(all_U.shape[0], device=all_U.device, dtype=entries[0][2].dtype)
    active_any = torch.zeros(all_U.shape[0], dtype=torch.bool, device=all_U.device)
    for U, gt, gu, active in entries:
        idx = torch.searchsorted(all_U, U)
        if active.any():
            aidx = idx[active]
            g_tu.index_add_(0, aidx, gt[active])
            g_un.index_add_(0, aidx, gu[active])
            active_any[aidx] = True

    U = all_U
    active = active_any
    count = head._n_row[U].to(torch.float32) + active.to(torch.float32)
    bc = 1.0 - beta2 ** count
    safe_bc = torch.where(active, bc, torch.ones_like(bc))

    g = g_tu
    old_v_tu = head._v_tu[U]
    new_v_tu = beta2 * old_v_tu + (1 - beta2) * (g * g).mean(1)
    new_v_tu = torch.where(active, new_v_tu, old_v_tu)
    old_tu = head.tok_u.data[U]
    next_tu = old_tu - (lr * g / ((new_v_tu / safe_bc).sqrt()[:, None] + eps)).to(old_tu.dtype)
    head.tok_u.data[U] = torch.where(active[:, None], next_tu, old_tu)
    head._v_tu[U] = new_v_tu

    gu = g_un
    old_v_un = head._v_un[U]
    new_v_un = beta2 * old_v_un + (1 - beta2) * gu * gu
    new_v_un = torch.where(active, new_v_un, old_v_un)
    old_un = head.unigram.data[U]
    next_un = old_un - (lr * gu / ((new_v_un / safe_bc).sqrt() + eps)).to(old_un.dtype)
    head.unigram.data[U] = torch.where(active, next_un, old_un)
    head._v_un[U] = new_v_un
    head._n_row[U] = count.to(head._n_row.dtype)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Piece 2 (3 Dec): the production call shape. Same maths as sampled_ce / sampled_ce_sparse, but (a) several heads at once (NTP + MTP: pairs [(h_k, y_k, w_k)]) that share ONE candidate sample,
# ONE incidence matrix and one gather of the touched rows, (b) the step's row-dropout scale (head._row_mask = mask / keep, [V, 1], drawn once per step by head.begin_step()) applied to tok_u,
# (c) ignore_index targets skipped (the mean is over the valid rows of each head; none valid = loss 0 and zero gradients), as in head_ce.fused_kas_ce_multi.
@torch.compiler.disable
def sampled_ce_multi(head, rows, lens, pairs, q_probs, m, generator=None, softcap=15.0, target_correct=True, sparse=False, ignore_index=-100, cand=None):
    """Sampled loss for several weighted heads, sharing the supplied or sampled candidates."""
    h0 = pairs[0][0]
    dt = torch.float64 if h0.dtype == torch.float64 else torch.float32
    cand = _resolve_candidates(q_probs, m, generator, cand)
    valid_targets = [(y, y != ignore_index) for _, y, _ in pairs]
    safe = [torch.where(valid, y, torch.zeros_like(y)) for y, valid in valid_targets]
    U = torch.unique(torch.cat([cand] + safe))
    rs = None
    if head.training and getattr(head, "tok_dropout", 0.0) > 0.0:
        if head._row_mask is None: raise RuntimeError("sampled_ce_multi in training mode needs an open head step (head.begin_step())")
        rs = head._row_mask.to(dt)[U]                                            # [U, 1]
    if sparse:
        tu = head.tok_u.data[U].to(dt).clone().requires_grad_(True); un = head.unigram.data[U].to(dt).clone().requires_grad_(True)
    else:
        tu = head.tok_u.to(dt)[U]; un = head.unigram.to(dt)[U]
    tu_eff = tu * rs if rs is not None else tu
    cl = torch.searchsorted(U, cand)
    gather = (lambda ids: head.rows_for(ids)) if rows is None else (lambda ids: (rows[ids], lens[ids]))
    rc, lc = gather(cand)
    B = _incidence(rc, lc, torch.arange(len(cand), device=cand.device), dt)
    lq = torch.log(m * q_probs.to(dt))
    beta = head.beta.to(dt); W = head.W_out.to(dt); tck = head.tok_c.to(dt).t()
    total = None
    for (h, y, w), ys in zip(pairs, safe):
        h = h.to(dt); S = h @ W; tc = h @ tck
        zc = (S @ B) * beta[lc][None, :] + un[cl][None, :] + tc @ tu_eff[cl].t()
        zc = softcap * torch.tanh(zc / softcap) - lq[cand][None, :]
        yl = torch.searchsorted(U, ys)
        ry, ly = gather(ys)
        zt = target_logit_rows(head, h, S, ry, ly, torch.arange(len(ys), device=ys.device), un[yl], tu_eff[yl], tc)
        zt = softcap * torch.tanh(zt / softcap)
        if target_correct: zt = zt - lq[ys]
        zc = zc.masked_fill(cand[None, :] == ys[:, None], float("-inf"))
        per = torch.logsumexp(torch.cat([zt[:, None], zc], 1), 1) - zt
        valid = (y != ignore_index).to(dt)
        loss = (per * valid).sum() / valid.sum().clamp(min=1.0)
        total = w * loss if total is None else total + w * loss
    if sparse:
        # The zero IDs above are safe indexing placeholders for ignored targets.
        # They must not become active rows in the sparse optimizer. Sampled
        # candidates are active only if some target contributes to the loss.
        # Keep this as a tensor mask to avoid a device-to-host sync for an
        # all-ignored batch.
        has_valid_target = torch.zeros((), dtype=torch.bool, device=U.device)
        has_valid_zero_target = torch.zeros_like(has_valid_target)
        for y, valid in valid_targets:
            has_valid_target |= valid.any()
            has_valid_zero_target |= ((y == 0) & valid).any()
        candidate_active = torch.isin(U, cand) & has_valid_target
        target_active = torch.isin(U, torch.cat(safe)) & ((U != 0) | has_valid_zero_target)
        head._pending.append((U, tu, un, candidate_active | target_active))
    return total
