from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data_s64 import MODEL_ID, MODEL_REV, build, digest, score, tokenizer
from rlsd_s64 import (
    StrictMuonOnlyBF16SR,
    compute_group_advantages,
    compute_rlsd_multipliers,
    generator,
    rlsd_surrogate_loss,
    verify_gpu_sr_parity,
)

MAX_NEW_TOKENS = 448
MATRIX_COUNT = 3136
ORDERS = {6411: "SGDP", 6412: "PDGS"}


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def write_sha256sums(out_dir: Path) -> None:
    files = sorted(
        p
        for p in out_dir.iterdir()
        if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(".tmp")
    )
    lines = []
    for p in files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.name}\n")
    tmp = out_dir / "SHA256SUMS.txt.tmp"
    tmp.write_text("".join(lines))
    tmp.replace(out_dir / "SHA256SUMS.txt")


class FP32Head(nn.Linear):
    """Keep frozen lm_head weights in BF16 while exposing exact unrounded FP32 logits."""

    def cache_weight(self):
        self.weight.requires_grad_(False)
        if not hasattr(self, "_weight_fp32"):
            self.register_buffer(
                "_weight_fp32",
                self.weight.detach().float().contiguous(),
                persistent=False,
            )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "_weight_fp32"):
            self.cache_weight()
        return nn.functional.linear(hidden.float(), self._weight_fp32)


HEAD_CHUNK = 32


def token_logprobs(head, hidden, labels):
    # Reduce each projection immediately. Recompute chunks on backward so the
    # student never saves all T x vocab logits or T/chunk copies of the head.
    def project(h, targets):
        logits = head(h)
        return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(
            logits, -1
        )

    chunks = []
    for h, targets in zip(
        hidden.split(HEAD_CHUNK, 1), labels.split(HEAD_CHUNK, 1), strict=True
    ):
        if torch.is_grad_enabled():
            chunks.append(checkpoint(project, h, targets, use_reentrant=False))
        else:
            chunks.append(project(h, targets))
    return torch.cat(chunks, dim=1)


def configure_olmoe_model(model: nn.Module) -> None:
    """Apply Study 64 model configuration: dropout off, FP32Head, non-reentrant grad checkpointing."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        model.lm_head.__class__ = FP32Head
        model.lm_head.cache_weight()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.eval()


def build_counter_uniforms(
    *,
    seed: int,
    purpose: str,
    step: int,
    problem_ids: list[int],
    draw_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    values = np.stack(
        [
            generator("s64", purpose, seed, step, pid, draw).random(
                max_new_tokens, dtype=np.float32
            )
            for pid, draw in zip(problem_ids, draw_ids, strict=True)
        ]
    )
    return torch.from_numpy(values).to(device)


def left_pad_sequences(
    seqs: list[tuple[int, ...]], pad_id: int, device: torch.device, width=None
) -> tuple[torch.Tensor, torch.Tensor]:
    B = len(seqs)
    max_len = width or max(len(s) for s in seqs)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        L = len(s)
        ids[i, max_len - L :] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, max_len - L :] = 1
    return ids, mask


def compute_positions(mask: torch.Tensor) -> torch.Tensor:
    return (mask.long().cumsum(dim=1) - 1).masked_fill(mask == 0, 0)


@dataclass
class GenBatch:
    gen_ids: torch.Tensor  # [B, T_gen] token IDs (post-EOS filled with pad_id)
    valid_mask: (
        torch.Tensor
    )  # [B, T_gen] bool (True on response tokens incl. first EOS)
    ended_eos: torch.Tensor  # [B] bool
    texts: list[str]


@torch.no_grad()
def generate_counter_stream(
    model: nn.Module,
    tokenizer: Any,
    prompt_seqs: list[tuple[int, ...]],
    *,
    seed: int,
    purpose: str,
    step: int,
    problem_ids: list[int],
    draw_ids: list[int],
    max_new_tokens: int = MAX_NEW_TOKENS,
    probe_full_horizon=False,
) -> GenBatch:
    """Batched KV-cached generation with full FP32 categorical softmax (T=1, no filtering) and stateless counter stream."""
    model.eval()
    device = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    B = len(prompt_seqs)

    p_ids, p_mask = left_pad_sequences(prompt_seqs, pad_id, device)
    u_all_t = build_counter_uniforms(
        seed=seed,
        purpose=purpose,
        step=step,
        problem_ids=problem_ids,
        draw_ids=draw_ids,
        max_new_tokens=max_new_tokens,
        device=device,
    ).T.contiguous()

    gen_ids = torch.full((B, max_new_tokens), pad_id, dtype=torch.long, device=device)
    valid_mask = torch.zeros((B, max_new_tokens), dtype=torch.bool, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    # Prefill
    pos_ids = compute_positions(p_mask)
    cur_mask = p_mask
    out = model.model(
        input_ids=p_ids,
        attention_mask=cur_mask,
        position_ids=pos_ids,
        use_cache=True,
    )
    past_kv = out.past_key_values
    last_h = out.last_hidden_state[:, -1, :]
    next_pos = pos_ids[:, -1:] + 1  # [B, 1]

    any_nonfinite = torch.zeros((), device=device, dtype=torch.bool)
    t_actual = 0
    for t in range(max_new_tokens):
        t_actual = t + 1
        logits_fp32 = model.lm_head(last_h).float()  # [B, V]
        any_nonfinite = any_nonfinite | (~torch.isfinite(logits_fp32).all())
        log_probs = torch.log_softmax(logits_fp32, dim=-1)
        probs = torch.exp(log_probs)
        cdf = torch.cumsum(probs, dim=-1)
        cdf[:, -1] = 1.0
        u_col = u_all_t[t].unsqueeze(1)
        next_tok = (
            torch.searchsorted(cdf, u_col, right=True)
            .squeeze(-1)
            .clamp_max(logits_fp32.shape[-1] - 1)
        )

        active = ~finished
        gen_ids[:, t] = torch.where(active, next_tok, torch.full_like(next_tok, pad_id))
        valid_mask[:, t] = active

        just_ended = active & (next_tok == eos_id)
        finished = finished | just_ended

        if t + 1 == max_new_tokens:
            break
        if not probe_full_horizon and (t + 1) % 8 == 0 and bool(finished.all()):
            break

        # Advance KV cache by 1 token
        cur_mask = torch.cat([cur_mask, active.long()[:, None]], dim=1)
        step_in = torch.where(active, next_tok, torch.full_like(next_tok, pad_id))[
            :, None
        ]
        out = model.model(
            input_ids=step_in,
            attention_mask=cur_mask,
            position_ids=next_pos,
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        last_h = out.last_hidden_state[:, -1, :]
        next_pos = next_pos + active.long()[:, None]
    if bool(any_nonfinite):
        raise FloatingPointError("nonfinite decode logits")
    gen_ids = gen_ids[:, :t_actual]
    valid_mask = valid_mask[:, :t_actual]

    # Preserve all other special tokens so they cannot hide trailing prose.
    ended = finished.cpu()
    lengths = valid_mask.sum(1).cpu() - ended.long()
    rows = [row[:n] for row, n in zip(gen_ids.tolist(), lengths.tolist(), strict=True)]
    texts = tokenizer.batch_decode(rows, skip_special_tokens=False)

    return GenBatch(
        gen_ids=gen_ids,
        valid_mask=valid_mask,
        ended_eos=ended,
        texts=texts,
    )


def _concat_prompt_and_gen(
    prompt_seqs: list[tuple[int, ...]],
    gen_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    pad_id: int,
    device: torch.device,
    width=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad prompts, append gen_ids, and build response target mask aligned to shifted logits."""
    p_ids, p_mask = left_pad_sequences(prompt_seqs, pad_id, device, width)
    full_ids = torch.cat([p_ids, gen_ids.to(device)], dim=1)
    full_mask = torch.cat([p_mask, valid_mask.long().to(device)], dim=1)
    P = p_ids.shape[1]
    resp_mask = torch.zeros_like(full_mask, dtype=torch.bool)
    resp_mask[:, P:] = valid_mask.to(device)
    return full_ids, full_mask, resp_mask


def forward_response_logprobs(
    model: nn.Module,
    prompt_seqs: list[tuple[int, ...]],
    gen_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    pad_id: int,
    device: torch.device,
    width=None,
) -> torch.Tensor:
    """Compute exact FP32 log-probs [B, T_gen] for each response token (0 on invalid positions)."""
    full_ids, full_mask, _resp_mask = _concat_prompt_and_gen(
        prompt_seqs, gen_ids, valid_mask, pad_id, device, width
    )
    pos_ids = compute_positions(full_mask)
    hidden = model.model(
        input_ids=full_ids,
        attention_mask=full_mask,
        position_ids=pos_ids,
        use_cache=False,
    ).last_hidden_state
    # Response token t at position P + t is predicted by hidden state at position P + t - 1
    T_gen = gen_ids.shape[1]
    P = full_ids.shape[1] - T_gen
    h_resp = hidden[:, P - 1 : P - 1 + T_gen, :]  # [B, T_gen, D]
    labels = gen_ids.to(device)  # [B, T_gen]
    logp = token_logprobs(model.lm_head, h_resp, labels)
    return torch.where(valid_mask.to(device), logp, torch.zeros_like(logp))


class Watchdog:
    """Charge elapsed work once. Reserve only the unused reset/IO allowance."""

    def __init__(self, start, deadline, rate, fees):
        if not all(math.isfinite(x) for x in (start, deadline, rate, fees)) or not (
            0 < rate <= 3.66 and fees == 0 and start <= time.time() < deadline
        ):
            raise ValueError("invalid budget inputs")
        self.start, self.deadline = start, min(deadline, start + 17093)
        self.rate = 3.66
        self.left = {"pilot": 8, "train": 192, "eval": 108}
        self.slowest_decode = self.slowest_train = 0.0
        self.io_left = 400.0
        self.last_end = None

    def check(self, kind, duration=None, peak=0.0, decode=None, *, setup=False):
        if kind not in self.left or self.left[kind] <= 0:
            raise ValueError("interrupted or unknown batch")
        now = time.time()
        if not math.isfinite(peak) or not 0 <= peak <= 74:
            raise RuntimeError("invalid peak memory")
        if duration is None:
            if self.last_end is not None:
                self.io_left = max(0.0, self.io_left - (now - self.last_end))
                self.last_end = None
        else:
            if decode is None and kind != "train":
                decode = duration
            if (
                not all(
                    isinstance(x, (int, float)) and math.isfinite(x)
                    for x in (duration, decode)
                )
                or not 0 < decode <= duration
            ):
                raise RuntimeError("invalid batch duration")
            self.left[kind] -= 1
            self.last_end = now
            self.slowest_decode = max(decode, self.slowest_decode)
            if kind == "train":
                self.slowest_train = max(duration, self.slowest_train)
        B = max(32.0, self.slowest_decode)
        T = max(B + 25.0, self.slowest_train)
        elapsed = now - self.start
        setup_left = max(480.0 - elapsed, 0.0) if setup else 0.0
        pilot_s = elapsed + setup_left + self.left["pilot"] * B + 120.0
        total_s = (
            pilot_s + self.left["eval"] * B + self.left["train"] * T + self.io_left
        )
        self.pilot_forecast = 1.20 * self.rate * pilot_s / 3600.0
        self.forecast = 1.20 * self.rate * total_s / 3600.0
        if kind == "pilot" and (elapsed >= 1519 or self.pilot_forecast > 2.0):
            raise RuntimeError("pilot budget exceeded")
        if (
            elapsed < 0
            or now >= self.deadline
            or not math.isfinite(self.forecast)
            or self.forecast > 21.0
        ):
            raise RuntimeError("batch forecast exceeds budget or deadline")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def finish_batch(watch, kind, start, decode):
    sync()
    watch.check(
        kind,
        time.monotonic() - start,
        torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0,
        decode,
    )


def evaluate(model, tok, items, purpose, watch, max_tokens=MAX_NEW_TOKENS):
    draws, seed = (8, 6400) if purpose == "pilot" else (2, 6490)
    records = {
        key: []
        for key in ("ids", "hits", "last_hits", "formatted", "lengths", "capped")
    }
    for offset in range(0, len(items), 64 // draws):
        sync()
        watch.check(purpose)
        start = time.monotonic()
        batch = items[offset : offset + 64 // draws]
        rows = [item for item in batch for _ in range(draws)]
        gb = generate_counter_stream(
            model,
            tok,
            [r.prompt for r in rows],
            seed=seed,
            purpose=purpose,
            step=0,
            problem_ids=[r.id for r in rows],
            draw_ids=list(range(draws)) * len(batch),
            max_new_tokens=max_tokens,
        )
        sync()
        decode = time.monotonic() - start
        marks = list(
            zip(
                *(
                    score(t, r.gold, eos)
                    for t, r, eos in zip(
                        gb.texts, rows, gb.ended_eos.tolist(), strict=True
                    )
                )
            )
        )
        records["ids"].extend(r.id for r in batch)
        for key, vals in zip(
            ("hits", "formatted", "last_hits", "lengths", "capped"),
            (*marks, gb.valid_mask.sum(1).tolist(), (~gb.ended_eos).int().tolist()),
        ):
            records[key].extend(np.reshape(vals, (-1, draws)).tolist())
        finish_batch(watch, purpose, start, decode)
    return records


def pilot_pass(rec):
    hits, fmt, capped = (np.asarray(rec[k]) for k in ("hits", "formatted", "capped"))
    return bool(
        all(
            x.shape == (64, 8) and np.all((x == 0) | (x == 1))
            for x in (hits, fmt, capped)
        )
        and np.all(hits <= fmt * (1 - capped))
        and np.all(fmt + capped <= 1)
        and hits.sum() >= 102
        and ((hits.sum(1) > 0) & (hits.sum(1) < 8)).sum() >= 20
        and (hits.sum(1) == 8).sum() <= 44
        and np.sum(fmt * (1 - capped)) >= 205
        and (1 - capped).sum() >= 307
    )


def update(
    model,
    tok,
    opt,
    items,
    seed,
    step,
    arm,
    max_tokens=MAX_NEW_TOKENS,
    micro=2,
    draws=8,
    *,
    expected_first=None,
):
    rows = [r for r in items for _ in range(draws)]
    ids = [r.id for r in rows]
    dids = list(range(draws)) * len(items)
    sync()
    started = time.monotonic()
    gb = generate_counter_stream(
        model,
        tok,
        [r.prompt for r in rows],
        seed=seed,
        purpose="train",
        step=(step - 1) // 12,
        problem_ids=ids,
        draw_ids=dids,
        max_new_tokens=max_tokens,
    )
    sync()
    decode = time.monotonic() - started
    dev = gb.gen_ids.device
    marks = [
        score(t, r.gold, eos)
        for t, r, eos in zip(gb.texts, rows, gb.ended_eos.tolist(), strict=True)
    ]
    rewards = torch.tensor([m[0] for m in marks], device=dev).float().reshape(-1, draws)
    adv = compute_group_advantages(rewards).flatten()
    diag = {
        "decode_s": decode,
        "mixed": int((adv != 0).sum()) // draws,
        "sd_sum": 0.0,
        "sd_count": 0,
        "gap_sum": 0.0,
        "gap_count": 0,
        "formatted": sum(m[1] for m in marks),
        "last_hits": sum(m[2] for m in marks),
        "hits": sum(m[0] for m in marks),
        "tokens": int(gb.valid_mask.sum()),
        "capped": int((~gb.ended_eos).sum()),
    }
    if step == 1:
        diag["first_sha256"] = digest(
            json.dumps([ids, dids, rewards.tolist()], separators=(",", ":")).encode()
            + gb.gen_ids.cpu().contiguous().numpy().tobytes()
            + gb.valid_mask.cpu().contiguous().numpy().tobytes()
        )
        if expected_first is not None and diag["first_sha256"] != expected_first:
            raise RuntimeError(f"step-1 rollout drift seed={seed} arm={arm}")

    def backward_microbatch(sl):
        sub = rows[sl]
        tokens, mask, A = gb.gen_ids[sl], gb.valid_mask[sl], adv[sl]
        width = max(len(p) for r in sub for p in (r.own, r.swapped))

        def forward(prompts, w=None):
            return forward_response_logprobs(
                model, prompts, tokens, mask, tok.pad_token_id, dev, w
            )

        model.train()
        lp = forward([r.prompt for r in sub])
        with torch.no_grad():
            model.eval()

            def multiplier(ref, kind):
                ref_lp = forward([getattr(r, ref) for r in sub], width)
                if not torch.isfinite(ref_lp[mask]).all():
                    raise FloatingPointError("nonfinite scorer")
                return compute_rlsd_multipliers(
                    ref_lp - lp.detach(),
                    mask,
                    A,
                    step,
                    arm=kind,
                    seed=seed,
                    problem_ids=ids[sl],
                    draw_ids=dids[sl],
                )

            q = multiplier("swapped" if arm == "D" else "own", arm)
            if arm == "S" and step <= 12:
                for i in range(len(sub)):
                    if A[i] != 0:
                        diag["sd_sum"] += float(q[i, mask[i]].std(unbiased=False))
                        diag["sd_count"] += 1
                if step == 1:
                    qd = multiplier("swapped", "D")
                    mixed = mask & (A[:, None] != 0)
                    diag["gap_sum"] += float((q - qd)[mixed].abs().sum())
                    diag["gap_count"] += int(mixed.sum())
        model.train()
        loss = rlsd_surrogate_loss(
            lp, lp.detach(), mask, A, q, denom_responses=len(rows)
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        loss.backward()

    for k in range(0, len(rows), micro):
        backward_microbatch(slice(k, k + micro))
    opt.step()
    if opt.step_count != step:
        raise RuntimeError("optimizer update count mismatch")
    return diag


def check_dispatch(model):
    if (
        model.config._experts_implementation != "grouped_mm"
        or not model._grouped_mm_can_dispatch()
    ):
        raise RuntimeError("grouped_mm expert dispatch unavailable")


def weight_digest(model):
    sha = hashlib.sha256()
    for name, param in model.named_parameters():
        sha.update(name.encode())
        sha.update(param.detach().contiguous().view(torch.uint8).cpu().numpy())
    return sha.hexdigest()


def peak_check():
    sync()
    peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    if peak > 74 * 2**30:
        raise RuntimeError("probe memory exceeded")
    return peak


@torch.no_grad()
def decode_probe(model, tok, width, horizon=MAX_NEW_TOKENS):
    head = model.lm_head
    real = head.forward
    max_diff = torch.zeros((), device=head.weight.device)
    kw = {
        "seed": 6400,
        "purpose": "probe",
        "step": 0,
        "problem_ids": list(range(64)),
        "draw_ids": [0] * 64,
    }

    def old(hidden):
        return nn.functional.linear(hidden.float(), head.weight.float())

    def compare(hidden):
        nonlocal max_diff
        y = real(hidden)
        max_diff = torch.maximum(max_diff, (y - old(hidden)).abs().max())
        return y

    def corrupt(hidden):
        y = real(hidden)
        y[0, 0] = torch.nan
        return y

    def measured(fn, steps, length=4):
        head.forward = fn
        sync()
        start = time.monotonic()
        batch = generate_counter_stream(
            model,
            tok,
            [(3,) * length] * 64,
            max_new_tokens=steps,
            probe_full_horizon=True,
            **kw,
        )
        sync()
        return batch.gen_ids, time.monotonic() - start

    try:
        measured(compare, 8)
        old_ids, old_time = measured(old, 16)
        new_ids, new_time = measured(real, 16)
        if max_diff.item() != 0 or not torch.equal(old_ids, new_ids):
            raise RuntimeError("cached FP32 head parity failure")
        try:
            measured(corrupt, 2)
        except FloatingPointError:
            pass
        else:
            raise RuntimeError("injected NaN accepted")
        full, elapsed = measured(real, horizon, width)
        if full.shape != (64, horizon):
            raise RuntimeError("incomplete full decode probe")
    finally:
        del head.forward
    print(
        f"S64_DECODE_SPEED_PROBE old_s={old_time:.6f} cached_s={new_time:.6f} max_abs_diff={max_diff.item()} identical_ids=1 nan_rejected=1 full_s={elapsed:.6f} peak_bytes={peak_check()}",
        flush=True,
    )
    return elapsed


def probe_model(model, pad_id, prompt_width=2, ref_width=0, horizon=3):
    """Run checkpointed backward and Muon on synthetic data, discarding proposals."""
    check_dispatch(model)
    if not model.is_gradient_checkpointing:
        raise RuntimeError("checkpointing disabled")
    device = next(model.parameters()).device
    ids = torch.full((2, horizon), 5, device=device)
    inputs = (
        model,
        [(3,) * (prompt_width + ref_width)] * 2,
        ids,
        torch.ones_like(ids, dtype=torch.bool),
        pad_id,
        device,
    )
    before = weight_digest(model)
    optimizer = StrictMuonOnlyBF16SR(model, seed=6400)
    frozen = optimizer.frozen_sha256()
    if len(optimizer.entries) != MATRIX_COUNT:
        raise RuntimeError("wrong probe inventory")
    try:
        # Compare the full logits, including unsampled vocabulary entries.
        chunks = []
        diffs = []

        def capture(head, args, logits):
            if torch.is_grad_enabled():
                chunks.append(logits.detach())
            else:
                diffs.append((chunks.pop(0) - logits).abs().max())

        with model.lm_head.register_forward_hook(capture):
            model.train()
            student = forward_response_logprobs(*inputs)
            with torch.no_grad():
                model.eval()
                scorer = forward_response_logprobs(*inputs)
                diff = (
                    torch.stack([*diffs, (student - scorer).abs().max()]).max().item()
                )
                if chunks or not diffs or diff != 0.0:
                    raise RuntimeError(f"student/scorer log-prob drift: {diff}")
        model.train()
        (-student.mean()).backward()
        if model.model.layers[0].self_attn.q_proj.weight.grad is None or not bool(
            torch.stack(
                [
                    torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.grad is not None
                ]
            ).all()
        ):
            raise RuntimeError("invalid probe gradient")
        optimizer.step(probe_only=True)
        if optimizer.step_count:
            raise RuntimeError("probe committed an optimizer step")
        peak = peak_check()
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()
    if frozen != optimizer.frozen_sha256() or before != weight_digest(model):
        raise RuntimeError("probe changed base weights")
    print(
        f"S64_PROBE_OK grouped_mm max_abs_diff={diff} peak_bytes={peak} sha256={before}",
        flush=True,
    )
    return diff


def preflight(model, tok, pairs):
    before = weight_digest(model)
    width = max(len(r.prompt) for pair in pairs for r in pair)
    ref = max(len(r.own) - len(r.prompt) for pair in pairs for r in pair)
    probe_model(model, tok.pad_token_id, width, ref, MAX_NEW_TOKENS)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elapsed = decode_probe(model, tok, width)
    if weight_digest(model) != before or not torch.equal(
        model.lm_head._weight_fp32, model.lm_head.weight.float()
    ):
        raise RuntimeError("decode probe changed base weights")
    return before, elapsed


def load_base():
    from transformers import OlmoeForCausalLM

    model = OlmoeForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        experts_implementation="grouped_mm",
    )
    cfg = model.config
    check_dispatch(model)
    if (cfg.num_experts, cfg.num_experts_per_tok, cfg.num_hidden_layers) != (
        64,
        8,
        16,
    ) or any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("wrong model or precision")
    configure_olmoe_model(model)
    return model


@torch.no_grad()
def checkpoint_fit(model, base, path, restore=False):
    """Lossless BF16 XOR against the pinned base. Private scratch, never harvested."""
    sha = hashlib.sha256()
    with path.open("rb" if restore else "wb") as stream:
        for name, p in model.named_parameters():
            if name not in base:
                continue
            origin = base[name]
            if restore:
                n = int.from_bytes(stream.read(8), "little")
                if not 0 < n <= origin.nbytes * 2 + 128:
                    raise ValueError("invalid checkpoint segment")
                blob = pa.decompress(stream.read(n), origin.nbytes, codec="lz4")
                bits = (
                    np.frombuffer(blob, dtype=np.int16).reshape(origin.shape) ^ origin
                )
                p.copy_(torch.from_numpy(bits).view(torch.bfloat16))
            else:
                bits = p.detach().contiguous().view(torch.int16).cpu().numpy()
                blob = pa.compress(bits ^ origin, codec="lz4")
                stream.write(len(blob).to_bytes(8, "little"))
                stream.write(blob)
            sha.update(name.encode())
            sha.update(bits)
        if restore and stream.read(1):
            raise ValueError("trailing checkpoint bytes")
    return sha.hexdigest()


def run(args):
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise ValueError("output directory must be empty")
    out.mkdir(parents=True, exist_ok=True)
    summary = {"status": "aborted", "updates": 0, "evaluations": 0}
    try:
        watch = Watchdog(
            args.job_start, args.deadline, args.rate_usd_hr, args.other_fees_usd
        )
        watch.check("pilot", setup=True)
        tok = tokenizer()
        pairs, pilot, open_sealed, manifest = build(tok)
        from verify_s64 import manifest_ok

        manifest_ok(manifest)
        atomic_write_json(out / "manifest.json", manifest)
        verify_gpu_sr_parity()
        model = load_base()
        base_hash, probe_s = preflight(model, tok, pairs)
        if not math.isfinite(probe_s) or probe_s <= 0:
            raise RuntimeError("invalid probe timing")
        watch.slowest_decode = probe_s
        torch.manual_seed(6400)
        pilot_rec = evaluate(model, tok, pilot, "pilot", watch)
        atomic_write_json(out / "pilot.json", pilot_rec)
        from verify_s64 import check_eval

        check_eval(pilot_rec, manifest["pilot_ids"], 8)
        if not pilot_pass(pilot_rec):
            summary["status"] = "pilot_vetoed"
            return 0
        atomic_write_json(out / "pilot_passed.flag", {"passed": True})
        print("S64_PILOT_PASSED", flush=True)
        del model
        gc.collect()
        runs, evals, checkpoints = {}, {}, {}
        base = {}
        from verify_s64 import valid_runs

        with tempfile.TemporaryDirectory(dir=HERE / ".ops") as scratch:
            for seed, arms in ORDERS.items():
                first_hash = None
                for arm_idx, arm in enumerate(arms):
                    rng = np.random.Generator(np.random.PCG64(seed))
                    torch.manual_seed(seed)
                    model = load_base()
                    if weight_digest(model) != base_hash:
                        raise RuntimeError("base reset mismatch")
                    opt = StrictMuonOnlyBF16SR(model, seed=seed)
                    if len(opt.entries) != MATRIX_COUNT:
                        raise RuntimeError("wrong matrix inventory")
                    if not base:
                        base = {
                            n: p.detach()
                            .contiguous()
                            .view(torch.int16)
                            .cpu()
                            .numpy()
                            .copy()
                            for n, p in model.named_parameters()
                            if p.requires_grad
                        }
                    frozen = opt.frozen_sha256()
                    steps = []
                    for epoch in range(2):
                        for chunk in rng.permutation(48).reshape(12, 4):
                            sync()
                            watch.check("train")
                            start = time.monotonic()
                            items = [r for i in chunk for r in pairs[i]]
                            diag = update(
                                model,
                                tok,
                                opt,
                                items,
                                seed,
                                len(steps) + 1,
                                arm,
                                expected_first=first_hash,
                            )
                            if arm_idx == 0 and not steps:
                                first_hash = diag["first_sha256"]
                            steps.append(diag)
                            summary["updates"] += 1
                            finish_batch(watch, "train", start, diag.pop("decode_s"))
                    key = f"{arm}{seed}"
                    after = opt.frozen_sha256()
                    if after != frozen or opt.step_count != 24:
                        raise RuntimeError("frozen drift or incomplete updates")
                    runs[key] = {"steps": steps, "before": frozen, "after": after}
                    checkpoints[key] = checkpoint_fit(model, base, Path(scratch) / key)
                    del opt, model
                    gc.collect()
            if not valid_runs(runs):
                atomic_write_json(out / "results.json", {"runs": runs, "evals": {}})
                summary.update(status="inconclusive", peak_bytes=peak_check())
                return 2
            sealed = open_sealed()
            model = load_base()
            if weight_digest(model) != base_hash:
                raise RuntimeError("base evaluation mismatch")
            for key in ["U", *runs]:
                if key != "U" and (
                    checkpoint_fit(model, base, Path(scratch) / key, True)
                    != checkpoints[key]
                ):
                    raise RuntimeError("corrupt checkpoint")
                evals[key] = evaluate(model, tok, sealed, "eval", watch)
                summary["evaluations"] += 1
                # No scores in logs. Partial receipts cannot pass the verifier.
                atomic_write_json(out / "results.json", {"runs": runs, "evals": evals})
            if any(watch.left.values()):
                raise RuntimeError("incomplete batch schedule")
        summary.update(status="complete", peak_bytes=peak_check())
        return 0
    finally:
        atomic_write_json(out / "run_summary.json", summary)
        write_sha256sums(out)


if __name__ == "__main__":
    import signal

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    for name in ("job-start", "deadline", "rate-usd-hr", "other-fees-usd"):
        parser.add_argument("--" + name, type=float, required=True)
    sys.exit(run(parser.parse_args()))
