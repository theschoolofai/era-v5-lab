"""Study 57 native DR2 loader: 384 routed expert matrices ONLY, all other params/buffers frozen.

Strictly follows ASTRA2_STUDY57_DESIGN.md:
- Verify checkpoint SHA-256 and tokenizer SHA-256.
- Train ONLY 384 routed expert matrices (blocks.{0..7}.moe.experts.{0..15}.{gate,up,down}.weight).
- Freeze attention, shared weights, norms, embeddings, head, routers, router_bias, and all buffers.
- BF16 storage on trainable weights (and on GPU run BF16 autocast with FP32 logits).
- No dropout, no auxiliary loss, no decay, no KL, no masters, no AdamW.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tasks_s57 import EXPECTED_ANSWER_IDS, PromptItem, RetentionItem

EXPECTED_CKPT_SHA256 = "010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1"
EXPECTED_TOK_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dr2_bundle(pinned_repo: Path, adapter_yaml: Path, device: str = "cpu") -> Any:
    for rel in (
        "teams/10-post-training/rl-loop",
        "teams/10-post-training/capstone",
        "teams/07-infrastructure",
    ):
        p = str(pinned_repo / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
    import team5_adapter as ta

    return ta.build(adapter_yaml, device=device).require_bundle()


def prepare_routed_only_model(
    lm: nn.Module,
) -> tuple[list[str], dict[str, nn.Parameter], str]:
    """Freeze everything except the 384 routed expert matrices; store them in BF16 (no masters)."""
    lm.eval()
    if hasattr(lm, "head") and hasattr(lm.head, "tok_dropout"):
        lm.head.tok_dropout = 0.0

    # Ensure MoE balance updates/aux losses are off
    for blk in lm.blocks:
        if hasattr(blk.moe, "aux_weight"):
            blk.moe.aux_weight = 0.0

    lm.requires_grad_(False)
    named = dict(lm.named_parameters())
    block_names: list[str] = []
    trainable: dict[str, nn.Parameter] = {}

    for li, blk in enumerate(lm.blocks):
        for ei in range(len(blk.moe.experts)):
            for sub in ("gate", "up", "down"):
                pname = f"blocks.{li}.moe.experts.{ei}.{sub}.weight"
                p = named[pname]
                assert tuple(p.shape) in ((768, 512), (512, 768)), f"Unexpected shape {p.shape} on {pname}"
                p.requires_grad_(True)
                block_names.append(pname)
                trainable[pname] = p

    # Convert trainable weights (and on GPU keep BF16 model via autocast / BF16 storage)
    with torch.no_grad():
        for p in trainable.values():
            p.data = p.detach().to(dtype=torch.bfloat16)

    # Strict audit: exactly 384 trainable blocks, 0 other trainables
    actual_trainables = [n for n, p in lm.named_parameters() if p.requires_grad]
    if len(actual_trainables) != 384 or set(actual_trainables) != set(block_names):
        raise RuntimeError(f"Expected 384 routed trainables, got {len(actual_trainables)}")

    part_obj = [{"name": n, "shape": list(trainable[n].shape)} for n in block_names]
    part_sha = hashlib.sha256(
        json.dumps(part_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return block_names, trainable, part_sha


def frozen_all_sha256(lm: nn.Module, trainable_names: set[str]) -> str:
    """Hash ALL frozen parameters AND ALL buffers (including router_bias) to prove 0 drift."""
    h = hashlib.sha256()
    for name, p in sorted(lm.named_parameters()):
        if name not in trainable_names:
            h.update(b"P:")
            h.update(name.encode("ascii"))
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for name, buf in sorted(lm.named_buffers()):
        h.update(b"B:")
        h.update(name.encode("ascii"))
        h.update(buf.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class ExpertLoadRecorder:
    """Record per-(layer, expert) routed token counts without modifying router buffers."""

    def __init__(self, lm: nn.Module):
        self.lm = lm
        self.hooks: list[Any] = []
        self.counts: list[list[int]] = []

    def __enter__(self) -> "ExpertLoadRecorder":
        self.counts = [[0] * len(blk.moe.experts) for blk in self.lm.blocks]
        for li, blk in enumerate(self.lm.blocks):
            self.hooks.append(blk.moe.register_forward_hook(self._make_hook(li)))
        return self

    def __exit__(self, *exc: Any) -> None:
        for hk in self.hooks:
            hk.remove()
        self.hooks.clear()

    def _make_hook(self, li: int):
        def hook(mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            x, valid = inp[0], inp[1]
            flat = x.detach().reshape(-1, x.shape[-1])
            active = valid.detach().reshape(-1).bool()
            with torch.no_grad():
                scores = F.linear(flat.float(), mod.router.weight.detach().float()).softmax(-1)
                if mod.balance_gamma != 0.0:
                    choice = (scores + mod.router_bias.detach().to(scores.dtype)).topk(mod.topk, dim=-1).indices
                else:
                    _, choice = scores.topk(mod.topk, dim=-1)
                for e in range(len(mod.experts)):
                    hit = (choice == e).any(dim=-1) & active
                    self.counts[li][e] += int(hit.sum().item())

        return hook


def batch_to_tensors(
    batch: list[PromptItem], pad_id: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(it.prompt_ids) for it in batch)
    B = len(batch)
    ids = torch.full((B, max_len), int(pad_id), dtype=torch.long, device=device)
    valid = torch.zeros((B, max_len), dtype=torch.bool, device=device)
    last_pos = torch.empty((B,), dtype=torch.long, device=device)
    correct_pos = torch.empty((B,), dtype=torch.long, device=device)
    for i, it in enumerate(batch):
        L = len(it.prompt_ids)
        ids[i, :L] = torch.tensor(it.prompt_ids, dtype=torch.long, device=device)
        valid[i, :L] = True
        last_pos[i] = L - 1
        correct_pos[i] = it.correct_pos
    return ids, valid, last_pos, correct_pos


def forward_last_logits(
    lm: nn.Module,
    ids: torch.Tensor,
    valid: torch.Tensor,
    last_pos: torch.Tensor,
    *,
    use_autocast: bool = False,
) -> torch.Tensor:
    B = ids.shape[0]
    row_idx = torch.arange(B, device=ids.device)
    if use_autocast and ids.device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h = lm.hidden(ids, valid)
    else:
        h = lm.hidden(ids, valid)
    h_last = h[row_idx, last_pos, :].unsqueeze(1)
    # KASHead disables autocast internally and returns FP32 logits
    return lm.head(h_last)[:, 0, :].float()


def sampled_rl_loss(
    logits_full: torch.Tensor,
    ans_ids_t: torch.Tensor,
    correct_pos: torch.Tensor,
    uniforms_np: np.ndarray,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact 8-draw group-centered RL loss; include constant groups in denominator."""
    legal_logits = logits_full.float().index_select(-1, ans_ids_t)  # [B, 4]
    log_pi = F.log_softmax(legal_logits, dim=-1)
    pi = log_pi.exp()

    cdf = torch.cumsum(pi.detach().double(), dim=-1)
    cdf[:, -1] = 1.0
    u = torch.tensor(uniforms_np, dtype=torch.float64, device=logits_full.device)
    actions = torch.searchsorted(cdf.contiguous(), u.contiguous(), right=False).clamp(0, 3)

    rewards = (actions == correct_pos[:, None]).to(torch.float32)  # [B, 8]
    adv = (rewards - rewards.mean(dim=-1, keepdim=True)).detach()
    sum_r = rewards.sum(dim=-1)
    mixed_prompts = int(((sum_r > 0) & (sum_r < actions.shape[1])).sum().item())
    chosen_log_pi = log_pi.gather(1, actions)
    loss = -(adv * chosen_log_pi).sum() / float(actions.numel())

    with torch.no_grad():
        row_idx = torch.arange(logits_full.shape[0], device=logits_full.device)
        J_batch = float(pi[row_idx, correct_pos].mean().item())

    return loss, {
        "loss": float(loss.detach().item()),
        "mixed_prompts": mixed_prompts,
        "n_prompts": int(logits_full.shape[0]),
        "J_batch": J_batch,
    }


def score_prompts_exact_J(
    lm: nn.Module,
    prompts: list[PromptItem],
    pad_id: int,
    device: torch.device | str,
    *,
    batch_size: int = 64,
    use_autocast: bool = False,
) -> dict[str, Any]:
    """Compute exact J = mean p(correct) restricted to (356, 419, 364, 416) across all supplied prompts."""
    ans_ids_t = torch.tensor(EXPECTED_ANSWER_IDS, dtype=torch.long, device=device)
    per_prompt_p: list[float] = []
    per_prompt_legal_mass: list[float] = []
    per_prompt_greedy_ok: list[float] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            ids, valid, lp, cp = batch_to_tensors(chunk, pad_id, device)
            logits = forward_last_logits(lm, ids, valid, lp, use_autocast=use_autocast)
            legal = logits.index_select(-1, ans_ids_t)
            pi = F.softmax(legal, dim=-1)
            row_idx = torch.arange(len(chunk), device=device)
            p_corr = pi[row_idx, cp]
            full_probs = F.softmax(logits, dim=-1)
            lmass = full_probs.index_select(-1, ans_ids_t).sum(dim=-1)
            greedy_ok = (logits.argmax(dim=-1) == ans_ids_t[cp]).float()
            per_prompt_p.extend(p_corr.cpu().tolist())
            per_prompt_legal_mass.extend(lmass.cpu().tolist())
            per_prompt_greedy_ok.extend(greedy_ok.cpu().tolist())
    return {
        "J": float(np.mean(per_prompt_p)),
        "legal_mass": float(np.mean(per_prompt_legal_mass)),
        "greedy_acc": float(np.mean(per_prompt_greedy_ok)),
        "per_prompt_p": per_prompt_p,
    }


def compute_probe_grad_J(
    lm: nn.Module,
    trainable: dict[str, nn.Parameter],
    prompts: list[PromptItem],
    pad_id: int,
    device: torch.device | str,
    *,
    chunk_size: int = 32,
    use_autocast: bool = False,
) -> tuple[dict[str, torch.Tensor], float]:
    """Compute exact b = grad J on probe prompts (accumulated over chunks; no probe grads enter m)."""
    ans_ids_t = torch.tensor(EXPECTED_ANSWER_IDS, dtype=torch.long, device=device)
    total_n = len(prompts)
    lm.zero_grad(set_to_none=True)
    acc = {name: torch.zeros(p.shape, dtype=torch.float32, device=device) for name, p in trainable.items()}
    j_sum = 0.0
    for start in range(0, total_n, chunk_size):
        chunk = prompts[start : start + chunk_size]
        ids, valid, lp, cp = batch_to_tensors(chunk, pad_id, device)
        logits = forward_last_logits(lm, ids, valid, lp, use_autocast=use_autocast)
        legal = logits.index_select(-1, ans_ids_t)
        pi = F.softmax(legal, dim=-1)
        row_idx = torch.arange(len(chunk), device=device)
        j_chunk = pi[row_idx, cp].sum() / float(total_n)
        j_sum += float(j_chunk.detach().item())
        j_chunk.backward()
        for name, p in trainable.items():
            if p.grad is not None:
                acc[name].add_(p.grad.detach().float())
        lm.zero_grad(set_to_none=True)
    return acc, j_sum


def compute_retention_bpb(
    lm: nn.Module,
    retention_items: list[RetentionItem],
    pad_id: int,
    device: torch.device | str,
    *,
    batch_size: int = 32,
    use_autocast: bool = False,
) -> float:
    """Plain '{a} + {b} = {sum}\\n' scored after first token: total NLL / (ln(2) * predicted UTF-8 bytes)."""
    total_nats = 0.0
    total_bytes = 0
    with torch.no_grad():
        for start in range(0, len(retention_items), batch_size):
            chunk = retention_items[start : start + batch_size]
            max_len = max(len(it.token_ids) for it in chunk)
            B = len(chunk)
            ids = torch.full((B, max_len), int(pad_id), dtype=torch.long, device=device)
            valid = torch.zeros((B, max_len), dtype=torch.bool, device=device)
            for i, it in enumerate(chunk):
                L = len(it.token_ids)
                ids[i, :L] = torch.tensor(it.token_ids, dtype=torch.long, device=device)
                valid[i, :L] = True
            if use_autocast and ids.device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    h = lm.hidden(ids, valid)
            else:
                h = lm.hidden(ids, valid)
            for i, it in enumerate(chunk):
                L = len(it.token_ids)
                # Predict tokens 1..L-1 from hidden positions 0..L-2
                logits = lm.head(h[i : i + 1, : L - 1, :])[0].float()
                targets = torch.tensor(it.token_ids[1:], dtype=torch.long, device=device)
                nll = F.cross_entropy(logits, targets, reduction="sum")
                total_nats += float(nll.item())
                total_bytes += int(it.predicted_utf8_bytes)
    return total_nats / (math.log(2.0) * float(total_bytes))
