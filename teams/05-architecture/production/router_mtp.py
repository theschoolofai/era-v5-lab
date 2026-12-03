"""T05 R3: loss-free router balance and the MTP block, as a standalone module for TSAI to port.

The review repo (era-v5-review-team-05) has no router or MTP file, so this module states the interface (TSAI,
3 Dec: "write a standalone module in your team folder with a clear function interface and a test"). The maths
is the lab model's (harness/week2/model.py MoE, train_week2.py MTP loss); tests/test_r3_router_mtp.py checks
that both give the same numbers.

Interface
---------
R3Config.load(path, d_model=, d_ff=, seq_len=)   what config_v1.yaml fixes, plus the sizes it leaves empty
route(logits, bias, top_k)                       -> (choice, gates): bias picks the experts, gates ignore it
expert_load(choice, n_expert, valid)             -> tokens per expert (real tokens only)
update_bias(bias, load, gamma)                   bias += gamma * sign(mean load - load), in place
MoEBlock(cfg)                                    routed experts + shared expert; .balance_step() after each step
MTPHead(cfg)                                     second head, predicts token t+2 from the final hidden state
mtp_targets(y, segments=None)                    labels for the t+2 head (-100 where there is none)
mtp_loss(mtp_logits, y, segments=None)           mean token cross-entropy on those labels (logged as loss_mtp)
mtp_weight(step, total, decay_frac, main, final) 0.3, then 0.1 over the WSD decay (same as v5/sched/lr.py)
total_loss(ntp, mtp, weight)                     ntp + weight * mtp (ntp alone when weight is 0)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = -100


# ---------------------------------------------------------------- config

@dataclass
class R3Config:
    n_expert: int
    n_shared: int
    top_k: int
    bias_gamma: float
    vocab_size: int
    d_model: int
    d_ff: int
    seq_len: int
    sources: dict = field(default_factory=dict)  # key -> "config" or "argument (config empty)"

    @classmethod
    def load(cls, path, d_model=None, d_ff=None, seq_len=None):
        """Read config_v1.yaml. Values the config fixes always come from it; a size the config leaves empty must be
        passed in (until the Sat 5 Dec briefing fills it). A size passed in while the config has one is refused, so
        a test can never run at a size other than the production one once it is set."""
        import yaml

        rows = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["settings"]
        conf = {r["key"]: r.get("value") for r in rows}
        sources, sizes = {}, {}
        for key in ("moe.n_expert", "moe.n_shared", "moe.top_k", "moe.bias_gamma", "tokenizer.vocab_size"):
            if conf.get(key) is None:
                raise ValueError(f"{key} is empty in {path}")
            sources[key] = "config"
        given = {"model.d_model": d_model, "model.d_ff": d_ff, "data.seq_len": seq_len}
        for key, arg in given.items():
            value = conf.get(key)
            if value is not None:
                if arg is not None and int(arg) != int(value):
                    raise ValueError(f"{key} is {value} in the config; refusing the argument {arg}")
                sizes[key], sources[key] = int(value), "config"
            elif arg is None:
                raise ValueError(f"{key} is empty in {path}; pass it in until the production size is set")
            else:
                sizes[key], sources[key] = int(arg), "argument (config empty)"
        return cls(
            n_expert=int(conf["moe.n_expert"]), n_shared=int(conf["moe.n_shared"]), top_k=int(conf["moe.top_k"]),
            bias_gamma=float(conf["moe.bias_gamma"]), vocab_size=int(conf["tokenizer.vocab_size"]),
            d_model=sizes["model.d_model"], d_ff=sizes["model.d_ff"], seq_len=sizes["data.seq_len"], sources=sources,
        )

    def describe(self) -> str:
        names = {"n_expert": "moe.n_expert", "n_shared": "moe.n_shared", "top_k": "moe.top_k",
                 "bias_gamma": "moe.bias_gamma", "vocab_size": "tokenizer.vocab_size", "d_model": "model.d_model",
                 "d_ff": "model.d_ff", "seq_len": "data.seq_len"}
        return ", ".join(f"{k}={getattr(self, a)} ({self.sources.get(k, '?')})" for a, k in names.items())


# ---------------------------------------------------------------- loss-free router balance

def route(logits: torch.Tensor, bias: torch.Tensor, top_k: int):
    """Choose top_k experts per token from softmax(logits) + bias; gate them with the UNBIASED softmax,
    renormalised over the chosen experts. logits: [T, E]. Returns choice [T, k] (long), gates [T, k] (float32).
    The bias only changes which experts are chosen; it carries no gradient and never scales an expert output."""
    scores = logits.float().softmax(-1)
    choice = (scores.detach() + bias.to(scores.dtype)).topk(top_k, dim=-1).indices
    gates = scores.gather(-1, choice)
    return choice, gates / gates.sum(-1, keepdim=True)


def expert_load(choice: torch.Tensor, n_expert: int, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Tokens routed to each expert, counting real tokens only. choice [T, k], valid [T] bool -> [E] long."""
    picked = torch.zeros(choice.shape[0], n_expert, dtype=torch.bool, device=choice.device)
    picked.scatter_(-1, choice, True)
    if valid is not None:
        picked &= valid.reshape(-1, 1)
    return picked.sum(0)


@torch.no_grad()
def update_bias(bias: torch.Tensor, load: torch.Tensor, gamma: float) -> torch.Tensor:
    """bias += gamma * sign(mean(load) - load), in place: an expert above the mean load moves down by gamma,
    one below moves up by gamma, one exactly at the mean does not move. Returns bias."""
    load = load.float()
    return bias.add_(gamma * torch.sign(load.mean() - load))


class SwiGLU(nn.Module):
    def __init__(self, w, h):
        super().__init__()
        self.gate = nn.Linear(w, h, bias=False)
        self.up = nn.Linear(w, h, bias=False)
        self.down = nn.Linear(h, w, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoEBlock(nn.Module):
    """n_expert routed SwiGLU experts (top_k per token) plus n_shared always-on experts, with the loss-free balancer.
    Load is summed over every training forward since the last balance_step() (so gradient accumulation works)."""

    def __init__(self, cfg: R3Config):
        super().__init__()
        self.top_k, self.gamma, self.n_expert = cfg.top_k, cfg.bias_gamma, cfg.n_expert
        self.register_buffer("router_bias", torch.zeros(cfg.n_expert))  # a buffer: no gradient, saved in checkpoints
        self.router = nn.Linear(cfg.d_model, cfg.n_expert, bias=False)
        self.experts = nn.ModuleList(SwiGLU(cfg.d_model, cfg.d_ff) for _ in range(cfg.n_expert))
        self.shared = nn.ModuleList(SwiGLU(cfg.d_model, cfg.d_ff) for _ in range(cfg.n_shared))
        self._load = None
        self.last_choice = None

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat, active = x.reshape(-1, shape[-1]), valid.reshape(-1)
        logits = F.linear(flat.float(), self.router.weight.float())
        choice, gates = route(logits, self.router_bias, self.top_k)
        self.last_choice = choice
        if self.training:
            load = expert_load(choice, self.n_expert, active)
            self._load = load if self._load is None else self._load + load
        gate_dense = torch.zeros_like(logits).scatter(-1, choice, gates) * active[:, None]
        out = torch.zeros_like(flat, dtype=torch.float32)
        for e, expert in enumerate(self.experts):
            rows = gate_dense[:, e].nonzero().squeeze(-1)
            if rows.numel():
                out.index_add_(0, rows, gate_dense[rows, e, None] * expert(flat[rows]).float())
        out = out.to(flat.dtype)
        for expert in self.shared:
            out = out + expert(flat) * active[:, None]
        return out.reshape(shape)

    def balance_step(self):
        """Call once per optimizer step, after backward: moves the bias from the load since the last call."""
        load, self._load = self._load, None
        if load is not None and self.gamma != 0.0:
            update_bias(self.router_bias, load, self.gamma)
        return load


# ---------------------------------------------------------------- MTP

class MTPHead(nn.Module):
    """The lab's default MTP head (model.mtp_mode "linear"): a second d_model x vocab projection of the final
    hidden state, trained on token t+2. Built once per model; its parameters appear once in the state dict."""

    def __init__(self, cfg: R3Config):
        super().__init__()
        self.proj = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h)


def mtp_targets(y: torch.Tensor, segments: torch.Tensor | None = None) -> torch.Tensor:
    """Labels for the t+2 head. y [B, T] are the next-token labels (y[:, t] = token t+1), so the t+2 label at
    position t is y[:, t+1]; the last position has none. In a packed row the t+2 token must be in the same
    document (segments [B, T] ids), else IGNORE. Same rule as train_week2.py."""
    targets = torch.full_like(y, IGNORE)
    targets[:, :-1] = y[:, 1:]
    if segments is not None:
        same = segments[:, :-1] == segments[:, 1:]
        targets[:, :-1] = targets[:, :-1].masked_fill(~same, IGNORE)
    return targets


def mtp_loss(mtp_logits: torch.Tensor, y: torch.Tensor, segments: torch.Tensor | None = None) -> torch.Tensor:
    """Mean cross-entropy of the t+2 head over positions that have a t+2 label (logged as loss_mtp)."""
    t = mtp_targets(y, segments)
    return F.cross_entropy(mtp_logits.float().reshape(-1, mtp_logits.shape[-1]), t.reshape(-1), ignore_index=IGNORE)


def mtp_weight(step: int, total: int, decay_frac: float = 0.2, main: float = 0.3, final: float = 0.1) -> float:
    """MTP loss weight: main (0.3) until the WSD decay starts, final (0.1) during it (DeepSeek-V3, arXiv 2412.19437
    section 4.2). Same function and arguments as v5/sched/lr.py mtp_weight in the review repo."""
    if not 1 <= step <= total:
        raise ValueError(f"step {step} outside 1..{total}")
    start = total - round(decay_frac * total)
    return main if step <= start else final


def total_loss(ntp: torch.Tensor, mtp: torch.Tensor | None, weight: float) -> torch.Tensor:
    """The trained loss: ntp + weight * mtp; ntp alone when there is no MTP loss or its weight is 0."""
    return ntp if mtp is None or weight == 0 else ntp + weight * mtp
