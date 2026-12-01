"""Patches that turn Team 5's trainer into one arm of design task 4, for the life of one process.

``install(arm, train_week2)`` replaces module globals of Team 5's harness (imported, never edited):

* ``week2.kas_v2.KASHead``: with ``head="fold"``, Team 4's folded head (``handoff/kas_v2_fold/kas_fold.py``), the
  same parameters, buffers and ``state_dict`` as ``KASHead`` and the same dropout draw, but one GEMM instead of the
  byte gather; ``"gather"`` keeps Team 5's head.
* ``train_week2.LanguageModel``: ``arch_model_class(arm)``, Team 5's model plus the arm's change.
* ``train_week2.build_optimizer``: timed (``time_optimizer``), for the optimizer's share of the step (TSAI's Muon rule,
  item c), which the trainer does not log.

Each function returns a callable that undoes its patch. Do not train two arms in one Python process.
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

TEAMS = Path(__file__).resolve().parents[3]
FOLD_DIR = TEAMS / "04-ke2" / "handoff" / "kas_v2_fold"
HARNESS = TEAMS / "05-architecture" / "harness"
for p in (FOLD_DIR, HARNESS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

HEADS = ("fold", "gather")


def fold_head_class(original: type) -> type:
    """folded_class(original), refusing the per-chunk correction that train_week2's chunked loss passes as the second
    argument: the folded head's second argument is a keep mask, so run.head_chunk must stay 0 with the fold head."""
    from kas_fold import folded_class

    base = folded_class(original)

    class FoldedKASHead(base):
        def forward(self, hidden, keep=None):
            if keep is not None and keep.shape == self.tok_u.shape:
                raise ValueError("the fold head takes a keep mask, not a correction: set run.head_chunk to 0 "
                                 "(or use --head gather)")
            return super().forward(hidden, keep)

    return FoldedKASHead


def _set_head(head: str):
    if head not in HEADS:
        raise ValueError(f"head must be one of {HEADS}, not {head!r}")
    from week2 import kas_v2

    original = kas_v2.KASHead
    if head == "fold":
        kas_v2.KASHead = fold_head_class(original)

    def restore():
        kas_v2.KASHead = original

    return restore


@contextmanager
def head_installed(head: str = "fold"):
    restore = _set_head(head)
    try:
        yield
    finally:
        restore()


def arch_model_class(arm) -> type:
    """Team 5's LanguageModel with the arm's change. Build it while the wanted head is installed."""
    from week2.model import LanguageModel

    class ArchModel(LanguageModel):
        def __init__(self, m, rows, lengths):
            super().__init__(m, rows, lengths)
            self.arch_arm = arm
            if not hasattr(self.head, "tok_dropout"):
                raise ValueError("design task 4 arms need the KAS v2 head (model.head_mode: kas_v2)")
            self.head.tok_dropout = arm.tok_dropout
            if arm.ngram_n is not None:
                from arch49m.ngram import NgramMemory

                self.ngram = NgramMemory(arm.ngram_n, m["n_embd"])
            if arm.layer_attn:
                from arch49m.layer_attn import DepthAttention

                self.depth_attn = DepthAttention(m["n_layer"], m["n_embd"], m["norm_eps"])
            if arm.shared_mtp:
                from arch49m.shared_mtp import SharedMTP

                if self.mtp_head is not None:
                    raise ValueError("the shared MTP arm replaces Team 5's mtp_head: set model.mtp false")
                self.mtp = SharedMTP(m)
                self.last_mtp_loss = None

        def hidden(self, ids, valid, segments=None):
            x = self.embedding(ids)
            if arm.ngram_n is not None:
                x = x + self.ngram(ids, segments).to(x.dtype)
            return self.hidden_from_embeddings(x, valid, segments)

        def hidden_from_embeddings(self, x, valid, segments=None):
            if not arm.layer_attn:
                return super().hidden_from_embeddings(x, valid, segments)
            states = [x]
            for i, block in enumerate(self.blocks):
                inp = x if i == 0 else self.depth_attn.mix(i, states)
                states.append(block(inp, valid) if segments is None else block(inp, valid, segments))
            return self.norm(states[-1])

    ArchModel.__name__ = ArchModel.__qualname__ = f"ArchModel_{arm.name}"
    return ArchModel


def _sync():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def time_optimizer(train_module, out_dir, on_build=None):
    """Wrap train_module.build_optimizer so every optimizer step appends {"step", "optim_ms"} to optim_time.jsonl.
    on_build(model, optimizer) runs once per build (run_arch.py records the parameter groups with it)."""
    original = train_module.build_optimizer
    path = Path(out_dir) / "optim_time.jsonl"   # created at the first step: the trainer wants a fresh --out

    def build(model, o, *args, **kwargs):
        optimizer = original(model, o, *args, **kwargs)
        inner = optimizer.step
        count = [0]

        def step(*a, **kw):
            _sync()
            start = time.perf_counter()
            result = inner(*a, **kw)
            _sync()
            count[0] += 1
            with open(path, "a") as f:
                f.write(json.dumps({"step": count[0], "optim_ms": (time.perf_counter() - start) * 1e3}) + "\n")
            return result

        optimizer.step = step
        if on_build is not None:
            on_build(model, optimizer)
        return optimizer

    train_module.build_optimizer = build

    def restore():
        train_module.build_optimizer = original

    return restore


def install(arm, train_module, head: str = "fold", out_dir=None, on_build=None):
    """All patches for one arm. Returns one callable that undoes them."""
    undo = [_set_head(head)]
    original_model = train_module.LanguageModel
    train_module.LanguageModel = arch_model_class(arm)
    undo.append(lambda: setattr(train_module, "LanguageModel", original_model))
    if arm.shared_mtp:
        from arch49m.shared_mtp import make_patched_loss

        original_loss = train_module.scored_ntp_loss
        train_module.scored_ntp_loss = make_patched_loss(original_loss)
        undo.append(lambda: setattr(train_module, "scored_ntp_loss", original_loss))
    if out_dir is not None:
        undo.append(time_optimizer(train_module, out_dir, on_build))

    def restore():
        for u in reversed(undo):
            u()

    return restore
