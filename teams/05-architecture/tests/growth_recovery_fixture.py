"""Synthetic recovery fixture using unmodified lab model/Muon/AdamW/sampler.

The optimizer fixture applies TSAI shape grouping explicitly. It does not patch
or certify the native trainer factory. Tiny synthetic updates are mechanics
tests, not the required 49M–100M architecture experiments or a trained source.
"""

import copy
import hashlib
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
from week2.data import BatchStream
from week2.growth_depth import build_depth_growth, load_depth_growth
from week2.growth_experts import build_expert_growth, load_expert_growth
from week2.growth_optimizer import audit_optimizer, migrate_optimizer_state, tree_sha256
from week2.growth_sparse import build_sparse_upcycle, load_sparse_upcycle
from week2.kas_v2 import FIXTURE_SHA
from week2.model import LanguageModel
from week2.optim import MUON, Muon, Optimizers, lr_scale, set_lr_scale


STAGES = ("dense", "upcycle", "depth_stack", "depth_interposed", "depth_interior", "expert_warm", "expert_no_warm", "combined")
MAPS = dict(depth_stack=[0, 1, 1], depth_interposed=[0, 0, 1], depth_interior=[0, 1, 0])


def settings(stage="dense"):
    return dict(name="muon", muon_lr=0.006, lr=0.001, betas=[0.9, 0.999], eps=1e-8,
                weight_decay=0.0, schedule="wsd", warmup_frac=0 if stage == "expert_no_warm" else 0.5,
                decay_frac=0.25, final_lr_frac=0.0, head_sgd=False, router_on_muon=True)


def specification(stage):
    if stage not in STAGES:
        raise ValueError("Unknown fixture stage")
    deep = stage.startswith("depth_") or stage == "combined"
    experts = 1 if stage == "dense" else (16 if stage.startswith("expert_") or stage == "combined" else 8)
    return dict(n_embd=16, n_layer=3 if deep else 2, n_head=4, n_kv_head=2,
                norm_eps=1e-5, rope_theta=10000.0, block_size=8, attn_pattern=["G"] * (3 if deep else 2),
                head_mode="kas_v2", vocab_size=31, mtp=False,
                moe=dict(num_experts=experts, num_shared=0, top_k=1 if experts == 1 else 2,
                         ffn_hidden=32 if experts == 1 else 4, bias=False, bias_gamma=0.001))


def model_for(stage, preserve_rng=False):
    rows = np.random.default_rng(7).integers(0, 256, (31, 4), dtype=np.uint8)
    lengths = np.full(31, 4, dtype=np.int16)
    def construct():
        with patch("week2.kas_v2.initialize_prior", return_value={"test_only": True}):
            return LanguageModel(specification(stage), rows, lengths)
    if preserve_rng:
        with torch.random.fork_rng(devices=[]):
            return construct()
    return construct()


def optimizer_for(model, stage="dense"):
    opts = settings(stage)
    # Test fixture composition only; the production audit calls the native
    # factory separately and rejects its outdated membership when applicable.
    optimizer = Optimizers([
        ("muon", Muon([p for p in model.parameters() if p.ndim == 2], lr=opts["muon_lr"], weight_decay=0, **MUON)),
        ("adamw", torch.optim.AdamW([p for p in model.parameters() if p.ndim == 1],
                                    lr=opts["lr"], betas=tuple(opts["betas"]), eps=opts["eps"], weight_decay=0)),
    ])
    audit_optimizer(model, optimizer)
    return optimizer


class Documents:
    def __init__(self):
        generator = torch.Generator().manual_seed(89)
        self.windows = list(range(11))
        tokens = torch.randint(0, 31, (11, 8), generator=generator)
        self.lengths = 3 + torch.arange(11) % 6
        self.y = tokens.masked_fill(torch.arange(8)[None] >= self.lengths[:, None], -100)
        self.x = torch.zeros_like(tokens)
        self.x[:, 0] = 1
        self.x[:, 1:] = tokens[:, :-1]

    def batch(self, indices, device):
        return self.x[indices].to(device), self.y[indices].to(device), self.lengths[indices].to(device)


def stream_for():
    return BatchStream(Documents(), batch_size=2, seed=1234)


def progress(initial_tokens=0):
    return dict(step=0, scored_tokens=0, cumulative_scored_tokens=initial_tokens, trace=[])


def update(model, optimizer, stream, state, stage):
    model.train()
    x, y, _ = stream.next("cpu")
    optimizer.zero_grad(set_to_none=True)
    model.clear_router_bias_load()
    logits = model(x, y != -100)
    count = int((y != -100).sum())
    factor = 1 + 0.0001 * (random.random() + float(np.random.random()))
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum") / count * factor
    if not bool(torch.isfinite(loss)):
        raise ValueError("Nonfinite fixture loss")
    loss.backward()
    step = state["step"] + 1
    set_lr_scale(optimizer, lr_scale(step, 8, settings(stage)))
    optimizer.step()
    model.update_router_bias()
    state["step"] = step
    state["scored_tokens"] += count
    state["cumulative_scored_tokens"] += count
    state["trace"].append(dict(step=step, loss_hex=float(loss.detach()).hex(),
                                batch_sha256=tree_sha256((x, y)),
                                lrs={kind: inner.param_groups[0]["lr"] for kind, inner in optimizer.named}))


def prepare(stage):
    model, stream = model_for("dense"), stream_for()
    optimizer = optimizer_for(model)
    current = progress()
    lineage = dict(kind="fresh_dense_fixture", seed=1234)
    if stage == "dense":
        return model, optimizer, stream, current, lineage
    for _ in range(3):
        update(model, optimizer, stream, current, "dense")

    def transition(destination, kind, **kwargs):
        nonlocal model, optimizer, current, lineage
        target = model_for(destination, preserve_rng=True)
        builder, loader = {
            "upcycle": (build_sparse_upcycle, load_sparse_upcycle),
            "depth": (build_depth_growth, load_depth_growth),
            "experts": (build_expert_growth, load_expert_growth),
        }[kind]
        state, receipt = builder(model, target, **kwargs)
        loader(model, target, state, receipt, **kwargs)
        target_optimizer = optimizer_for(target, destination)
        migration = migrate_optimizer_state(model, target, optimizer, target_optimizer, receipt)
        lineage = dict(parent=lineage, model_conversion_sha256=tree_sha256(receipt),
                       optimizer_migration=migration)
        model, optimizer, current = target, target_optimizer, progress(current["cumulative_scored_tokens"])

    transition("upcycle", "upcycle", seed=101234)
    if stage == "upcycle":
        return model, optimizer, stream, current, lineage
    for _ in range(2):
        update(model, optimizer, stream, current, "upcycle")
    if stage.startswith("depth_"):
        transition(stage, "depth", layer_map=MAPS[stage])
    elif stage.startswith("expert_"):
        transition(stage, "experts", seed=201234)
    else:
        transition("depth_interposed", "depth", layer_map=MAPS["depth_interposed"])
        for _ in range(2):
            update(model, optimizer, stream, current, "depth_interposed")
        transition("combined", "experts", seed=201234)
    return model, optimizer, stream, current, lineage


def identity_for(stage, model, lineage):
    paths = [Path(__file__), *list((TEAM / "harness/week2").glob("growth_*.py")),
             TEAM / "harness/week2/model.py", TEAM / "harness/week2/optim.py",
             TEAM / "harness/week2/data.py", TEAM / "harness/week2/team7_checkpoints.py"]
    return dict(stage_id=stage, run_id=f"recovery-fixture-{stage}-1234", model_spec=copy.deepcopy(model.spec),
                schedule=dict(total_steps=8, optim=settings(stage)),
                artifacts=dict(scope="synthetic_byte_table_and_prior_fixture", codec_fixture_sha256=FIXTURE_SHA),
                data_sha256=tree_sha256((Documents().x, Documents().y)),
                code_sha256={str(path.relative_to(TEAM)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                environment=dict(torch=str(torch.__version__), device="cpu", threads=1, deterministic=True),
                lineage_sha256=tree_sha256(lineage))
