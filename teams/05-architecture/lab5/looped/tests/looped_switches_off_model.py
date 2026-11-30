"""Looped arms (Inkling 2 attention residuals and loop): with every new switch off, does this branch build and run
exactly main's model?

For four small models (dense head; dense head with MTP; KAS head; dense head with packed rows, a local-attention
layer and a sink) this records
  - the sorted state_dict as (name, shape, dtype), which does not depend on the machine, and
  - at seed 1234 on fixed inputs: a sha256 of the initial weights, of the logits, the scored next-token loss as float
    hex, and a sha256 of every gradient after one backward (these depend on the machine and the torch build);
and, from lab5/router_balance/switches_off_check.py, the exact losses and final-weight hash of four trainer steps.

    python looped_switches_off_model.py <harness dir> [<configs dir>]

It prints one JSON object. Run it in a fresh interpreter on the base commit's harness and again on the patched harness:
the two outputs must be identical. looped_switches_off_check.py does exactly that, live, on the machine it runs on.
The file lives in tests/ of the scratch tree that run_checks.sh builds; it is not part of the harness.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "lab5" / "router_balance"))
import switches_off_check  # noqa: E402

SEED = 1234
MODELS = ("dense", "dense_mtp", "kas", "packed_local_sink")


def _sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _signature(state):
    return [[k, list(v.shape), str(v.dtype)] for k, v in sorted(state.items())]


def fixture_cfg(harness, name, tmp, configs=None):
    """The small test model of tests/test_week2_model.fixture() with one of the four variations."""
    from week2.config import load, load_runtime, merge
    configs = Path(configs) if configs is not None else TEAM / "configs"
    c = merge(load_runtime(configs / "arms/t1.yaml"), load(configs / "small/smoke_resolution.yaml"))
    c["optim"]["lr"] = 1e-3
    m = c["model"]
    mtp = name == "dense_mtp"
    m.update(vocab_size=31, n_embd=16, n_layer=2, n_head=4, n_kv_head=2, block_size=8, mtp=mtp,
             mtp_weight=1.0 if mtp else 0.0)
    m["moe"].update(num_experts=4, top_k=2, num_shared=1, ffn_hidden=24)
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 256, (31, 4), dtype=np.uint8)
    lengths = rng.integers(1, 5, 31, dtype=np.int16)
    if name == "kas":
        rows = np.pad(rows, ((0, 0), (0, 28)))
        count = len(rows)
        path = Path(tmp) / "counts.json"
        path.write_text(json.dumps({
            "tokenizer_sha256": "a" * 64, "vocab_size": count, "total": [1] * count, "special_ids": [0, 1], "eos_id": 0,
            "summary": {"tokens": count, "ids_seen": count, "ids_zero": 0, "special_ids_seen": 2, "docs": 1},
            "sources": {"fixture": {"sha256": "b" * 64, "bytes": count, "tokens": count, "docs": 1}}}))
        m.update(head_mode="kas_v2", ke_max_pos=32, kas_prior={
            "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "tokenizer_sha256": "a" * 64, "add_eos_per_document": False})
    if name == "packed_local_sink":
        m.update(attn_pattern=["G", "L"], attn_window=3, attn_sink=True)
    return c, rows, lengths


def model_record(harness, name, configs=None):
    sys.path.insert(0, str(harness))
    from train_week2 import scored_ntp_loss
    from week2.model import LanguageModel
    with tempfile.TemporaryDirectory() as tmp:
        c, rows, lengths = fixture_cfg(harness, name, tmp, configs)
        torch.manual_seed(SEED)
        model = LanguageModel(c["model"], rows, lengths)
        state = model.state_dict()
        record = {"state_dict": _signature(state), "initial_weights_sha256": _sha(torch.cat([
            state[k].detach().float().reshape(-1) for k in sorted(state)]))}
        ids = (torch.arange(16).reshape(2, 8) * 5 + 3) % 31
        targets = (ids + 1) % 31
        targets[:, -2:] = -100
        segments = None
        if name == "packed_local_sink":
            doc = torch.tensor([[1, 1, 1, 2, 2, 2, 2, 0]] * 2, dtype=torch.int32)
            pos = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 0]] * 2, dtype=torch.int32)
            segments = (doc, pos)
        torch.manual_seed(SEED)
        model.train()
        valid = targets != -100
        logits = model.head(model.hidden(ids, valid) if segments is None else model.hidden(ids, valid, segments))
        record["logits_sha256"] = _sha(logits)
        torch.manual_seed(SEED)
        model.zero_grad()
        loss = scored_ntp_loss(model, ids, targets, segments)
        loss.backward()
        record["loss_hex"] = float(loss.detach()).hex()
        record["gradient_sha256"] = {k: (None if p.grad is None else _sha(p.grad)) for k, p in sorted(model.named_parameters())}
    return record


def run(harness, configs=None):
    harness = Path(harness)
    out = {name: model_record(harness, name, configs) for name in MODELS}
    out["trainer"] = switches_off_check.run(harness, Path(configs) if configs is not None else TEAM / "configs")
    return out


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None), indent=1))
