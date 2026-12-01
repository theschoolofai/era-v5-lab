"""Design task 4 (architecture discovery at 49M): arms, runner patches, fold head, optimizer timing.

The models here are Team 5's tiny KAS fixture (test_week2_kas_v2.py), not the 49M model, so the tests run on a laptop
CPU in seconds. The patches are process-global; every test restores them (``installed`` / ``head_installed``).
"""

import dataclasses
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

TEAMS = Path(__file__).resolve().parents[2]
SRC = TEAMS / "04-ke2" / "src"
HARNESS = TEAMS / "05-architecture" / "harness"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(TEAMS / "05-architecture" / "tests"))

from arch49m.arms import ARMS  # noqa: E402
from arch49m.install import arch_model_class, head_installed, time_optimizer  # noqa: E402
from test_week2_model import fixture  # noqa: E402
from week2.optim import build_optimizer  # noqa: E402

pytestmark = pytest.mark.no_kronecker


def tiny_cfg(tmp):
    """Team 5's tiny KAS model config (as in test_week2_kas_v2.FixtureParity.model)."""
    cfg, rows, lengths = fixture()
    rows = np.pad(rows, ((0, 0), (0, 28)))
    count = len(rows)
    path = Path(tmp) / "counts.json"
    spec = {"tokenizer_sha256": "a" * 64, "vocab_size": count,
            "total": [1] * count, "special_ids": [0, 1], "eos_id": 0,
            "summary": {"tokens": count, "ids_seen": count, "ids_zero": 0, "special_ids_seen": 2, "docs": 1},
            "sources": {"fixture": {"sha256": "b" * 64, "bytes": count, "tokens": count, "docs": 1}}}
    path.write_text(json.dumps(spec))
    cfg["model"].update(head_mode="kas_v2", ke_max_pos=32, kas_prior={
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tokenizer_sha256": "a" * 64, "add_eos_per_document": False})
    cfg["optim"].update(name="muon", muon_lr=0.006)
    return cfg, rows, lengths


def tiny_arch_model(arm, seed=0, head="fold"):
    with tempfile.TemporaryDirectory() as tmp:
        cfg, rows, lengths = tiny_cfg(tmp)
        torch.manual_seed(seed)
        with head_installed(head):
            return arch_model_class(arm)(cfg["model"], rows, lengths)


def ids_and_valid(vocab=31, b=2, t=8):
    ids = torch.randint(0, vocab, (b, t), generator=torch.Generator().manual_seed(3))
    return ids, torch.ones_like(ids, dtype=torch.bool)


def lm_loss(model):
    ids, valid = ids_and_valid()
    logits = model(ids, valid)
    return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                             ids[:, 1:].reshape(-1))


def diff_fields(a, b):
    return [f.name for f in dataclasses.fields(a) if f.name != "name" and getattr(a, f.name) != getattr(b, f.name)]


def test_arm_names():
    assert set(ARMS) == {"base", "drop00", "drop10", "drop20", "ngram2", "ngram3", "ngram4", "layerattn", "mtp"}


def test_arms_differ_from_base_in_one_field():
    for name, arm in ARMS.items():
        assert arm.name == name
        if name != "base":
            assert len(diff_fields(arm, ARMS["base"])) == 1, name


def test_dropout_rates():
    assert [ARMS[n].tok_dropout for n in ("drop00", "base", "drop10", "drop20")] == [0.0, 0.05, 0.10, 0.20]


@pytest.mark.parametrize("name", ["base", "drop00", "drop10", "drop20"])
def test_arm_sets_head_dropout(name):
    assert tiny_arch_model(ARMS[name]).head.tok_dropout == ARMS[name].tok_dropout


def test_dropout_zero_is_identity():  # Review Focus 5
    m = tiny_arch_model(ARMS["drop00"])
    h = torch.randn(3, m.spec["n_embd"])
    m.train()
    train_logits = m.head(h)
    m.eval()
    assert torch.equal(train_logits, m.head(h))


def test_fold_head_installed_and_restored():
    from week2 import kas_v2
    original = kas_v2.KASHead
    m = tiny_arch_model(ARMS["base"], head="fold")
    assert type(m.head).__name__ == "FoldedKASHead"
    assert kas_v2.KASHead is original
    assert type(tiny_arch_model(ARMS["base"], head="gather").head) is original


def test_fold_head_matches_kas_head():  # Review Focus 5
    g = tiny_arch_model(ARMS["base"], head="gather")
    f = tiny_arch_model(ARMS["base"], seed=9, head="fold")
    f.load_state_dict(g.state_dict(), strict=True)
    for mode in ("eval", "train"):
        getattr(g, mode)(), getattr(f, mode)()
        torch.manual_seed(0)
        lg = lm_loss(g)
        torch.manual_seed(0)
        lf = lm_loss(f)
        assert torch.allclose(lg, lf, rtol=0, atol=1e-5), (mode, lg.item(), lf.item())


def test_fold_head_rejects_a_chunk_correction():
    m = tiny_arch_model(ARMS["base"], head="fold")
    h = torch.randn(3, m.spec["n_embd"])
    with pytest.raises(ValueError, match="head_chunk"):
        m.head(h, m.head.dropped_correction())


def test_time_optimizer_logs_each_step(tmp_path):
    m = tiny_arch_model(ARMS["base"])
    cfg, _, _ = tiny_cfg(tmp_path)

    class Train:
        build_optimizer = staticmethod(build_optimizer)

    restore = time_optimizer(Train, tmp_path)
    try:
        opt = Train.build_optimizer(m, cfg["optim"])
        for _ in range(2):
            lm_loss(m).backward()
            opt.step()
            opt.zero_grad()
    finally:
        restore()
    rows = [json.loads(x) for x in (tmp_path / "optim_time.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2] and all(r["optim_ms"] > 0 for r in rows)
    assert Train.build_optimizer is build_optimizer


def test_run_arch_leaves_out_fresh_for_the_trainer(tmp_path, monkeypatch):
    """train_week2 refuses an existing --out ("Use a fresh output directory"), so nothing may create it first."""
    import train_week2
    from arch49m import run_arch

    out = tmp_path / "run"
    seen = {}
    monkeypatch.setattr(train_week2, "main", lambda: seen.setdefault("exists", out.exists()) or 0)
    saved = (train_week2.LanguageModel, train_week2.build_optimizer)
    try:
        run_arch.main(["--arm", "drop10", "--", "--config", "x.yaml", "--out", str(out)])
    finally:
        train_week2.LanguageModel, train_week2.build_optimizer = saved
    assert seen == {"exists": False}


NOT_YET = {"ngram2", "ngram3", "ngram4", "layerattn", "mtp"}   # Tasks 5 to 7 remove these marks


@pytest.mark.parametrize("name", [
    pytest.param(n, marks=pytest.mark.xfail(raises=NotImplementedError, strict=True)) if n in NOT_YET else n
    for n in sorted(ARMS)])
def test_arm_state_dict_roundtrip(name):  # Review Focus 4
    a, b = tiny_arch_model(ARMS[name], seed=0), tiny_arch_model(ARMS[name], seed=1)
    b.load_state_dict(a.state_dict(), strict=True)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
