"""Deterministic Study 69 regression tests. No remote or accelerator use."""

import json
import re
import tempfile
from pathlib import Path

import data_s69 as data
import numpy as np
import pytest
import rb_rlvr_s69 as rb
import study_s69 as study
import torch
import verify_s69 as verify
import veto_s69_cpu as veto

torch.set_num_threads(1)
test_enumeration = veto.enumeration
test_parser = veto.parser
test_virtual_stop = veto.edges
test_recovery = veto.recovery
test_audit = veto.split
test_tiny_ns5 = veto.ns5_veto


def test_nudge_through_head():
    head = study.FP32Head(4, 3, bias=False).bfloat16()
    with torch.no_grad():
        head.weight.copy_(torch.eye(3, 4))
    head.cache_weight()
    x = torch.tensor([[[1.0, -10.0, 2.0, 0.0]], [[1.0, -9.0, 2.0, 0.0]]], requires_grad=True)
    y = torch.zeros((2, 1), dtype=torch.long)
    z = head(x)
    a, q = rb.project(z, y, 1)
    args = (
        a.sigmoid(),
        torch.tensor([[1], [0]]),
        torch.tensor([1, 1]),
        torch.ones(2, dtype=torch.long),
        2,
    )
    w = rb.coefficients("BN", *args) - rb.coefficients("B", *args)
    loss = rb.surrogate(a, q, w)
    loss.backward()
    expected = (
        (z.detach()[0, 0].softmax(0) - torch.tensor([0.0, 1.0, 0.0]))
        @ head.weight.float()
        * rb.GAMMA
        / 4
    )
    torch.testing.assert_close(x.grad[0, 0], expected)
    assert not x.grad[1].any() and head.weight.grad is None
    torch.testing.assert_close(rb.surrogate(*rb.project(z + 50, y, 1), w), loss)


def test_sampled_gradient():
    torch.manual_seed(69)
    z = torch.randn(4, 4, 5, dtype=torch.double, requires_grad=True)
    y = torch.tensor([[0, 2, 3, 3], [1, 0, 2, 2], [4, 3, 4, 3], [2, 1, 0, 1]])
    t = torch.tensor([0, 1, 4, 2])
    lengths = (t + 1).clamp_max(4)
    r = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 1, 0]])
    a, q = rb.project(z, y, 0)
    w = rb.coefficients("G", a.sigmoid(), r, t, lengths, 2)
    loss = rb.surrogate(a, q, w)
    lp = z.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    exact = -(lp[0, 0] - lp[1, :2].sum() - lp[2].sum() + lp[3, :3].sum()) / 32
    torch.testing.assert_close(loss, exact)
    torch.testing.assert_close(torch.autograd.grad(loss, z)[0], torch.autograd.grad(exact, z)[0])


def test_streams_and_decode():
    keys = [(6911, "abc", i) for i in range(4)]

    def draws(keys, purpose="train-stop"):
        return study.uniforms(keys, purpose, 1, 10, "cpu")

    assert torch.equal(draws(keys)[1:3], draws(keys[1:3]))
    for tag in ("eval-stop", "train-content"):
        assert not torch.equal(draws(keys), draws(keys, tag))
    model = study.tiny_base()
    tok = study.TinyTokenizer()
    prompts = [(3,), (4, 5, 6), (5,), (4,)]
    ids, *_ = study.decode(model, tok, prompts, keys, 1, 8)
    for p, key, row in zip(prompts, keys, ids, strict=True):
        assert study.decode(model, tok, [p], [key], 1, 8)[0] == [row]
    model.lm_head._weight_fp32.fill_(torch.nan)
    with pytest.raises(FloatingPointError):
        study.decode(model, tok, prompts, keys, 1, 1)


def test_denominators_and_boundaries():
    a = {
        "strict_given_formatted": 0.75,
        "wrong_box_eos_rate": 0.25,
        "cap_rate": 0.1,
        "mean_len": 200,
        "n_W": 64,
        "n_formatted": 64,
        "n": 128,
        "wrong_fmt_eos": 0.125,
    }
    for key, limit, invalid in (
        ("n_W", 64, 63),
        ("n_formatted", 64, 63),
        ("mean_len", 170, 169),
        ("mean_len", 210, 211),
        ("cap_rate", 0.12, 0.121),
        ("wrong_fmt_eos", 0.145, 0.146),
        ("wrong_box_eos_rate", 0.27, 0.271),
        ("strict_given_formatted", 0.73, 0.729),
    ):
        assert verify.safety({**a, key: limit}, a)["passed"]
        assert not verify.safety({**a, key: invalid}, a)["passed"]


def fixture(cell, ids):
    base = cell == "base"
    seed, arm = (0, "U") if base else cell.split("_")
    seed = int(seed)
    rng = np.random.Generator(np.random.PCG64(seed))
    order = np.concatenate([rng.permutation(96) for _ in range(2)])
    rows = []
    for i in range(348):
        if i < (170 if arm == "BN" else 120):
            row = [1, 1, 1, 0, 110, 0, 0, 0]
        elif i < 265:
            row = [0, 1, 0, 0, 110, 1, int(i % 3 == 0), 1]
        else:
            row = [0, 0, 0, 0, 110, 0, 0, 0]
        rows.extend([row] * (4 if base else 2))
    return {
        "cell": cell,
        "ids": ids,
        "outcomes": rows,
        "steps": 0 if base else 24,
        "first": [] if base else ["0" * 64, ("1" if "B" in arm else "2") * 64],
        "frozen": ["3" * 64] * 2,
        "matrices": 3136,
        "train_s": 0 if base else 100,
        "eval_s": 30,
        "wall_s": 140,
        "times": [] if base else [[1, 1, 1, 1]] * 24,
        "rng_sha256": data.digest(study.encode([seed, order.tolist(), 448, 8, 8, study.SEEDS])),
    }


def test_synthetic_replay(capsys):
    cfg = study.config(False)
    ids = [row[0] for row in data.audited()["sealed"]]
    cells = {c: fixture(c, ids) for c in study.CELLS}
    with tempfile.TemporaryDirectory(dir=study.HERE) as tmp:
        root = Path(tmp)
        with pytest.raises(ValueError, match="incomplete"):
            verify.verify(root)
        for x in cells.values():
            study.publish(root, cfg, x)
        report = verify.verify(root)
        assert "STUDY69_VERIFY_PASS" in capsys.readouterr().out
        assert report["promote"] and report["synergy"]
        assert len(report["contrasts"]) == 6
        assert report["pooled"]["BN"]["n"] == 1392
        gen = np.random.Generator(np.random.PCG64(6999))
        sample = gen.integers(348, size=(20000, 348))
        diffs = ((sample >= 120) & (sample < 170)).mean(1)
        bounds = np.percentile(diffs, [0.416667, 99.583333]) * 100
        result = report["contrasts"]["BN-G"]
        np.testing.assert_allclose(bounds, [result["lo_pp"], result["hi_pp"]])
        m = root / "COMMITTED_base.json"
        manifest = json.loads(m.read_bytes())
        manifest["code_sha256"] = "a" * 64
        m.write_bytes(study.encode(manifest))
        with pytest.raises(ValueError, match="manifest checksum"):
            verify.verify(root)
        manifest.pop("checksum")
        manifest["checksum"] = data.digest(study.encode(manifest))
        m.write_bytes(study.encode(manifest))
        with pytest.raises(ValueError, match="commit mismatch"):
            verify.verify(root)
    cells["6911_BN"]["train_s"] = 111
    slow = verify.analyze(cells)
    assert slow["promote"] and not slow["cost_matched"]
    cells["6911_BN"]["train_s"] = 100
    cells["6911_BN"]["outcomes"] = cells["6911_G"]["outcomes"]
    assert not verify.analyze(cells)["gates"]["both_seeds"]
    cells["6911_BN"]["first"][1] = "8" * 64
    with pytest.raises(ValueError, match="step-one"):
        verify.validate(cells, cfg)


def test_surrogate_fp64_tail_gradient():
    a = torch.tensor([[20.0]], dtype=torch.float32, requires_grad=True)
    logq = torch.zeros_like(a)
    weights = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64)
    loss = rb.surrogate(a, logq, weights)
    loss.backward()
    assert a.grad is not None and a.grad.item() > 1e-9


def test_hygiene():
    # Keep the scan itself free of forbidden literal strings.
    words = [
        "a" + "100",
        "h" + "100",
        "h" + "200",
        "l" + "4",
        "nvi" + "dia",
        "int" + "el",
        "a" + "md",
        "mo" + "dal",
        "col" + "ab",
        "light" + "ning",
        "fire" + "works",
        "run" + "pod",
        "a" + "ws",
        "g" + "cp",
        "azu" + "re",
        "ge" + "force",
        "rt" + "x",
        "te" + "sla",
        "ad" + "amw",
    ]
    deny = re.compile(
        r"\b(?:"
        + "|".join(words)
        + r")\b|\b\d+\s*[gG]i?B\b|/(?:Us[e]rs|hom[e]|teamspa[c]e|tm[p])/",
        re.IGNORECASE,
    )
    for name in study.SOURCES:
        text = (study.HERE / (name + ".py")).read_text()
        assert not set(text) & {chr(8211), chr(8212)}
        assert not deny.findall(text), name
