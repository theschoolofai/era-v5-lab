"""Public offline tests. Private prerequisites are checked only when available."""

import errno
import json
import os
import re

import numpy as np
import pytest
import torch

import data_s70 as data
import muon_s70 as mu
import study_s70 as study
import verify_s70 as verify
import veto_s70_cpu as veto


def test_hygiene():
    words = [
        "nvi" + "dia",
        "in" + "tel",
        "a" + "md",
        "ap" + "ple",
        "ge" + "force",
        "light" + "ning",
        "co" + "lab",
        "a" + "ws",
        "g" + "cp",
        "azu" + "re",
        "run" + "pod",
        "ka" + "ggle",
        "ten" + "sordock",
        "vas" + "t",
        "lam" + "bda",
        "fire" + "works",
        "a" + "100",
        "h" + "100",
        "h" + "200",
        "l" + "40s",
        "l" + "4",
        "a" + "10",
        "r" + "tx",
        "ry" + "zen",
        "xe" + "on",
    ]
    bad = (
        r"(?i)\b(?:"
        + "|".join(words)
        + r")\b|\b\d+(?:\.\d+)?\s*gi?b\b|/(?:Use"
        + r"rs|ho"
        + r"me|tm"
        + r"p|team"
        + r"space|vo"
        + r"l)/|ad"
        + "amw"
    )
    assert len(verify.SOURCES) == 6
    for name in verify.SOURCES:
        text = (data.HERE / (name + ".py")).read_bytes().decode("ascii")
        assert not re.findall(bad, text), name


def test_disjointness():
    fp = data.fingerprints("A B C D E F G H I")
    idx = data.Index()
    idx.add(fp)
    assert idx.collision(data.fingerprints("a B C D E f g H"))
    assert not idx.collision(data.fingerprints("a B C D E f g"))
    assert idx.collision(data.fingerprints("a! b c d e f g h i"))
    idx.add(data.fingerprints("def f(x):", "return  x + 1", True))
    assert idx.collision(data.fingerprints("def g(x):", "return x+1", True))
    assert not idx.collision(data.fingerprints("def g(x):", "return x-2", True))


def test_deny_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "HERE", tmp_path)
    with pytest.raises(FileNotFoundError):
        data.deny()
    with pytest.raises(ValueError):
        data.checked(b"bad", "0" * 64)


def test_ast_selection():
    assert list(data.records("math", [{"question": "QA", "answer": "<<3=3>>3"}])) == [
        ("qa", "QA", "3", "")
    ]
    assert (
        next(
            iter(
                data.records(
                    "winogrande",
                    [{"sentence": "the _", "answer": "2", "option2": "cat"}],
                )
            )
        )[1]
        == "the cat"
    )


def test_token_boundary():
    class Tokenizer:
        eos_token_id = 1

        def encode(self, q, **kw):
            return list(range(len(q)))

        def apply_chat_template(self, chat, **kw):
            return (
                [2, 3]
                if len(chat) == 1
                else [2, 3] + [4] * len(chat[1]["content"]) + [1]
            )

    t = Tokenizer()
    assert data.tokenize(t, "x", "a" * 253)[1] == 2
    assert data.tokenize(t, "x", "a" * 254) is None
    assert not data.tokenize(t, "x" * 8, "")
    assert data.tokenize(t, "x" * 9, "")[1] == 1


def test_arms():
    hits = np.array([[0, 0, 1, 7]])
    p = mu.Scaling("P", 1, 4)
    s = mu.Scaling("S", 1, 4)
    assert p.factors(hits)[0] == 0.69
    assert np.array_equal(p.factors(hits)[1], np.ones_like(hits))
    assert np.array_equal(s.factors(hits)[1], np.sqrt(0.9 + 0.1 * hits / 2))
    p.after_write(hits)
    weights = p.factors(hits)[1]
    assert weights[0, :2].tolist() == [1.0, 1.0] and weights[
        0, 2:
    ].sum() == pytest.approx(2)
    assert mu.FAN == pytest.approx(np.sqrt(1 - (1 - 0.69**2) * 2 / 8))
    with pytest.raises(ValueError):
        mu.match_gain(1, 0)
    for seed in verify.SEEDS:
        assert verify.CELLS.index(f"{seed}_P") < verify.CELLS.index(f"{seed}_C")


def test_tiny():
    veto.tiny()


def test_control():
    veto.controls()


def test_philox():
    veto.rounding()


def test_faults():
    assert veto.recovery() == 120


def test_full_fixture(tmp_path):
    cfg = verify.config(False, True)
    for row in veto.fixture():
        study.publish(tmp_path, cfg, row)
    report = verify.verify(tmp_path)
    assert report["synthetic"] and not report["promote"] and report["synergy"]
    assert report["contrasts"]["P-B0"]["L"]["ci"] == pytest.approx([-0.02] * 2)
    cells = verify.read_cells(tmp_path, cfg)
    assert verify.analyze(cells, False)["promote"]
    cells["7012_C"]["trace"][0]["norm"] += 0.001
    with pytest.raises(ValueError):
        verify.validate(cells, cfg)


def test_cluster_ratio():
    draws = verify.bootstrap(
        ["a", "a", "b"], np.array([[0.0], [0.0], [1.0]]), np.random.default_rng(7099)
    )
    assert sorted(set(draws[:, 0])) == [0, 1 / 3, 1]


@pytest.mark.parametrize(
    "key",
    [
        "sha256",
        "checksum",
        "config_sha256",
        "code_sha256",
        "data_sha256",
        "key",
        "payload",
    ],
)
def test_tamper(tmp_path, key):
    cfg = verify.config(True)
    study.publish(tmp_path, cfg, next(veto.fixture(True)))
    path = tmp_path / "COMMITTED_base.json"
    m = json.loads(path.read_bytes())
    if key == "payload":
        (tmp_path / (m["key"] + ".json")).write_bytes(b"{}")
    else:
        m[key] = "../bad" if key == "key" else "f" * 64
        if key != "checksum":
            m.pop("checksum")
            m["checksum"] = data.sha(m)
        path.write_bytes(data.encode(m))
    with pytest.raises(ValueError):
        verify.read_cells(tmp_path, cfg, True)


def test_fuse(tmp_path, monkeypatch):
    def unsupported(*a):
        raise OSError(errno.EOPNOTSUPP, "unsupported")

    monkeypatch.setattr(os, "link", unsupported)
    monkeypatch.setattr(os, "fsync", unsupported)
    cfg = verify.config(True)
    x = next(veto.fixture(True))
    study.publish(tmp_path, cfg, x)
    assert verify.read_cells(tmp_path, cfg, True) == {"base": x}
    with pytest.raises(FileExistsError):
        study.publish(tmp_path, cfg, x)


def test_checkpoint_refuses_eval():
    m, t = study.make(True)
    with pytest.raises(ValueError):
        study.backward(m, t, data.synthetic()["ret"][:8])
    with pytest.raises(FloatingPointError):
        mu.sr_bf16_from_u16_s60(torch.tensor([float("inf")]), torch.zeros(1))


def test_resume(tmp_path):
    cfg = verify.config(True)
    for row in veto.fixture(True):
        study.publish(tmp_path, cfg, row)
    assert study.run(tmp_path, tiny=True, resume=True) == 0
    with pytest.raises(FileExistsError):
        study.run(tmp_path, tiny=True)


def test_staged_or_fixture():
    if (data.OPS / data.BUNDLE).is_file():
        veto.check_data()
    else:
        parts = data.synthetic()
        assert [len(v) for v in parts.values()] == [512, 256, 256]


def test_replay():
    if (
        data.HERE.parent / "study68_prod_wd_replay_p_dr2" / "load_muon_s68.py"
    ).is_file():
        veto.replay()
    else:
        scale = mu.Scaling("P", 1, 4)
        counts = np.array([[1, 2, 3, 4]])
        scale.after_write(counts)
        assert np.array_equal(scale.ema, 0.1 * counts)


def test_production_layout_without_storage():
    from transformers import OlmoeConfig, OlmoeForCausalLM

    with torch.device("meta"):
        cfg = OlmoeConfig(
            num_hidden_layers=16,
            num_experts=64,
            num_experts_per_tok=8,
            hidden_size=2048,
            intermediate_size=1024,
            num_attention_heads=16,
            num_key_value_heads=16,
        )
        model = OlmoeForCausalLM(cfg).bfloat16()
        blocks = mu.entries(model)
    assert sorted(i for _, _, ids, _ in blocks for i in ids) == list(range(3136))
    assert sum(len(ids) for _, _, ids, e in blocks if e is None) == 64
    assert sum(len(ids) for _, _, ids, e in blocks if e is not None) == 3072
    for p, _, ids, _ in blocks:
        assert mu.view(p, len(ids)).shape[-2:] in [
            (2048, 2048),
            (1024, 2048),
            (2048, 1024),
        ]
    assert all(
        not p.requires_grad
        for name, p in model.named_parameters()
        if "gate.weight" in name
        or "norm" in name
        or "embed" in name
        or "lm_head" in name
    )


def test_one_writer(tmp_path):
    with study.lease(tmp_path), pytest.raises(BlockingIOError), study.lease(tmp_path):
        pass


def test_budget(monkeypatch):
    monkeypatch.setattr(study.time, "time", fixed_time)
    for k, v in {
        "DEADLINE": 7000,
        "START": 0,
        "RATE": 2.55,
        "FORECAST": 3.5,
        "PRIOR": 0,
    }.items():
        monkeypatch.setenv("S70_" + k, str(v))
    study.budget({"7011_B0": {"wall_s": 200}})
    with pytest.raises(ValueError, match="reforecast"):
        study.budget({"7011_B0": {"wall_s": 400}})
    monkeypatch.setenv("S70_DEADLINE", "500")
    with pytest.raises(ValueError, match="teardown"):
        study.budget({})


def fixed_time():
    return 500
