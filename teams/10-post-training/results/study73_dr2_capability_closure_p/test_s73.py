"""Offline CPU contracts. Run the expensive native exposure gate separately."""

import copy
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

import data_s73 as d
import eval_s73 as ev
import muon_s73 as mu
import study_s73 as study
import verify_s73 as verify


def test_factors():
    h = np.zeros((8, 16))
    c = np.zeros_like(h, dtype=int)
    c[0, :2] = [2, 3]
    assert np.all(mu.factors(h, c, "P")[~mu.ATTENTION] == 1)
    h[0, :2] = [1, 63]
    f = mu.factors(h, c, "PR")
    assert np.all(f[mu.ATTENTION] == 0.69)
    np.testing.assert_allclose(f[4:10], [0.4] * 3 + [1.6] * 3)
    assert np.all(f[10:52] == 1)
    assert np.all(mu.factors(h, c, "BR") == 1)


def test_replay_only():
    c = np.zeros((8, 16), int)
    c[0, 1] = 8
    r = np.zeros_like(c)
    r[0, 0] = 2
    for arm in mu.ARMS:
        p = torch.nn.Parameter(torch.eye(8, dtype=torch.bfloat16))
        opt = mu.Muon([(mu.NAMES[4], p)], 7311, arm, True)
        opt.H[0, 0] = 5
        before = opt.H.copy()
        on = arm in mu.REPLAY
        p.grad = torch.ones_like(p) if on else torch.zeros_like(p)
        rec = opt.step(c, r)
        assert opt.last_mult[4] == 1 and rec["writes"] == ([4] if on else [])
        assert bool(opt.state) == on
        np.testing.assert_allclose(opt.H, 0.9 * before + 0.1 * c)
        if not on:
            p.grad = torch.ones_like(p)
            with pytest.raises(ValueError, match="off-mask"):
                opt.step(c, r)


def test_weighting():
    raw = {
        "dev": [10],
        "docs": [[1, 0], [7, 0], [4, 0]],
        "code": [1],
        "math": [1],
        "indic": [[0, 0]],
        "panels": {},
    }
    meta = {"docs": [["as", 1, 1], ["code", 7, 2], ["math", 12, 3]], "dev": [["u", 2]]}
    base = {"docs": [[1, 0], [7, 0], [3, 0]]}
    m = ev.metrics(raw, base, meta)
    assert m["bpb"] == pytest.approx(12 / (np.log(2) * 20))
    assert m["delta_bpb_all"] == pytest.approx(1 / (20 * np.log(2)))
    assert (
        m["general_nll_free"] == 2
        and m["general_nll_free_13"] == 1
        and m["violations"] == 1
    )
    assert m["argmax"] == "math"


def test_masks():
    a = ev.sequence([1, 2, 3, 4, 5])
    a["loss_mask"] = [0, 0, 0, 1, 0]
    x, y, v, m, p = ev.collate([a, ev.sequence([7, 8])], "cpu")
    assert y[m].tolist() == [4, 8] and x[m].tolist() == [3, 7]
    assert p.tolist() == [[1, 1, 1, 0], [1, 0, 0, 0]] and v.sum() == 5
    assert all(
        max(len(r["input_ids"]) - 1 for r in b) * len(b) <= 1024
        for b in ev.chunks([ev.sequence([0] * 700)] * 4)
    )


def test_idle_and_resume_oracle():
    c = np.ones((8, 16), int)
    x = torch.nn.Parameter(torch.ones(9, 7, dtype=torch.bfloat16))
    y = torch.nn.Parameter(x.detach().clone())
    a = mu.Muon([(mu.NAMES[5], x)], 7311, "B0", True)
    b = mu.Muon([(mu.NAMES[5], y)], 7311, "B0", True)
    for p in [x, y]:
        p.grad = torch.ones_like(p)
    a.step(c, c)
    b.step(c, c)
    receipt = a.idle(5)
    for grad in (None, torch.zeros_like(x)):
        x.grad = grad
        assert a.step(c, c, {})["writes"] == [] and a.idle(5) == receipt
    b.step_count += 2
    x.grad = y.grad
    a.step(c, c)
    b.step(c, c)
    assert torch.equal(x, y) and torch.equal(a.state[5], b.state[5])
    x.grad.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        a.step(c, c)


def test_words():
    assert mu.parity("cpu") == 65536


def test_bisect():
    for j in range(1, 62):
        m = study.bisect(
            [0, 6.0], [61, 5.549], lambda t, j=j: 5.549 if t >= j else 5.551
        )
        assert m["right"][0] == j and not m["miss"] and len(m["probes"]) <= 6
    assert study.bisect([0, 6], [1, 5.539], None)["miss"]


def test_manifest():
    x = d.load(False)
    assert d.validate(x)
    x["train"][0]["id"] = "tampered"
    with pytest.raises(ValueError):
        d.validate(x)


def test_corrupt_receipt(tmp_path):
    study.save_cell(tmp_path, "Base", {"tag": 1}, "test")
    (tmp_path / "Base.json").write_text("{}")
    with pytest.raises(ValueError):
        study.read_cell(tmp_path, "Base", "test")


def test_isolated_copy(tmp_path):
    for name in study.PROGRAM:
        shutil.copyfile(d.ROOT / name, tmp_path / name)
    env = dict(
        os.environ,
        PYTHONPATH="",
        TMPDIR=str(tmp_path),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
    )

    def run(*args):
        return subprocess.check_output(
            [sys.executable, *args], cwd=tmp_path, env=env, text=True
        )

    assert "STUDY73_SELF_TEST_PASS" in run("study_s73.py", "--self-test")
    (tmp_path / ".ops").mkdir()
    shutil.copyfile(d.BUNDLE, tmp_path / ".ops" / d.BUNDLE.name)
    assert "STUDY73_VERIFY_PASS" in run("verify_s73.py", "--synthetic")
    result = json.loads((tmp_path / ".ops/synthetic/decision.json").read_bytes())
    assert result["reject_reasons"] == ["synthetic fixture"] and not result["promote"]
    assert result["bootstrap"] == 10000
    assert result["intervals"]["243_P"]["delta_bpb_all"][1] < 0


def test_offline_native_image(tmp_path):
    for file in study.PROGRAM:
        shutil.copyfile(d.ROOT / file, tmp_path / file)
    (tmp_path / ".ops").mkdir()
    shutil.copyfile(d.BUNDLE, tmp_path / ".ops" / d.BUNDLE.name)
    shutil.copytree(d.RUNTIME, tmp_path / ".ops/native")
    env = dict(
        os.environ,
        PYTHONPATH="",
        TMPDIR=str(tmp_path),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
    )
    output = subprocess.check_output(
        [sys.executable, "study_s73.py", "--smoke"], cwd=tmp_path, env=env, text=True
    )
    assert "STUDY73_NATIVE_SMOKE_PASS" in output


def test_whitespace_closed_turn():
    data = d.load()
    bundle = d.native()
    ids = bundle.artifacts.tokenizer.encode(" \n").ids
    assert bundle.completion_bytes(ids) == b" \n"
    panel = d.panels(data["dev"])
    row = ev.flags(bundle, d.prefix(panel["45"][0]), ids + [130816])
    assert row == [1, 0, 0, 0, 0, len(ids) + 1, 1]
    raw = {
        "docs": [[1, 0]] * 1059,
        "indic": [[1, 0]] * 256,
        "code": [1] * 48,
        "math": [1] * 96,
        "dev": [1] * 147,
        "panels": {k: [row] * len(rows) for k, rows in panel.items()},
    }
    metrics = verify.measured(raw, raw, data)
    assert metrics["empty45"] == metrics["cl45"] == 45 and metrics["valid45"] == 0
    row[2] = 1
    with pytest.raises(ValueError, match="turn"):
        verify.measured(raw, raw, data)


def test_thresholds():
    cells = {}
    intervals = {}
    for s, arm in study.ORDER:
        c = arm in ("P", "PR")
        metrics = {
            "max_slice": 0.01 - 0.007 * c,
            "delta_bpb_all": 0.003 - 0.003 * c,
            "violations": 0,
            "cl32": 26,
            "cl45": 34 + c,
            "valid45": 34 + c,
            "rep32": 0,
            "rep45": 0,
            "general_nll_free": 5.0 - 0.1 * c,
            "general_nll_free_13": 5.0 - 0.1 * c,
            "K": 0.1 - 0.01 * c,
            "eval_nll": 5.0 - 0.02 * c,
            "L": 5.0 - 0.01 * c,
            "slices": dict.fromkeys(d.SLICES, 0.0),
        }
        closed = [1, 0, 1, 0, 0, 4, 0]
        eos = [0, 0, 0, 1, 0, 1, 0]
        panels = {
            k: [closed] * metrics["cl" + k] + [eos] * (int(k) - metrics["cl" + k])
            for k in ("32", "45")
        }
        cells[s, arm] = {
            "match": {"miss": False},
            "seconds": 100,
            "scores": {
                p: {"metrics": metrics.copy(), "raw": {"panels": copy.deepcopy(panels)}}
                for p in verify.POINTS
            },
        }
        intervals["243_" + arm] = {
            "eval_nll": [-0.02, -0.01],
            "delta_bpb_all": [-0.004, -0.002],
        }
    # One lost prompt and two gained prompts are a net win for this seed.
    panel = cells[7311, "P"]["scores"]["243"]["raw"]["panels"]["45"]
    panel[0], panel[35] = panel[35], panel[0]
    result = verify.decide(cells, intervals)
    assert result["promote"]
    counts = result["closure"]["243_P"]
    assert counts["per_seed"]["7311"] == {
        "cl45_gained": 2,
        "cl45_lost": 1,
        "cl45_net": 1,
    }
    assert counts["pooled"] == {"cl45_gained": 3, "cl45_lost": 1, "cl45_net": 2}
    variant = copy.deepcopy(cells)
    tied = variant[7311, "PR"]["scores"]["243"]
    tied["metrics"]["cl45"] = 34
    tied["raw"]["panels"]["45"][34] = eos
    assert verify.decide(variant, intervals)["reject_reasons"] == [
        "243_PR mean closure"
    ]
    # A negative net at either point vetoes even when the other seed wins.
    for point in verify.POINTS:
        variant = copy.deepcopy(cells)
        score = variant[7311, "PR"]["scores"][point]
        score["metrics"]["cl45"] = 33
        score["raw"]["panels"]["45"][33:35] = [eos, eos]
        reasons = verify.decide(variant, intervals)["reject_reasons"]
        assert point + "_PR_7311 cl45" in reasons
    for k, value in [
        ("max_slice", 0.02),
        ("valid45", 33),
        ("K", 1.0),
        ("general_nll_free_13", 6.0),
        ("rep32", 1),
        ("violations", 1),
    ]:
        variant = copy.deepcopy(cells)
        variant[7311, "PR"]["scores"]["matched"]["metrics"][k] = value
        assert not verify.decide(variant, intervals)["promote"]
    cells[7311, "P"]["seconds"] = 121
    assert not verify.decide(cells, intervals)["promote"]


def test_offline_coverage_and_dose():
    data = d.load(False)
    for s in d.SEEDS:
        plan = data["plans"][str(s)]
        counts = [
            sum(sum(data["train"][i]["loss_mask"][1:]) for i in batch)
            for batch in plan["chat"]
        ]
        assert sorted(i for row in plan["chat"] for i in row) == list(range(3609))
        r = np.cumsum([sum(len(ids) - 1 for ids in row) for row in plan["replay"]])
        assert r.tolist() == [
            round(48079 * sum(counts[: min(t, 182)]) / sum(counts[:182]))
            for t in range(1, 244)
        ]
        assert all(
            x[0] == 130725 and 36 not in x[1:-1] for b in plan["replay"] for x in b
        )


def test_bad_word():
    with pytest.raises(FloatingPointError):
        mu.sr_bf16_from_u16_s60(torch.tensor([float("nan")]), torch.tensor([0]))


def test_reforecast():
    import time

    b = study.Budget(time.time() + 200)
    with pytest.raises(TimeoutError):
        b.forecast()


@pytest.mark.parametrize("excess", [0, 1])
def test_startup_full_shapes_and_peak(monkeypatch, excess):
    from types import SimpleNamespace

    # Tiny weights exercise the ordering and threshold without device allocation.
    train = [(n, torch.nn.Parameter(torch.tensor([[1.001]]))) for n in mu.NAMES]
    lm = SimpleNamespace(named_parameters=lambda: iter(train))
    model = SimpleNamespace(
        lm=lm, d={"dev": []}, b=None, indic=[], cache_reference=lambda *_: None
    )
    calls = []

    def prepare(_):
        for _, p in train:
            p.data = p.data.bfloat16()
        return train, []

    def step(_, opt, chat, replay, device, force):
        assert force and device == "cpu"
        assert len(chat[0]["input_ids"]) == len(replay[0]) == 1025
        calls.append(len(opt.state))
        for index, (_, p) in enumerate(train):
            opt.state[index] = torch.ones_like(p)
            p.data.add_(1)
        return {"active": 416, "n": 1024, "extra": 1024}

    def score(_, rows, device, amp=True, ref=None, save=None):
        assert device == "cpu" and len(rows[0]["input_ids"]) == 2049
        if save is not None:
            assert not calls and train[0][1].dtype == torch.float32
            save.append("base")
        elif amp:
            assert ref == ["base"] and calls == [0, 416]
            calls.append("paired")

    monkeypatch.setattr(mu, "prepare", prepare)
    monkeypatch.setattr(mu, "Muon", lambda *_: SimpleNamespace(state={}))
    monkeypatch.setattr(study, "train_step", step)
    monkeypatch.setattr(ev, "score_rows", score)
    monkeypatch.setattr(ev, "losses", lambda *_: torch.zeros(1, 2))
    monkeypatch.setattr(ev, "greedy_many", lambda *a, **kw: None)
    monkeypatch.setattr(mu, "parity", lambda _: 65536)
    monkeypatch.setattr(mu, "frozen_all_sha256", lambda _: mu.FROZEN)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 5 * 2**30 + excess)
    if excess:
        with pytest.raises(ValueError, match="startup peak"):
            study.startup(model, "cpu")
    else:
        assert study.startup(model, "cpu")["peak"] == 5 * 2**30
        assert all(torch.equal(p, torch.tensor([[1.001]])) for _, p in train)
    assert calls == [0, 416, "paired"]
