"""Small, offline Study 67 regression fixtures."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import data_s67 as data
import load_muon_s67 as mu
import study_s67 as study
import verify_s67 as verify

STATIC = np.tile(np.arange(1, 17), (8, 1))


def test_iid_masks_and_source_weighting():
    pools = {"code": list(range(205)), "math": list(range(404))}
    rng = np.random.Generator(np.random.PCG64(6711))
    assert data.iid_schedule(pools, 6711) == [
        [int(rng.integers(n)) for n in (205, 205, 404, 404)] for _ in range(64)
    ]
    s = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 0]], dtype=torch.bool)
    p = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.bool)
    counts = data.route_counts([torch.tensor([0, 3]).expand(8, 2)] * 8, p, s, p)
    assert counts.sum(0)[:, 3].tolist() == [5] * 7 + [3]
    valid = torch.tensor([[1, 0], [1, 0], [1, 1], [1, 1]], dtype=torch.bool)
    y = torch.zeros_like(valid, dtype=torch.long)
    x = torch.zeros(4, 2, 2)
    x[2:, :, 0] = 1
    loss = data.balanced_loss(
        torch.nn.ModuleDict({"head": torch.nn.Identity()}), x, y, valid
    )
    assert loss.item() == pytest.approx((np.log(2) + np.log1p(np.exp(-1))) / 2)


@pytest.mark.parametrize("arm", mu.ARMS)
def test_scaling_and_causality(arm):
    a, r, z = verify.POLICY[arm]
    scale = mu.Scaling(arm)
    ema = np.zeros((8, 16))
    for c in (
        STATIC * 0,
        STATIC,
        STATIC[:, ::-1],
        np.tile([10000000] + [0] * 15, (8, 1)),
        STATIC * 0,
    ):
        for mask in (
            np.zeros(416, bool),
            np.arange(416) == 5,
            np.arange(416) % 3 == 1,
            np.ones(416, bool),
        ):
            raw = scale.raw()
            got, info = scale.advance(c, mask)
            assert np.array_equal(raw, info["scores"]) and np.array_equal(
                ema, info["ema"]
            )
            assert np.all(got[mu.ATTENTION] == a)
            for layer in range(8):
                idx = mask & ~mu.ATTENTION & (mu.LAYERS == layer)
                if not idx.any():
                    continue
                w = np.ones(16)
                if z and ema[layer].sum():
                    w = np.sqrt(np.clip(16 * ema[layer] / ema[layer].sum(), 0.25, 4))
                w = w[mu.EXPERT[idx]]
                np.testing.assert_allclose(
                    got[idx], r * w / w.mean(), atol=1e-12, rtol=0
                )
                assert abs(got[idx].mean() - r) <= 1e-12
                assert abs(got[idx].astype("f").mean(dtype=float) - r) <= 1e-7
            ema = 0.9 * ema + 0.1 * c
            assert np.array_equal(ema, scale.ema)

    def trace(changed):
        state = mu.Scaling(arm)
        return [
            state.advance(c, np.ones(416, bool))[1]["scores"]
            for c in (STATIC, changed, changed)
        ]

    x, y = trace(STATIC), trace(STATIC[:, ::-1])
    assert x[:2] == y[:2] and (x[2] != y[2]) == bool(z)


def test_unit_scores_bitwise_idle_and_restart(monkeypatch):
    import copy

    words = []
    original = mu.philox4x32_10_batched_u16

    def record(*args):
        value = original(*args)
        words.append(value.numpy().tobytes())
        return value

    monkeypatch.setattr(mu, "philox4x32_10_batched_u16", record)

    def trace(arm, restart):
        words.clear()
        w = torch.nn.Parameter(torch.arange(12).reshape(3, 4).bfloat16())
        opt = mu.Study67MuonOptimizer([(mu.NAMES[4], w)], arm=arm, seed=6711)
        assert opt.keys.tolist() == [list(mu.philox_key_u32_s60(6711, 4))]
        out = []
        for i in range(5):
            if restart and i == 2:
                opt = copy.deepcopy(opt)
                w = opt.params[0]
            w.grad = (
                None
                if i == 2
                else torch.zeros_like(w)
                if i == 3
                else torch.ones_like(w)
            )
            opt.step(np.full_like(STATIC, int(i != 1)), 1, 1)
            out.append(
                (
                    w.detach().view(torch.int16).numpy().tobytes(),
                    opt.m_bufs[0].numpy().tobytes(),
                    opt.tau.copy(),
                    words.copy(),
                    opt.rng_draws,
                    opt.ns_calls,
                )
            )
        assert (
            out[0] == out[1] == out[2] == out[3]
            and opt.tau == [2.0]
            and opt.rng_draws == 24
        )
        return out

    assert trace("B0", False) == trace("O", False) == trace("O", True)


def test_rounding():
    v = torch.full((65536,), 1.0 + 2**-10)
    assert (v.bfloat16() == 1).all()
    assert (mu.sr_bf16_from_u16_s60(v, torch.arange(65536)) > 1).sum() == 8192
    for bad in (float("nan"), float("inf")):
        with pytest.raises(FloatingPointError):
            mu.sr_bf16_from_u16_s60(torch.tensor([bad]), torch.tensor([1]))


def test_empty_gapped_padded_scalar():
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
    s = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    p = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    choices = [(torch.arange(24).reshape(3, 4, 2) + i) % 16 for i in range(8)]
    actual = data.route_counts(choices, valid, s, p)
    ref = np.zeros_like(actual)
    for row, l, j in np.ndindex(3, 8, 4):
        if (p if l < 7 else s)[row, j]:
            for e in choices[l][row, j]:
                ref[row, l, e] += 1
    assert np.array_equal(ref, actual)
    with pytest.raises(ValueError):
        data.route_counts(choices, valid, s, p | ~valid)


def evaluations():
    evals = {}
    fits = {}
    for k in ["base"] + [f"{s}_{a}" for s in data.SEEDS for a in mu.ARMS]:
        best = k.endswith("_P")
        totals = dict(
            code=1.9 if best else 2.0,
            math=1.9 if best else 2.0,
            K=0.0 if k == "base" else 0.1 if best else 0.2,
            D=1.0,
            code_tokens=1,
            math_tokens=1,
            K_tokens=1,
            D_tokens=1,
        )
        evals[k] = dict(
            totals=totals, metrics=study.endpoints(totals), eval_seconds=1.0
        )
        if k != "base":
            fits[k] = dict(fit_seconds=1.0)
    return evals, fits


def test_gates_and_resampling():
    ev, fits = evaluations()
    for sd in data.SEEDS:
        ev[f"{sd}_P"]["metrics"].update(K=0.2, D=99.0)
        fits[f"{sd}_P"]["fit_seconds"] = 1.05
    result = study.analyze(ev, fits, True)
    assert (
        result["promote"] and result["winner"] == "P" and len(result["contrasts"]) == 31
    )
    assert (
        result["resamples"] == 256
        and result["contrasts"]["(P-U)-(O-B0)"]["D"]["mean"] == 98.0
    )
    assert not study.analyze(ev, fits, False)["promote"]
    assert not study.analyze({k: v for k, v in ev.items() if k != "base"}, fits, True)[
        "promote"
    ]
    for i, sd in enumerate(data.SEEDS):
        ev[f"{sd}_P"]["metrics"]["L"] = float(i) + 2
    report = study.analyze(ev, fits, True)
    assert not report["promote"]
    assert report["contrasts"]["P-B0"]["L"]["lo"] == 0.5
    assert report["contrasts"]["P-B0"]["L"]["hi"] == 2.5


@pytest.mark.parametrize(
    "arm,metric,value",
    [
        ("P", "code", 2.0),
        ("P", "math", 2.0),
        ("P", "L", 2.0),
        ("P", "K", 0.20001),
        ("C", "K", 0.01),
        ("C", "L", 1.9),
        ("U", "L", 1.8),
        ("P", "time", 1.051),
        ("P", "mean", 1.991),
    ],
)
def test_conjunctive_veto(arm, metric, value):
    ev, fits = evaluations()
    for s in data.SEEDS:
        if metric == "time":
            fits[f"{s}_P"]["fit_seconds"] = value
        elif metric == "mean":
            ev[f"{s}_P"]["metrics"]["L"] = value
        elif metric != "K" or arm == "P":
            ev[f"6711_{arm}"]["metrics"][metric] = value
        else:
            ev[f"{s}_{arm}"]["metrics"][metric] = value
    assert study.analyze(ev, fits, True)["winner"] == "B0"


def coverage_fixture():
    def row(live, size):
        out = dict(live=live.tolist(), prefix=size, supervised=size)
        exp = mu.exposures(live, size, size)
        missing = sorted(n for n, e in zip(mu.NAMES, exp) if not e)
        paths = dict(
            grad_none=missing[:1],
            grad_all_zero=missing[1:],
            grad_nonzero=sorted(set(mu.NAMES) - set(missing)),
            frozen_grads=[],
        )
        return dict(
            out,
            on=paths,
            off=paths.copy(),
            explanations={n: "zero masked exposure" for n in missing},
        )

    arms = {a: row(np.tile([0, 2, 2] + [0] * 13, (8, 1)), 2) for a in mu.ARMS}
    return dict(
        all_active=row(np.ones((8, 16), dtype=int), 8),
        arms=arms,
        names_sha256=data.digest(mu.NAMES),
    )


def test_grad_coverage():
    lm = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(1)) for n in mu.NAMES])
    train = list(zip(mu.NAMES, lm))
    for p in lm:
        p.grad = torch.ones_like(p)
    report = coverage_fixture()
    assert study.coverage(lm, train) == report["all_active"]["on"]
    path = report["arms"]["B0"]["on"]
    for name in path["grad_none"]:
        lm[mu.NAMES.index(name)].grad = None
    for name in path["grad_all_zero"]:
        lm[mu.NAMES.index(name)].grad.zero_()
    assert study.coverage(lm, train) == path
    verify.check_rule6(report)
    for arm in mu.ARMS:
        for field in ("grad_none", "grad_all_zero"):
            bad = coverage_fixture()
            bad["arms"][arm]["off"][field] = []
            with pytest.raises(ValueError, match="coverage"):
                verify.check_rule6(bad)
    for field in ("grad_none", "grad_all_zero"):
        bad = coverage_fixture()
        for row in bad["arms"].values():
            omitted = row["on"][field].pop()
            del row["explanations"][omitted]
        with pytest.raises(ValueError, match="coverage"):
            verify.check_rule6(bad)
    for field in ("grad_nonzero", "frozen_grads"):
        bad = coverage_fixture()
        for side in ("on", "off"):
            bad["all_active"][side][field] = (
                [] if field == "grad_nonzero" else ["frozen"]
            )
        with pytest.raises(ValueError, match="coverage"):
            verify.check_rule6(bad)
    lm.append(torch.nn.Parameter(torch.zeros(1), requires_grad=False))
    lm[-1].grad = torch.ones(1)
    with pytest.raises(ValueError, match="frozen"):
        study.coverage(lm, train)


def test_raw_replay(monkeypatch):
    import copy

    ev, fits = evaluations()
    ev["6711_P"]["totals"]["code"] = 2.01
    ev["6711_P"]["metrics"] = study.endpoints(ev["6711_P"]["totals"])
    report = study.analyze(ev, fits, True)
    assert not report["promote"] and not report["gates"]["code"]
    monkeypatch.setattr(study, "endpoints", None)
    monkeypatch.setattr(study, "analyze", None)
    verify.check_analysis(ev, fits, report)
    for path, value in [
        (("means", "C", "K"), 0),
        (("contrasts", "P-B0", "code", "by_seed", "6711"), -0.1),
        (("contrasts", "(P-U)-(O-B0)", "D", "hi"), 0.1),
        (("gates", "code"), True),
        (("promote",), True),
    ]:
        bad = copy.deepcopy(report)
        row = bad
        for key in path[:-1]:
            row = row[key]
        row[path[-1]] = value
        with pytest.raises(ValueError):
            verify.check_analysis(ev, fits, bad)
    ev["6711_P"]["totals"]["code"] = 1.9
    with pytest.raises(ValueError, match="endpoints"):
        verify.check_analysis(ev, fits, report)


def test_checkpoint(tmp_path):
    out = tmp_path / "out"
    for name in ["eval_base", "fit_6711_B0", "eval_6711_B0"]:
        study.atomic_write_json(out / (name + ".json"), {"x": 1})
    hashes = study.code_hashes()
    saved = [torch.arange(4)]
    study.save_progress(out, hashes, study.ORDER[:1], saved)
    ev, fits, cache = study.resume(out, hashes)
    assert (
        len(ev) == 2
        and list(fits) == study.ORDER[:1]
        and torch.equal(saved[0], cache[0])
    )
    study.atomic_write_json(out / "eval_base.json", {"x": 2})
    with pytest.raises(ValueError, match="seal"):
        study.resume(out, hashes)


def synthetic(out):
    ev, fits = evaluations()
    write = study.atomic_write_json
    for k, row in ev.items():
        t = row["totals"]
        t.update(data.SUPPORT)
        for m in ("code", "math", "K", "D"):
            t[m] *= t[m + "_tokens"]
        row.update(
            metrics=study.endpoints(t),
            passages=256,
            indic_counts=np.tile([62123, 62123] + [0] * 14, (8, 1)).tolist(),
        )
        write(out / f"eval_{k}.json", row)
    active = np.arange(416) < 7
    live = np.tile([8, 8] + [0] * 14, (8, 1))
    for k, v in fits.items():
        seed, arm = k.split("_")
        scale = mu.Scaling(arm)
        tel = []
        for i in range(1, 65):
            _, info = scale.advance(live, active)
            tel.append(
                dict(
                    info,
                    step=i,
                    live=live.tolist(),
                    prefix=8,
                    supervised=8,
                    grad_inf=active.astype(float).tolist(),
                    active_bits=np.packbits(active).tobytes().hex(),
                    active_matrices=7,
                    loss=1.0,
                    quartiles=[
                        dict(
                            n=3 if j == (0 if i == 1 else 3) else 0,
                            proposed=0.0,
                            realized=0.0,
                        )
                        for j in range(4)
                    ],
                    peak_allocated_gib=1.0,
                    seconds=0.01,
                    update_sq=[[0.0, 0.0]] * 7,
                    proposed=0.0,
                    realized=0.0,
                    ns_calls=i * 7,
                    rng_draws=i * int(mu.NUMEL[:7].sum()),
                    tau=(active * i).tolist(),
                )
            )
        v.update(
            arm=arm,
            seed=int(seed),
            schedule_sha256=data.EXPECTED_SCHEDULES[seed],
            frozen_before=mu.FROZEN,
            frozen_after=mu.FROZEN,
            frozen_ok=True,
            completed_steps=64,
            nonfinites=0,
            peak_allocated_gib=1.0,
            telemetry=tel,
            ns_calls=tel[-1]["ns_calls"],
            rng_draws=tel[-1]["rng_draws"],
        )
        write(out / f"fit_{k}.json", v)
    diag = study.diagnostic(ev, fits)
    path = out / "routing_diagnostic.json"
    write(path, diag)
    summary = dict(
        code_sha256=study.code_hashes(),
        study=67,
        status="complete",
        sr_parity=True,
        n_fits=24,
        n_evals=25,
        n_trainable_matrices=416,
        fit_order=study.ORDER,
        wall_seconds=99.0,
        ckpt_sha256=data.EXPECTED_CKPT_SHA256,
        frozen_sha256=mu.FROZEN,
        inputs=data.EXPECTED_INPUTS,
        manifest_sha256=data.EXPECTED_MANIFEST,
        schedule_sha256=data.EXPECTED_SCHEDULES,
        rule6_grad_coverage=coverage_fixture(),
        routing_sha256=data.sha256_file(path),
        analysis=study.analyze(ev, fits, True),
    )
    write(out / "run_summary.json", summary)
    study.write_sha256sums(out)
    return summary, diag, ev, fits


def test_verifier(tmp_path):
    summary, diag, ev, fits = synthetic(tmp_path)
    assert verify.verify_out_dir(tmp_path)["status"] == "STUDY67_VERIFY_PASS"
    diag["fits"]["6711_B0"]["vs_fit"]["pearson"] = 0.0
    with pytest.raises(ValueError, match="correlation"):
        verify.check_routing(diag, ev, fits)
    path = tmp_path / "routing_diagnostic.json"
    study.atomic_write_json(path, diag)
    with pytest.raises(ValueError, match="SHA256SUMS"):
        verify.verify_out_dir(tmp_path)
    study.write_sha256sums(tmp_path)
    with pytest.raises(ValueError, match="routing digest"):
        verify.verify_out_dir(tmp_path)
    for hashes in (
        {},
        dict(study.code_hashes(), extra="0" * 64),
        dict(study.code_hashes(), study_s67="x"),
        {**study.code_hashes(), "study_s67.py": "0" * 64},
    ):
        summary.update(code_sha256=hashes)
        study.atomic_write_json(tmp_path / "run_summary.json", summary)
        study.write_sha256sums(tmp_path)
        with pytest.raises(ValueError, match="code_sha256"):
            verify.verify_out_dir(tmp_path)
    fit = fits["6711_C"]
    t = fit["telemetry"][1]
    for field in (
        "rng_draws",
        "ns_calls",
        "attention_mu",
        "mean_mu2",
        "active_bits",
        "scores",
        "ema",
        "tau",
        "grad_inf",
    ):
        old = t[field]
        t[field] = [] if isinstance(old, list) else 999
        with pytest.raises(ValueError):
            verify.check_steps(fit)
        t[field] = old


def test_nonfinite_and_frozen_write_veto(monkeypatch):
    model = torch.nn.Linear(2, 2)
    model.requires_grad_(False)
    model.register_buffer("fixed", torch.ones(1))
    monkeypatch.setattr(mu, "FROZEN", mu.frozen_all_sha256(model))
    study.check_frozen(model)
    model.fixed.zero_()
    with pytest.raises(RuntimeError, match="Frozen"):
        study.check_frozen(model)
    p = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.bfloat16))
    opt = mu.Study67MuonOptimizer([(mu.NAMES[0], p)], arm="P", seed=6711)
    p.grad = torch.full_like(p, float("nan"))
    with pytest.raises(FloatingPointError, match="gradient"):
        opt.step(STATIC, 68, 68)
    assert not opt.ns_calls and not opt.rng_draws


def test_full_matrix_replay():
    rng = np.random.default_rng(6713)
    params = [
        (n, torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16)))
        for n in mu.NAMES
    ]
    opt = mu.Study67MuonOptimizer(params, arm="C", seed=6713)
    steps = []
    for i in range(64):
        counts = np.stack(
            [
                np.bincount(
                    np.argsort(rng.random((8, 16)), axis=1)[:, :2].ravel(), minlength=16
                )
                for _ in range(8)
            ]
        )
        for j, (_, p) in enumerate(params):
            p.grad = (
                None
                if (i + j) % 7 == 0
                else torch.zeros_like(p)
                if j % 11 == 0
                else torch.ones_like(p)
            )
        t = opt.step(counts, 8, 8)
        steps.append(dict(t, loss=1.0, seconds=0.01, peak_allocated_gib=1.0))
    from unittest.mock import patch

    with patch.object(mu, "NUMEL", np.full(416, 4)):
        verify.check_steps(
            dict(
                telemetry=steps,
                completed_steps=64,
                arm="C",
                fit_seconds=1.0,
                peak_allocated_gib=1.0,
                ns_calls=opt.ns_calls,
                rng_draws=opt.rng_draws,
            )
        )
