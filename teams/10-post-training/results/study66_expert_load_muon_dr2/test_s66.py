"""Small, offline Study 66 regression fixtures."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import data_s66 as data
import load_muon_s66 as mu
import study_s66 as study
import verify_s66 as verify

STATIC = np.tile(np.arange(1, 17), (8, 1))


def test_iid_masks_and_source_weighting():
    pools = {"code": list(range(205)), "math": list(range(404))}
    rng = np.random.Generator(np.random.PCG64(6611))
    assert data.iid_schedule(pools, 6611) == [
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


def test_scaling():
    c = STATIC.copy()
    c[:, 1:4] = 1
    p, f, r = mu.static_scores(c)
    assert np.array_equal(np.sort(f), np.sort(r))
    assert np.array_equal(r, np.sort(f)[:, ::-1])
    assert np.array_equal(f, np.sqrt(np.clip(p, 0.25, 4)))
    mask = np.arange(416) % 3 == 1
    mask[:52] = False
    mask[4] = True
    for arm in mu.ARMS:
        scale = mu.Scaling(arm, c)
        vals, stats = scale.advance(c, mask)
        assert stats["q"] == 1 and stats["cast_error"] <= 1e-7
        assert (vals[mu.ATTENTION] == (0.8518 if arm == "G" else 1.0)).all()
        for l in range(8):
            idx = mask & ~mu.ATTENTION & (mu.LAYERS == l)
            raw = {"F": f, "R": r}.get(arm, np.ones_like(p))[l, mu.EXPERT[idx]]
            expected = raw / raw.mean() if arm not in ("G", "E") else 0.8518
            np.testing.assert_allclose(vals[idx], expected, rtol=0, atol=1e-12)
        assert scale.advance(c, np.zeros(416, bool))[1]["active_by_layer"] == [0] * 8


def test_online_isolation():
    def trace(changed):
        scale = mu.Scaling("O", STATIC)
        return [
            scale.advance(c, np.ones(416, bool))[0] for c in (STATIC, changed, changed)
        ]

    a, b = trace(STATIC), trace(STATIC[:, ::-1])
    assert (
        np.all(a[0] == 1)
        and np.array_equal(a[:2], b[:2])
        and not np.array_equal(a[2], b[2])
    )


def test_bitwise_uniform_b0_and_idle():
    def trace(arm):
        w = torch.nn.Parameter(torch.arange(12).reshape(3, 4).bfloat16())
        opt = mu.Study66MuonOptimizer(
            [(mu.NAMES[4], w)], arm=arm, seed=6611, static=STATIC * 0
        )
        snapshots = []
        for n in (1, 0, 1):
            w.grad = torch.ones_like(w)
            opt.step(np.full_like(STATIC, n), n, n)
            snapshots.append(
                (
                    w.detach().view(torch.int16).numpy().tobytes(),
                    opt.m_bufs[0].numpy().tobytes(),
                    opt.tau.copy(),
                    opt.rng_draws,
                    opt.ns_calls,
                )
            )
        assert snapshots[0] == snapshots[1] and opt.tau == [2.0] and opt.rng_draws == 24
        return snapshots

    assert trace("B0") == trace("F") == trace("R") == trace("O")


def evaluations():
    evals = {}
    fits = {}
    for k in ["base"] + [f"{s}_{a}" for s in data.SEEDS for a in mu.ARMS]:
        best = k.endswith(("_O", "_F"))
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
    res = study.analyze(ev, fits, True)
    assert (
        res["promote"] and set(res["pareto"]) == {"F", "O"} and res["resamples"] == 256
    )
    assert not study.analyze(ev, fits, False)["promote"]
    for i, sd in enumerate(data.SEEDS):
        ev[f"{sd}_O"]["metrics"]["L"] = float(i) + 2
    res = study.analyze(ev, fits, True)
    assert not res["promote"] and not res["equivalence"]
    assert res["contrasts"]["O-B0"]["L"]["lo"] == 0.5
    assert res["contrasts"]["O-B0"]["L"]["hi"] == 2.5


def test_verifier(tmp_path):
    ev, fits = evaluations()
    write = study.atomic_write_json
    for k, v in ev.items():
        write(tmp_path / f"eval_{k}.json", v)
    active = np.ones(416, bool)
    for k, v in fits.items():
        seed, arm = k.split("_")
        scale = mu.Scaling(arm, STATIC)
        _, initial = scale.advance(STATIC, active)
        _, later = scale.advance(STATIC, active)
        tel = [
            dict(
                initial if i == 1 else later,
                step=i,
                live=STATIC.tolist(),
                active_bits="ff" * 52,
                active_matrices=416,
                loss=1.0,
                quartiles=[dict(n=96, proposed=1.0, realized=1.0)] * 4,
            )
            for i in range(1, 65)
        ]
        v.update(
            arm=arm,
            seed=int(seed),
            schedule_sha256=data.EXPECTED_SCHEDULES[seed],
            frozen_before=mu.FROZEN,
            frozen_after=mu.FROZEN,
            frozen_ok=True,
            completed_steps=64,
            nonfinites=0,
            peak_allocated_gib=5.0,
            telemetry=tel,
            ns_calls=416 * 64,
            rng_draws=100000,
        )
        write(tmp_path / f"fit_{k}.json", v)
    cal = dict(
        counts=STATIC.tolist(),
        sha256=data.digest(STATIC.tolist()),
        **mu.audit_static(STATIC),
    )
    summary = dict(
        code_sha256=study.code_hashes(),
        study=66,
        status="complete",
        sr_parity=True,
        n_fits=24,
        n_evals=25,
        n_trainable_matrices=416,
        ckpt_sha256=data.EXPECTED_CKPT_SHA256,
        frozen_sha256=mu.FROZEN,
        inputs=dict(
            tok_sha256=data.EXPECTED_TOK_SHA256, a4_sha256=data.EXPECTED_A4_SHA256
        ),
        manifest_sha256=data.EXPECTED_MANIFEST,
        schedule_sha256=data.EXPECTED_SCHEDULES,
        calibration={str(s): cal for s in data.SEEDS},
        analysis=study.analyze(ev, fits, True),
        paired_active_diff_and_rms_delta=study.paired_activity(fits),
    )

    def check():
        write(tmp_path / "run_summary.json", summary)
        study.write_sha256sums(tmp_path)
        return verify.verify_out_dir(tmp_path)

    assert check()["status"] == "STUDY66_VERIFY_PASS"
    summary["code_sha256"]["study_s66.py"] = "0" * 64
    with pytest.raises(ValueError, match="code_sha256"):
        check()


def test_committed_routing_diag_and_rule6():
    import diag_s66 as diag

    res = diag.verify_diagnostics()
    assert res["status"] == "STUDY66_DIAG_PASS"
    assert res["routing"]["pearson_sft_indic"] == pytest.approx(0.6222334129793106, abs=1e-12)
    assert res["routing"]["spearman_sft_indic"] == pytest.approx(0.7240788321787672, abs=1e-12)
    assert res["routing"]["top25_indic_mean_rel"] == pytest.approx(2.4029063309885226, abs=1e-12)
    assert res["o_vs_f_step8_mean"] == pytest.approx(0.9956279861139153, abs=1e-12)
    assert res["o_vs_f_step64_mean"] == pytest.approx(0.9420257028607704, abs=1e-12)
    assert res["max_mean_error"] <= 1e-15

    r6 = diag.rule6_gradient_coverage_check()
    assert r6["identical"] and len(r6["fast_on_nonzero_grads"]) == 2
