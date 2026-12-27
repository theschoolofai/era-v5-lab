"""Offline regression tests. Admission depends separately on real panel capacity."""

import itertools
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import data_s74 as data
import launch_s74 as launch
import muon_s74 as mu
import study_s74 as study
import verify_s74 as verify
import veto_s74_cpu as veto


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_hygiene():
    assert len(verify.SOURCES) == 6
    for n in verify.SOURCES:
        verify.hygiene((data.HERE / (n + ".py")).read_bytes())
    for bad in (b"48 " + b"GB", b"l" + b"40s", b"light" + b"ning", b"\xe2\x80\x94"):
        with pytest.raises(ValueError):
            verify.hygiene(bad)


def test_panel_upper_bound():
    import tarfile

    with tarfile.open(data.OPS / "django") as archive:
        modules = {data.sha(name) for name, *_ in data.functions(archive)}
    _, _, _, excluded = data.priors()
    assert len(modules) == 498 and len(modules - excluded) == 39
    assert len(modules - excluded) < 192


def test_history():
    assert veto.history()["G_se"] == pytest.approx(0.0028684415084)
    assert veto.masks()["train"]["targets"] == 33118


def test_firewall():
    index = data.Index()
    index.add(data.fingerprints("one two three four five six seven eight nine ten"))
    assert index.collision(
        data.fingerprints("ONE two three four five six seven eight nine ten more")
    )
    index.add(data.fingerprints("def x():", "return fun( 42 )", True))
    assert index.collision(data.fingerprints("def z():", "return fun(42)", True))
    for q in ("alpha", "Alpha bETA!", "alpha beta more"):
        assert data.prefix_collision(q, data.PrefixIndex({"alpha beta"}))
    assert not data.prefix_collision("alphabet", {"alpha beta"})


def test_order_and_singleton_groups():
    pairs = [(str(i), f"ask about {i}", str(i), "") for i in range(201)]
    idx = data.Index()
    idx.prompts = set()
    parts = {"dev": [], "target": []}
    from unittest.mock import patch

    with patch.object(data, "tokenize", return_value=([1, 2], 1)):
        data.select("math", pairs + pairs, None, idx, set(), set(), parts, [])
    ids = [r["group"] for r in parts["dev"] + parts["target"]]
    assert len(parts["dev"]) == 64
    assert ids == sorted({data.sha(r[0]) for r in pairs}, key=data.order)[:192]


def test_optimizer():
    assert veto.schedule() == 11
    assert veto.replay_veto()["legacy_warm_changes"] > 0
    assert veto.rounding_veto() == 65536


def test_nan():
    opt = mu.Muon(study.tiny_base(), "P_1", 7211)
    for p, *_ in opt.blocks:
        p.grad = torch.zeros_like(p)
    opt.blocks[0][0].grad[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        opt.step(np.ones((16, 4), int))


def test_real_clamp_and_replay():
    assert veto.corners() == 21 and len(verify.CORNERS) == 21
    assert veto.cascade_veto()["null_kl"] == 0
    assert veto.real_veto()["bit_exact_null"]


def test_layer_means(monkeypatch):
    churn = torch.arange(16 * 37, dtype=torch.float64).view(16, 37) / 592
    shapes = []
    original = torch.Tensor.mean

    def track(x, dim):
        shapes.append(tuple(x.shape))
        return original(x, dim)

    monkeypatch.setattr(torch.Tensor, "mean", track)
    assert torch.equal(study.layer_means(churn, None), original(churn, 1))
    split = study.layer_means(churn, [])
    assert torch.equal(split[8:], study.layer_means(churn[8:], None))
    assert shapes == [(16, 37), (8, 37), (8, 37), (8, 37)]


@pytest.mark.parametrize("perturb", [False, True])
def test_donor_self_check(tmp_path, monkeypatch, capsys, perturb):
    monkeypatch.setenv("S74_EPHEMERAL", "1")
    cfg, parts = verify.config(True), data.synthetic(True)
    cache = {"ret": {}, "fresh": {}}
    study.execute("base", cfg, parts, cache, {}, {}, tmp_path)
    original = study.retention

    def checked(*args, **kwargs):
        result = original(*args, **kwargs)
        if perturb and kwargs.get("residuals") is not None:
            result["G"][0] = float(np.nextafter(result["G"][0], np.inf))
        return result

    monkeypatch.setattr(study, "retention", checked)
    args = ("7211_Q", cfg, parts, cache, {}, {}, tmp_path)
    if perturb:
        with pytest.raises(ValueError, match="donor self replay"):
            study.execute(*args)
    else:
        result = study.execute(*args)
        assert set(result["ret"]) == {"free", "clamped"}
    lines = [
        line.split(maxsplit=3)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("S74_DONOR_SELF_CHECK")
    ]
    assert [line[2] for line in lines] == (["ret"] if perturb else ["ret", "fresh"])
    for _, cell, _, report in lines:
        delta = json.loads(report)
        assert cell == "7211_Q" and "max_ulp" in delta.pop("split_vs_unsplit")
        assert set(delta) == {"K", "G", "layers", "churn"}
        for metric, d in delta.items():
            assert d["count"] == int(perturb and metric == "G")
            assert (d["max_abs"] > 0) == bool(d["count"])


def test_router_metrics():
    g = study.tiny_base().model.layers[0].mlp.gate
    x = torch.eye(16, dtype=torch.bfloat16)[:3]
    z, _w, ids = g(x)
    d = mu.Diagnostics()
    d.mask = torch.tensor([[True, True, False]])
    d.proposed[0] = ids.flip(1)
    d.add(0, g, x, z, ids)
    r = d.report()["0"]
    assert r["rho"] == pytest.approx(0, abs=1e-6)
    assert r["changed_ids"] == 2 and r["kappa"] is None and r["n"] == 2
    assert sum(r["proposed"]) == sum(r["dispatched"]) == 4
    assert r["offset"] == pytest.approx(
        float(np.ptp(z[:2].float().softmax(-1).mean(0).detach().numpy()))
    )


def test_shapley_symmetry():
    assert veto.arithmetic() == pytest.approx(3.796788, abs=1e-6)
    f = {
        "".join(code): i**3 for i, code in enumerate(itertools.product("EJ", repeat=4))
    }
    d = verify.decomposition(f)
    assert d["h"] + d["q"] + d["v"] + d["x"] == pytest.approx(d["T"])
    assert d["W_reverse"] == f["JJJJ"] - f["JEEE"]


def test_matching():
    def point(l, g):
        return {"L": [l], "K": [g], "G": [g]}

    b = {"64": point(2, 3)}
    p = {"0": point(3, 2), "16": point(1, 6), "32": point(3, 7), "48": point(1, 8)}
    assert verify.matched(b, p)["G"] == 1
    assert verify.matched({"64": point(0, 0)}, p) is None


def test_interrupted_snapshot(tmp_path):
    p = tmp_path / "cursor"
    study.snapshot(p, "a", {"x": torch.ones(3)})
    assert study.restore(p, "a")["x"].sum() == 3
    with pytest.raises(ValueError):
        study.restore(p, "b")
    (tmp_path / json.loads(p.read_bytes())["name"]).write_bytes(b"x")
    with pytest.raises(ValueError):
        study.restore(p, "a")


@pytest.mark.parametrize(
    "point",
    [
        "before_payload",
        "after_payload",
        "after_payload_sync",
        "before_manifest",
        "before",
        "published",
        "synced",
        "after",
    ],
)
def test_publish_fault(tmp_path, point):
    def crash(name):
        if name == point:
            raise InterruptedError(name)

    cfg, cells = veto.fixture()
    with pytest.raises(InterruptedError):
        study.publish(tmp_path, cfg, cells["base"], crash)
    expected = point in ("published", "synced", "after")
    assert bool(verify.read_cells(tmp_path, cfg, True)) == expected
    if not expected:
        study.publish(tmp_path, cfg, cells["base"])
    assert verify.read_cells(tmp_path, cfg, True)["base"] == cells["base"]


def test_synthetic(tmp_path):
    result = veto.synthetic_run(tmp_path)
    assert result["diagnostics"]["recipe"] and not result["advance"]
    assert result["code_sha256"] == verify.config()["code_sha256"]
    assert "prefix_code_sha256" not in result
    assert len(result["intervals"]) == 16 and result["draws"] == 100000
    (tmp_path / "extra.json").write_bytes(b'"24 ' + b'GB"')
    with pytest.raises(ValueError, match="forbidden"):
        verify.verify(tmp_path)


def test_pinned_prefix(tmp_path):
    cfg = verify.config()
    old = verify.prefix_config(cfg)
    assert old and data.sha(old) == verify.PREFIX_CONFIG_SHA256
    assert verify.prefix_config(verify.config(True)) is None
    assert verify.prefix_config(verify.config(False, True)) is None
    assert verify.prefix_config({**cfg, "lr": 0.01}) is None
    prefix = verify.CELLS[: verify.PREFIX_COUNT]
    assert len(prefix) == 9 and prefix[-1] == "7211_P_1"
    source = data.HERE / "out"
    for cell in prefix:
        path = tmp_path / f"COMMITTED_{cell}.json"
        raw = (source / path.name).read_bytes()
        m = json.loads(raw)
        payload = tmp_path / (m["key"] + ".json")
        payload.write_bytes((source / payload.name).read_bytes())
        path.write_bytes(raw)
    assert list(verify.read_cells(tmp_path, cfg, partial=True)) == prefix
    path.unlink()
    with pytest.raises(ValueError, match="manifest identity"):
        verify.read_cells(tmp_path, cfg, partial=True)
    # A valid internal checksum cannot authorize even a metadata-only change.
    m.pop("checksum")
    m["seal_s"] += 1
    path.write_bytes(data.encode({**m, "checksum": data.sha(m)}))
    with pytest.raises(ValueError, match="manifest identity"):
        verify.read_cells(tmp_path, cfg, partial=True)
    path.write_bytes(raw)
    m["cell"] = "7211_Q"
    (tmp_path / "COMMITTED_7211_Q.json").write_bytes(
        data.encode({**m, "checksum": data.sha(m)})
    )
    with pytest.raises(ValueError, match="manifest identity"):
        verify.read_cells(tmp_path, cfg, partial=True)


def test_pinned_twenty(tmp_path):
    cfg = verify.config()
    assert verify.PREFIX_V1 + verify.PREFIX_V2 == verify.CELLS[:20]
    assert verify.CELLS[20:] == ["7212_Q", "7212_E", "7212_J"]
    source = data.HERE / "out"
    for cell in verify.CELLS[:20]:
        path = tmp_path / f"COMMITTED_{cell}.json"
        raw = (source / path.name).read_bytes()
        payload = tmp_path / (json.loads(raw)["key"] + ".json")
        payload.write_bytes((source / payload.name).read_bytes())
        path.write_bytes(raw)
    assert list(verify.read_cells(tmp_path, cfg, partial=True)) == verify.CELLS[:20]

    def reject(config=cfg):
        with pytest.raises(ValueError, match="manifest identity"):
            verify.read_cells(tmp_path, config, partial=True)

    reject({**cfg, "lr": 0.01})
    reject({**cfg, "code_sha256": verify.PREFIX_V2_CODE_SHA256})
    path.unlink()
    reject()
    path.write_bytes(raw)
    for cell in ("base", "7211_J", "7212_P_1"):
        manifest = tmp_path / f"COMMITTED_{cell}.json"
        original = manifest.read_bytes()
        m = json.loads(original)
        m.pop("checksum")
        m["seal_s"] += 1
        manifest.write_bytes(data.encode({**m, "checksum": data.sha(m)}))
        reject()
        manifest.write_bytes(original)
    m["cell"] = "7212_Q"
    (tmp_path / "COMMITTED_7212_Q.json").write_bytes(
        data.encode({**m, "checksum": data.sha(m)})
    )
    reject()


def test_last_cell_survives_reconstruction_failure(tmp_path, monkeypatch):
    import transformers

    assert transformers.__version__ == "5.22.1"
    monkeypatch.setenv("S74_EPHEMERAL", "1")
    monkeypatch.setenv("S74_DEADLINE", "9999999999")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        Mock(return_value=SimpleNamespace(total_memory=2**36)),
    )
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", Mock())
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    monkeypatch.setattr(
        study.shutil, "disk_usage", Mock(return_value=SimpleNamespace(free=2**37))
    )
    monkeypatch.setattr(study.os, "sysconf", Mock(return_value=2**20))
    monkeypatch.setattr(study, "budget", Mock())
    monkeypatch.setattr(study, "rebuild_cache", Mock())
    monkeypatch.setattr(
        study, "read_cells", Mock(return_value={key: {} for key in verify.CELLS[:20]})
    )
    monkeypatch.setattr(study, "validate", Mock())
    executed = []

    def execute(cell, *args):
        executed.append(cell)
        return {"cell": cell}

    def fail(cells):
        assert list(cells) == verify.CELLS
        manifest = json.loads((tmp_path / "COMMITTED_7212_J.json").read_bytes())
        payload = (tmp_path / (manifest["key"] + ".json")).read_bytes()
        assert data.digest(payload) == manifest["sha256"]
        assert json.loads(payload) == cells["7212_J"]
        raise ValueError("forced reconstruction failure")

    monkeypatch.setattr(study, "execute", execute)
    monkeypatch.setattr(study, "reconstruct", fail)
    with pytest.raises(ValueError, match="forced reconstruction failure"):
        study.run(tmp_path, resume=True)
    assert executed == verify.CELLS[20:]


@pytest.mark.parametrize("mode,key", [("free", "K"), ("clamped", "clamped")])
@pytest.mark.parametrize("drift", [0.0003, 0.002])
def test_reconstruct_receipt(mode, key, drift, capsys):
    _, cells = veto.fixture()
    # Opposing shifts isolate the per-seed test from the pooled gate.
    for seed, sign in zip(verify.SEEDS, (-1, 1)):
        row = cells[f"{seed}_J"]["ret"][mode]
        row["K"] = [x + sign * drift for x in row["K"]]
    if drift > 0.001:
        with pytest.raises(ValueError, match="historical reconstruction " + key):
            verify.reconstruct(cells)
    else:
        verify.reconstruct(cells)
    tag, raw = capsys.readouterr().out.strip().split(maxsplit=1)
    receipt = json.loads(raw)
    assert tag == "S74_RECONSTRUCT"
    assert {"G", "K", "clamped", "pooled"} <= receipt.keys()
    assert receipt["max_abs_diffs"][key] == pytest.approx(drift)
    assert receipt["diffs"][key] == pytest.approx([-drift, drift])


def test_pooled_and_gap_limits():
    _, cells = veto.fixture()
    for seed in verify.SEEDS:
        cells[f"{seed}_Q"]["eval"] = [verify.HIST["Q"][0] + 0.0003] * 256
    verify.reconstruct(cells)
    cells["7211_P_0"]["ret"]["free"]["G"] = [3 + verify.GAPS[0] + 0.0002] * 256
    with pytest.raises(ValueError, match="historical reconstruction G"):
        verify.reconstruct(cells)
    cells["7211_Q"]["eval"] = [verify.HIST["Q"][0] + 0.0008] * 256
    with pytest.raises(ValueError, match="historical reconstruction Q"):
        verify.reconstruct(cells)


def test_identity_diagnostics(capsys):
    cfg, cells = veto.fixture()
    corner = cells["7211_J"]["swaps"]["ret"]["EEEE"]
    corner["layers"][3] = 1e-15
    corner["K"][7] += 0.125
    with pytest.raises(ValueError, match="identity replay"):
        verify.validate(cells, cfg)
    delta = json.loads(capsys.readouterr().out.splitlines()[-1].split(maxsplit=4)[4])
    assert delta["layers"] == {"max_abs": 1e-15, "argmax": 3, "count": 1}
    assert delta["K"]["argmax"] == 7 and delta["K"]["count"] == 1
    assert delta["G"]["count"] == delta["churn"]["count"] == 0


def test_veto_drift():
    cfg, cells = veto.fixture()
    cells["7211_E"]["trace"][-1]["attention_total"] *= 1.02
    with pytest.raises(ValueError, match="energy"):
        verify.reconstruct(cells)
    del cells["7211_E"]
    with pytest.raises(ValueError, match="order"):
        verify.validate(cells, cfg)


def test_late_and_promotion_gates():
    fields = [
        "d1L",
        "d1K",
        "d1G",
        "d0G",
        "D",
        "attention",
        "load",
        "interaction",
        "T",
        "H",
        "W",
        "H_reverse",
        "W_reverse",
        "h-w",
        "I",
        "q",
        "v",
        "x",
    ]
    ci = {
        name: {
            "mean": 0.01,
            "lower": 0.008,
            "upper": 0.012,
            "seeds": [0.01, 0.01],
            "sources": [0.01, 0.01],
            "leave10": 0.01,
        }
        for name in fields
    }
    for name in fields[:3]:
        ci[name].update(
            mean=-0.01,
            upper=-0.008,
            lower=-0.012,
            seeds=[-0.01] * 2,
            sources=[-0.01] * 2,
        )
    match = [{"G": 0.005}] * 2
    d = verify.gates(ci, match, 1.1, 1, 0, False)
    assert d["recipe"] and d["idle"] and d["dominance"] == "residual" and d["resolved"]
    d = verify.gates(ci, [None], 1.1, 1, 1, False)
    assert not d["recipe"] and not d["idle"] and d["skip"]
    ci["d1G"]["upper"] = 0.005
    ci["T"]["seeds"][1] = -0.001
    d = verify.gates(ci, match, 1.1, 1, 0, True)
    assert not d["recipe"] and not d["localization"] and not d["skip"] and not d["late"]


def test_cap():
    assert veto.cost()
    assert launch.allowance(0, 0, 1.25, 6) == 14400
    assert launch.allowance(0, 14399, 1.65) == 1
    assert launch.allowance(2.293161780555554, 4931, 1.65, 5.05) == 5714
    for args in [
        (5.5, 0, 1.96),
        (0, 14400, 1.65),
        (0, 0, 2.36),
        (5.49, 0, 2.35),
        (0, 0, 1.65, 6.01),
    ]:
        with pytest.raises(ValueError):
            launch.allowance(*args)
    for before in (
        {"remaining_usd": 5.49, "active_jobs": 0, "active_studios": 0},
        {"remaining_usd": 10, "active_jobs": 1, "active_studios": 0},
    ):
        with pytest.raises(ValueError, match="balance"):
            launch.authorize(before, 0)


def test_settlement_limit(monkeypatch):
    monkeypatch.setattr(launch.time, "sleep", Mock())
    monkeypatch.setattr(launch, "save", Mock())
    after = {"month_cost_usd": 1, "active_jobs": 0, "active_studios": 0}
    monkeypatch.setattr(launch, "check_lightning", Mock(return_value=after))
    receipt = {"billed_seconds": 14700, "hard_cap_usd": 5.05}
    launch.settle({"month_cost_usd": 0}, 0, 1, receipt)
    assert receipt["settled"]
    receipt["billed_seconds"] += 1
    with pytest.raises(ValueError, match="cap overrun"):
        launch.settle({"month_cost_usd": 0}, 0, 1, receipt)


def test_account_switch(monkeypatch):
    previous = {
        "cumulative_usd": 4.860213630555549,
        "baseline_usd": 19.864541799,
        "billed_seconds": 9961,
    }
    team = "f20201351h-org/default-project"
    calls = Mock(
        side_effect=[
            {"total_cost": "38.277878401222225"},
            [],
            [],
            {"total_cost": "1", "remaining_usd": "0.32"},
            [],
            [],
        ]
    )
    monkeypatch.setattr(launch, "lit_json", calls)
    before = launch.check_lightning(team)
    assert calls.call_args_list[0].args[2] == team.split("/")[0]
    prior = launch.prior_cost(previous, before)
    assert prior == previous["cumulative_usd"] and before["remaining_usd"] == 1.7221
    assert launch.allowance(prior, previous["billed_seconds"], 2.35, 6) == 1446
    same = {**before, "teamspace": launch.TEAM, "month_cost_usd": 24.9}
    assert launch.prior_cost(previous, same) == pytest.approx(
        24.9 - previous["baseline_usd"]
    )
    with pytest.raises(ValueError, match="balance"):
        launch.authorize(launch.check_lightning(team), prior, 6)
    with pytest.raises(ValueError, match="grant"):
        launch.check_lightning("other/project")


def test_read_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launch, "OPS", tmp_path)
    monkeypatch.setattr(launch, "BILL", tmp_path / "bill")
    monkeypatch.setattr(
        launch, "build_bundle", Mock(return_value=(None, "digest", "cfg"))
    )
    monkeypatch.setattr(launch, "resume_archive", Mock(return_value=9))
    monkeypatch.setattr(launch, "launch", Mock(side_effect=AssertionError))
    monkeypatch.setattr(sys, "argv", ["launch_s74.py"])
    calls = Mock(side_effect=[{"total_cost": "18"}, [{"status": "running"}], []])
    monkeypatch.setattr(launch, "lit_json", calls)
    monkeypatch.setattr(launch, "lit", Mock(side_effect=AssertionError))
    launch.main()
    output = capsys.readouterr().out
    assert calls.call_count == 3 and "active_jobs=1" in output
    assert "package_verified=1" in output and "resume=9" in output


@pytest.mark.parametrize("status", ["completed", "preempted", "download_error"])
def test_teardown(tmp_path, monkeypatch, status):
    calls = []

    def record(*args, **kwargs):
        calls.append(args[:2])
        assert "other/project" in args
        if args[:2] == ("job", "run"):
            assert (
                args[args.index("--interruptible") + 1] == "true"
                and args[args.index("--max-run-attempts") + 1] == "1"
            )
        return ""

    def get(*args, **kwargs):
        assert "other/project" in args
        return {
            args[2]: {
                "status": "completed" if status == "download_error" else status,
                "total_cost": 0.1,
            }
        }

    def harvest(job, teamspace):
        assert teamspace == args.teamspace
        calls.append(("harvest", job))
        if status == "download_error":
            raise RuntimeError("harvest failed")
        return len(verify.CELLS) if status == "completed" else 2

    for k, v in {
        "OPS": tmp_path,
        "ROOT": tmp_path,
        "BILL": tmp_path / "bill",
        "lit": record,
        "lit_json": get,
        "harvest": harvest,
        "settle": Mock(),
        "authorize": Mock(),
        "config": Mock(return_value={"code_sha256": "x", "data_sha256": "y"}),
    }.items():
        monkeypatch.setattr(launch, k, v)
    monkeypatch.setattr(launch.signal, "signal", Mock())
    (tmp_path / "cpu_veto_report.json").write_bytes(
        data.encode(
            {
                "passed": 12,
                "required": 12,
                "paid_ready": True,
                "code_sha256": "x",
                "data_sha256": "y",
            }
        )
    )
    args = SimpleNamespace(
        teamspace="other/project",
        max_rate_usd=2.35,
        hard_cap_usd=5.50,
        reforecast_cap_usd=5.50,
    )
    (tmp_path / "resume_out.tar.gz").write_bytes(b"resume")
    if status == "download_error":
        with pytest.raises(RuntimeError, match="harvest failed"):
            launch.launch(
                args, tmp_path / "bundle", "x", "y", {"month_cost_usd": 1.0}, 0.1, 2
            )
        assert calls[-1] == ("studio", "stop") and ("studio", "delete") not in calls
        return
    result = launch.launch(
        args, tmp_path / "bundle", "x", "y", {"month_cost_usd": 1.0}, 0.1, 2
    )
    assert calls[-2][0] == "harvest" and calls[-1] == ("studio", "delete")
    assert result["status"] == status and result["committed"] == (
        23 if status == "completed" else 2
    )
    assert calls.count(("teamspace", "files")) == 2


def test_stale_cache():
    m, t = study.make(True)
    rows = data.synthetic(True)["ret"]
    _, _, ids, _ = study.logs(m, t, rows)
    store = []
    study.capture(m, t, rows, ids[:8], store)
    with pytest.raises(ValueError, match="stale"):
        study.replay(m, t, list(reversed(rows)), store[0])


def test_no_backward_double_count():
    m, t = study.make(True)
    rows = next(study.batches(data.synthetic(True), 7211))
    t.diagnostic = mu.Diagnostics()
    hit, _ = study.backward(m, t, rows)
    report = t.diagnostic.report()
    assert all(d["n"] == sum(len(r["ids"]) - 1 for r in rows) for d in report.values())
    assert hit[0].tolist() == report["0"]["dispatched"]


def test_checkpoint_replay(tmp_path):
    cfg = verify.config(True)
    parts = data.synthetic(True)

    def execute(work):
        cache = {"ret": {}, "fresh": {}}
        study.execute("base", cfg, parts, cache, {}, {}, work)
        return study.execute("7211_P_0", cfg, parts, cache, {}, {}, work)

    expected = execute(tmp_path / "intact")
    from unittest.mock import patch

    original = study.snapshot

    def crash(path, identity, obj):
        original(path, identity, obj)
        raise InterruptedError

    with patch.object(study, "snapshot", crash), pytest.raises(InterruptedError):
        execute(tmp_path / "resume")
    actual = execute(tmp_path / "resume")
    for k in ("trace", "order", "frozen", "eval", "target", "ret", "fresh"):
        assert actual[k] == expected[k]


def test_resume_archive_rollback(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(launch, "OUT", out)
    monkeypatch.setattr(launch, "OPS", tmp_path)
    cells = dict.fromkeys(verify.CELLS[:11])

    def load(*args, **kwargs):
        return cells.copy()

    monkeypatch.setattr(launch, "read_cells", load)
    for cell in cells:
        (out / ("COMMITTED_" + cell + ".json")).write_text(json.dumps({"key": cell}))
        (out / (cell + ".json")).write_text("{}")
    assert launch.resume_archive(None) == 9


def test_rate_precision_and_caps():
    assert launch.rate_lower_bound(0.20, 300) < 2.35
    assert launch.rate_lower_bound(0.21, 300) > 2.35
    assert launch.rate_lower_bound(0.50, 299) == 0
    for prior, used in ((0, 0), (1, 1200), (4.95, 8700)):
        seconds = launch.allowance(prior, used, 2.35)
        assert prior + (seconds + 300) * 2.35 / 3600 <= 5.50
        assert used + seconds <= 14400


def test_cross_seed_veto():
    donors = dict.fromkeys(("7211_E", "7211_Q", "7212_J"))
    with pytest.raises(ValueError, match="cross-seed"):
        study.swap(None, None, {}, {}, donors, donors, "7212")


def test_sealed_modules():
    import tarfile

    with tarfile.open(data.OPS / "sympy") as ar:
        assert (
            data.digest(ar.extractfile("sympy-sympy-1.13.3/LICENSE").read())
            == data.SYMPY_LICENSE
        )
        modules = {data.sha(name) for name, *_ in data.functions(ar, "sympy")}
    parts = data.load()
    old, _, _, excluded = data.priors()
    assert old == {k: parts[k] for k in old}
    groups = [
        r["group"] for k in ("dev", "target") for r in parts[k] if r["source"] == "code"
    ]
    assert len(groups) == 192 and groups == sorted(set(groups), key=data.order)
    assert set(groups) <= modules - excluded


def test_volatile_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("S74_EPHEMERAL", "1")
    monkeypatch.setattr(study, "snapshot", Mock(side_effect=AssertionError))
    cfg = verify.config(True)
    parts = data.synthetic(True)
    cache = {"ret": {}, "fresh": {}}
    study.execute("base", cfg, parts, cache, {}, {}, tmp_path)
    result = study.execute("7211_B_0", cfg, parts, cache, {}, {}, tmp_path)
    assert len(result["trace"]) == cfg["steps"]
