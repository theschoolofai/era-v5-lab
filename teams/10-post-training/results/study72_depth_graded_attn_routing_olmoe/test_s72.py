"""Public offline tests. No local dataset, prior study or checkpoint required."""

import json
import re

import numpy as np
import pytest
import torch

import data_s72 as data
import muon_s72 as mu
import study_s72 as study
import verify_s72 as verify
import veto_s72_cpu as veto


@pytest.fixture(scope="module", autouse=True)
def cpu():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_hygiene():
    terms = [
        "nvi" + "dia",
        "ge" + "force",
        "rt" + "x",
        "in" + "tel",
        "a" + "md",
        "ry" + "zen",
        "ap" + "ple",
        "a" + "100",
        "h" + "100",
        "h" + "200",
        "l" + "40s",
        "l" + "4",
        "v" + "100",
        "b" + "200",
        "light" + "ning",
        "mo" + "dal",
        "col" + "ab",
        "a" + "ws",
        "az" + "ure",
        "g" + "cp",
        "run" + "pod",
        "go" + "ogle",
        "lam" + "bda",
        "ad" + "amw",
    ]
    banned = re.compile(
        r"\b(?:"
        + "|".join(terms)
        + r")\b|\d+(?:\.\d+)?\s*[gmt]i?b\b|(?<![\w*/.-])/(?:Users|home|tmp|mnt|private|var)/|[A-Z]:\\",
        re.IGNORECASE,
    )
    assert len(verify.SOURCES) == 6
    for name in verify.SOURCES:
        raw = (data.HERE / (name + ".py")).read_bytes()
        assert raw.isascii()
        assert not banned.search(raw.decode()), name


def test_firewall():
    index = data.Index()
    index.add(data.fingerprints("one two three four five six seven eight nine ten"))
    assert index.collision(
        data.fingerprints("ONE, two three four five six seven eight nine ten")
    )
    assert index.collision(
        data.fingerprints("one two three four five six seven eight nine ten plus")
    )
    index.add(data.fingerprints("def x():", "return my_func( 123 )", True))
    assert index.collision(
        data.fingerprints("def y():", "return my_func(123) # comment", True)
    )
    assert not index.collision(data.fingerprints("unrelated question"))
    assert data.LICENSES == dict(
        zip(data.SOURCES, ["MIT", "BSD-3-Clause", "Apache-2.0", "CC-BY"], strict=True)
    )
    assert all(
        verify.hexadecimal(v)
        for v in [
            *verify.config(False)["ids"],
            data.GROUP_SHA256,
            data.BUNDLE_META_SHA256,
            data.PRIOR_META,
        ]
    )


def test_batches_and_retention():
    parts = data.synthetic()
    assert all(len(set(g)) == 128 for g in data.groups(parts))
    seeds = []
    for seed in verify.SEEDS:
        rows = list(study.batches(parts, seed))
        assert len(rows) == 64
        assert all(
            [r["source"] for r in batch] == ["math"] * 4 + ["code"] * 4
            for batch in rows
        )
        ids = [r["id"] for batch in rows for r in batch]
        assert len(set(ids)) == 512 and set(ids) == {r["id"] for r in parts["train"]}
        seeds.append(ids)
    assert seeds[0] != seeds[1]
    _, _, prefix, mask = study.batch(parts["ret"], "cpu")
    assert (mask.sum(1) == 8).all() and not (mask & ~prefix).any()


def test_depth_and_prior_only():
    assert veto.schedule_veto() == mu.Q
    with pytest.raises(ValueError):
        mu.Scaling("E", 3, 4)
    x = mu.Scaling("E", 4, 4)
    hits = np.tile([100, 1, 2, 3], (4, 1))
    assert (x.factors(hits)[1] == 1).all()
    x.after_write(hits)
    assert np.array_equal(x.factors(hits)[1], x.factors(hits[:, ::-1])[1])


def test_step_precision_and_pairing():
    m = study.tiny_base()
    t = mu.Traffic(m)
    opt = mu.Muon(m, "E", 7211)
    frozen = mu.frozen(m)
    counts, weights = study.backward(m, t, next(study.batches(data.synthetic(), 7211)))
    rec = opt.step(counts, weights)
    assert all(x.dtype == torch.bfloat16 for x in (*m.parameters(), *opt.momentum))
    assert opt.keys.tolist() == [
        list(mu.philox_key_u32_s60(7211, i)) for i in range(32)
    ]
    assert mu.frozen(m) == frozen and rec["attention"] == rec["attention_total"] > 0
    assert rec["routed"] == rec["routed_total"] > 0
    study.parity(torch.device("cpu"))
    with pytest.raises(FloatingPointError):
        mu.sr_bf16_from_u16_s60(torch.tensor([float("inf")]), torch.tensor([0]))


def test_real_and_cascade():
    assert veto.real_veto()["bit_exact_null"]
    result = veto.cascade_veto()
    assert result["free_kl"] > result["clamped_kl"]
    assert result["null_kl"] == 0


def test_clamp_guard_and_exception_cleanup():
    m = study.tiny_base()
    gate = m.model.layers[0].mlp.gate
    before = len(gate._forward_hooks)
    ids = torch.tensor([[[0, 1]]])
    with pytest.raises(ValueError, match="inference only"), study.clamp(m, ids):
        gate(torch.ones(1, 16, dtype=torch.bfloat16))
    assert len(gate._forward_hooks) == before
    with pytest.raises(ValueError, match="early depth"), study.clamp(m, ids[:0]):
        pass


def test_crash_recovery(tmp_path):
    assert veto.recovery(tmp_path) == 104


def test_manifest_and_hash_checks(tmp_path):
    cfg, cells = veto.fixture()
    study.publish(tmp_path, cfg, cells["base"])
    with pytest.raises(ValueError, match="manifest set"):
        verify.read_cells(tmp_path, cfg)
    manifest = tmp_path / "COMMITTED_base.json"
    original = json.loads(manifest.read_bytes())
    for field in ("code_sha256", "data_sha256", "config_sha256"):
        bad = original.copy()
        del bad["checksum"]
        bad[field] = "0" * 64
        bad["checksum"] = data.sha(bad)
        manifest.write_bytes(data.encode(bad))
        with pytest.raises(ValueError, match="manifest identity"):
            verify.read_cells(tmp_path, cfg, partial=True)
    manifest.write_bytes(data.encode(original))
    (tmp_path / (original["key"] + ".json")).write_bytes(b"{}")
    with pytest.raises(ValueError, match="payload"):
        verify.read_cells(tmp_path, cfg, partial=True)


@pytest.mark.parametrize(
    ("key", "index", "value"),
    [
        ("overlap_clamped", 7, 0.99),
        ("late_churn_free", 0, 0.91),
        ("K_winogrande_clamped", 0, float("nan")),
        ("frozen", 1, "0" * 64),
        ("trace", 63, None),
    ],
)
def test_reject_tamper(key, index, value):
    cfg, cells = veto.fixture()
    x = cells["7212_E"][key]
    if key == "trace":
        x[index]["attention_total"] += 0.1
    else:
        x[index] = value
    with pytest.raises(ValueError):
        verify.validate(cells, cfg)


def test_bootstrap_and_gates(tmp_path):
    cfg, cells = veto.fixture()
    for x in cells.values():
        study.publish(tmp_path, cfg, x)
    result = verify.verify(tmp_path)
    assert (
        result["cells"] == 13
        and result["seed"] == 7299
        and result["bootstrap"] == 20000
    )
    assert (
        result["promotion_gates"]
        and result["mechanism_gates"]
        and result["equal_energy_ok"]
    )
    assert not result["promote"] and not result["mechanism_supported"]
    assert result["contrasts"]["E-B0"]["upper_L"] == pytest.approx(-0.05)
    assert result["J-E"]["K_free_minus_clamped"]["lower"] == pytest.approx(0.05)
    assert verify.analyze(cells)["promote"]
    cells["7212_E"]["trace"][-1]["attention_total"] = 65
    cells["7212_E"]["train_s"] = 111.0
    for key in verify.CLAMPED:
        cells["7211_J"][key] = [0.2] * 128
    failed = verify.analyze(cells)
    assert not any(
        failed[k] for k in ("promote", "equal_energy_ok", "mechanism_supported")
    )


def test_dominance_and_single_seed_veto():
    _, cells = veto.fixture()
    for seed in verify.SEEDS:
        for key in verify.FIELDS:
            cells[f"{seed}_D"][key] = [0.01] * 128
    x = verify.analyze(cells)
    assert not x["promote"] and x["dominated_by"] == ["D"] and x["mechanism_supported"]
    cells["7212_E"]["L_code"] = [1.011] * 128
    assert not verify.analyze(cells)["both_seeds"]


def test_paired_bounds():
    _, cells = veto.fixture()
    # Positive pooled churn but too uncertain for the simultaneous lower bound.
    for seed in verify.SEEDS:
        cells[f"{seed}_J"]["late_churn_free"] = [0.95] * 25 + [0.0] * 231
    result = verify.analyze(cells)
    churn = result["J-E"]["late_churn"]
    assert (
        min(churn["seeds"]) > 0
        and churn["lower"] < 0
        and not result["mechanism_supported"]
    )


def test_budget(monkeypatch):
    def now():
        return 1000.0

    monkeypatch.setattr(study.time, "time", now)
    for key, value in {
        "START": 900,
        "DEADLINE": 5200,
        "RATE": 2.35,
        "PRIOR": 0,
        "FORECAST": 2.55,
    }.items():
        monkeypatch.setenv("S72_" + key, str(value))
    study.budget({"7211_B0": {"wall_s": 250}})
    with pytest.raises(ValueError, match="reforecast"):
        study.budget({"7211_B0": {"wall_s": 350}})


def test_empirical_family_bounds():
    # Independent direct resampling reference. Keep row pairing across all
    # arms, both seeds and all three retention contrasts.
    _, cells = veto.fixture()
    rng = np.random.default_rng(104)
    for seed in verify.SEEDS:
        for arm in ("E", "B0", "J"):
            row = cells[f"{seed}_{arm}"]
            for key in verify.FIELDS + verify.CLAMPED:
                row[key] = (np.array(row[key]) + rng.uniform(0, 0.1, 128)).tolist()
    result = verify.analyze(cells)
    rng = np.random.Generator(np.random.PCG64(7299))
    draws = []
    for i, groups in enumerate(cells["base"]["groups"]):
        key = verify.FIELDS[i]
        all_seeds = []
        for seed in verify.SEEDS:
            e = cells[f"{seed}_E"]
            b = cells[f"{seed}_B0"]
            j = cells[f"{seed}_J"]
            if i < 2:
                all_seeds.append(np.subtract(e[key], b[key]))
            else:
                fixed = verify.CLAMPED[i - 2]
                all_seeds.append(
                    np.subtract(j[key], e[key]) - np.subtract(j[fixed], e[fixed])
                )
        ordered = np.mean(all_seeds, axis=0)[np.argsort(groups)]
        draws.append(rng.choice(ordered, (20000, 128)).mean(1))
    assert result["contrasts"]["E-B0"]["upper_L"] == pytest.approx(
        np.percentile((draws[0] + draws[1]) / 2, 98.75)
    )
    assert result["J-E"]["K_free_minus_clamped"]["lower"] == pytest.approx(
        np.percentile((draws[2] + draws[3]) / 2, 5 / 3)
    )
