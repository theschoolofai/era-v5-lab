"""Offline Study 68 contract tests. Synthetic artifacts stay in a temporary study subdirectory."""

import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import data_s68 as data
import load_muon_s68 as mu
import numpy as np
import pytest
import study_s68 as study
import torch
import verify_s68 as verify
import veto_s68_cpu as veto

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module", autouse=True)
def small_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize(
    "gate", [veto.masks, veto.scaling, veto.parity, veto.loss_parity]
)
def test_fixtures(gate):
    assert gate()


def test_cr_and_idle():
    assert veto.optimizer() <= 1e-5


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_norm_veto(bad):
    for a, b in ((1, bad), (bad, 1)):
        with pytest.raises(ValueError):
            mu.match_gain(a, b)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_sr_nonfinite(bad):
    with pytest.raises(FloatingPointError):
        mu.sr_bf16_from_u16_s60(torch.tensor([bad]), torch.tensor([0]))


def test_unknown_or_partial_groups():
    p = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16))
    for name in ("router.weight", mu.NAMES[0]):
        with pytest.raises(ValueError):
            mu.Study68MuonOptimizer([(name, p)], arm="PR", seed=6811)


def test_idle_after_active():
    p = torch.nn.Parameter(torch.ones(8, 16, dtype=torch.bfloat16))
    opt = mu.Study68MuonOptimizer([(mu.NAMES[4], p)], arm="BR", seed=6811, tiny=True)
    hit = np.ones((8, 16), dtype=int)
    p.grad = torch.ones_like(p)
    opt.step(hit, hit, 8, 8, 8)
    state = opt.m_bufs[0].clone()
    before = p.detach().float()
    p.grad = None
    rec = opt.step(hit * 0, hit * 0, 0, 0, 0)
    words = veto.reference_words(6811, 4, 2, p.numel())
    assert torch.equal(p, mu.sr_bf16_from_u16_s60(before * 0.9999, words))
    assert (
        rec["ns_calls"] == 1
        and rec["rng_draws"] == 256
        and torch.equal(state, opt.m_bufs[0])
    )


def test_schedule():
    c = list(range(1, 129))
    q = data.replay_quotas(c)
    assert sum(q) == round(157 * sum(c) / 843) and q[97:] == [0] * 31
    for i in range(1, 98):
        assert sum(q[:i]) == round(sum(q) * sum(c[:i]) / sum(c[:97]))
    with pytest.raises(ValueError):
        data.replay_quotas(c[:-1])


def test_bos_eos_and_shards():
    rows = [[data.BOS, 3, data.EOS] + [6] * 253 for _ in range(980)]
    data.validate_draws(rows)
    for i, s in enumerate(data.SEEDS):
        a, b = data.slice_shard(rows, s, [3, 1])
        assert [r.h_int for r in a + b] == [245 * i + j for j in range(3)]
        assert a[0].input_ids == (data.BOS, 3, data.EOS) and a[1].input_ids == (
            data.BOS,
            3,
        )
        assert a[0].loss_mask == (0, 1, 1)
    with pytest.raises(ValueError, match="exhausted"):
        data.slice_shard(rows, 6811, [491])
    for idx, value in [(0, data.EOS), (1, data.MARKERS[-1]), (255, data.VOCAB)]:
        old = rows[0][idx]
        rows[0][idx] = value
        with pytest.raises(ValueError):
            data.validate_draws(rows)
        rows[0][idx] = old


def test_generator_masks_before_multinomial(monkeypatch):
    import sys

    def forward(lm, cur, caches, step, pos, valid):
        assert cur.shape == (2, 1) and (cur == (data.BOS if step == 0 else 9)).all()
        return torch.zeros(2, 1, 4)

    def head(h):
        out = torch.full((2, data.VOCAB), -1000.0)
        out[:, data.MARKERS] = 1000.0
        out[:, 9] = 2.0
        return out

    monkeypatch.setitem(
        sys.modules,
        "g5_decode",
        SimpleNamespace(check_supported=lambda m: None, forward_rows=forward),
    )
    model = SimpleNamespace(blocks=[1], eval=lambda: None, head=head)
    assert data.draw_rows(model, "cpu", 2, 4) == [[data.BOS, 9, 9, 9]] * 2


def test_exact_order():
    assert len(set(study.ORDER)) == 24
    for sd in data.SEEDS:
        order = study.arm_order(sd)
        assert set(order) == set(mu.ARMS) and order.index("PR") < order.index("CR")


def test_full_vocab_endpoints():
    class LM:
        def head(self, h):
            return h

        def hidden(self, x, valid):
            return torch.nn.functional.one_hot(x, 8).float()

    row = data.SftRow("x", "math", 0, (2, 3, 4), (0, 1, 1), 1, 3, 2)
    rows = {"drift": [row], "test_by_src": {"code": [row], "math": [row]}}
    from unittest.mock import patch

    with patch.object(
        data,
        "routed_hidden",
        lambda lm, b: (lm.hidden(b[0], b[2]), np.zeros((1, 8, 16), int)),
    ):
        base, saved = study.evaluate(LM(), rows, torch.device("cpu"))
        again, _ = study.evaluate(LM(), rows, torch.device("cpu"), saved)
        assert base["metrics"] == again["metrics"] and base["metrics"]["K"] == 0
        saved[0][:, 7] += 1
        shifted, _ = study.evaluate(LM(), rows, torch.device("cpu"), saved)
        assert shifted["metrics"]["K"] > 0


def evals_and_times():
    values = {
        "base": (3.0, 0.0),
        "B0": (2.2, 0.12),
        "P0": (2.18, 0.11),
        "BR": (2.1, 0.1),
        "PR": (2.0, 0.08),
        "PT": (2.01, 0.082),
        "CR": (2.02, 0.083),
    }
    evals, fits = {}, {}
    for k in ["base"] + study.ORDER:
        arm = k.split("_")[-1]
        l, kl = values[arm]
        if k != "base":
            fits[k] = {"fit_seconds": 1.0}
            l += (int(k[:4]) - 6811) * 0.0001 * (1 + mu.ARMS.index(arm))
        totals = dict(
            data.SUPPORT, code=l * 2499, math=l * 697, D=3 * 62123, K=kl * 62123
        )
        evals[k] = {
            "key": k,
            "step": 0 if k == "base" else 128,
            "metrics": study.endpoints(totals),
            "totals": totals,
            "passages": 256,
            "eval_seconds": 1.0,
            "indic_counts": [[62123] * 2 + [0] * 14] * 8,
        }
    return evals, fits


@pytest.mark.parametrize(
    "arm,metric,value,gate",
    [
        ("BR", "K", 0.0801, "PR-BR"),
        ("CR", "math", 1.99, "PR-CR"),
        ("BR", "D", 2.98, "PR-BR"),
        ("CR", "code", 2.0001, "PR-CR"),
        ("P0", "K", 0.13, "P0-B0"),
        ("P0", "K", 0.07, "PR-P0"),
        ("PT", "K", 0.079, "PR-PT"),
        ("PR", "time", 1.101, "time"),
    ],
)
def test_conjunction(arm, metric, value, gate):
    evals, fits = evals_and_times()
    for sd in data.SEEDS:
        k = f"{sd}_{arm}"
        if metric == "time":
            fits[k]["fit_seconds"] = value
        else:
            ev = evals[k]
            ev["totals"][metric] = value * data.SUPPORT[metric + "_tokens"]
            ev["metrics"] = study.endpoints(ev["totals"])
    report = study.analyze(evals, fits, True)
    verify.check_analysis(evals, fits, report)
    assert not report["gates"][gate] and not report["promote"]


def test_one_seed_and_synergy():
    evals, fits = evals_and_times()
    ev = evals["6811_BR"]
    ev["totals"]["K"] = 0.079 * 62123
    ev["metrics"] = study.endpoints(ev["totals"])
    report = study.analyze(evals, fits, True)
    assert not report["promote"] and not report["synergy"]
    verify.check_analysis(evals, fits, report)
    report["contrasts"]["PR-PT"]["K"]["draws"][7] += 0.01
    with pytest.raises(ValueError, match="paired draws"):
        verify.check_analysis(evals, fits, report)


def synthetic(out, monkeypatch):
    schedules = {}
    for s in data.SEEDS:
        row = data.SftRow(str(s), "code", 0, tuple(range(9)), (0,) + (1,) * 8, 1, 9, 8)
        schedules[s] = [[row] * 4] * 128
    seals = {
        str(s): data.digest([data.chat_record(batch) for batch in schedule])
        for s, schedule in schedules.items()
    }
    monkeypatch.setattr(data, "EXPECTED_SCHEDULES", seals)
    draws = [[data.BOS, i + 100] + [8] * 254 for i in range(980)]
    manifest, _ = data.plan_replay(schedules, draws)
    write = study.atomic_write_json
    path = out / "replay_manifest.json"
    write(path, manifest)
    evals, fits = evals_and_times()
    for k, ev in evals.items():
        write(out / f"eval_{k}.json", ev)
    for k in study.ORDER:
        sd, arm = k.split("_")
        shard = manifest["shards"][sd]
        scale = mu.Scaling(arm)
        live = np.full((8, 16), 4)
        steps = []
        for i, r in enumerate(shard["quotas"]):
            rep = [[r, r] + [0] * 14] * 8
            on = arm not in ("B0", "P0")
            a = scale.factors(live)[1]
            scale.after_write(live, np.array(rep))
            steps.append(
                {
                    "step": i + 1,
                    "chat_record": shard["chat"][i],
                    "replay_sha256": shard["prefixes"][i],
                    "C": 32,
                    "R": r,
                    "prefix": 32,
                    "chat_prefix": [[4] * 16] * 8,
                    "chat_labels": [[4] * 16] * 8,
                    "replay": rep,
                    "replay_only": [0] * 8,
                    "loss": (32 + on * r) / (32 + r),
                    "chat_ce": 32,
                    "replay_ce": r,
                    "seconds": 0.001,
                    "a": a.tolist(),
                    "active_bits": "ff" * 52,
                    "ns_calls": (i + 1) * 416,
                    "rng_draws": (i + 1) * int(mu.NUMEL.sum()),
                    "decay": 0.9999,
                    "proposed": 1.0,
                    "raw_norm": 2.0 if arm == "CR" else 1.0,
                    "g": 0.5 if arm == "CR" else 1.0,
                    "realized": 1.1,
                }
            )
        write(
            out / f"fit_{k}.json",
            dict(
                fits[k],
                seed=int(sd),
                arm=arm,
                schedule_sha256=seals[sd],
                completed_steps=128,
                frozen_before=mu.FROZEN,
                frozen_after=mu.FROZEN,
                telemetry=steps,
            ),
        )
    receipt = {
        "grad_none": [],
        "grad_all_zero": [],
        "frozen_grads": [],
        "grad_nonzero": sorted(mu.NAMES),
    }
    full = {
        "on": receipt,
        "off": receipt,
        "prefix": 8,
        "supervised": 8,
        "live": [[1] * 16] * 8,
        "explanations": {},
    }
    report = {
        "names_sha256": data.digest(mu.NAMES),
        "arms": dict.fromkeys(mu.ARMS, full),
        "all_active": full,
    }
    summary = {
        "study": 68,
        "status": "complete",
        "sr_parity": True,
        "wall_seconds": 100.0,
        "n_fits": 24,
        "n_evals": 25,
        "n_trainable_matrices": 416,
        "fit_order": study.ORDER,
        "code_sha256": study.code_hashes(),
        "inputs": data.EXPECTED_INPUTS,
        "manifest_sha256": data.EXPECTED_MANIFEST,
        "ckpt_sha256": data.EXPECTED_CKPT_SHA256,
        "schedule_sha256": seals,
        "frozen_sha256": mu.FROZEN,
        "rule6_grad_coverage": report,
        "replay_manifest_sha256": data.sha256_file(path),
        "analysis": study.analyze(evals, fits, True),
    }
    write(out / "run_summary.json", summary)
    study.write_sha256sums(out)
    return summary


def test_verify_complete_and_tampering(monkeypatch):

    with tempfile.TemporaryDirectory(dir=HERE) as name:
        out = Path(name)
        summary = synthetic(out, monkeypatch)
        receipt = verify.verify_out_dir(out)
        assert receipt == {
            "status": "STUDY68_VERIFY_PASS",
            "fits": 24,
            "evals": 25,
            "resamples": 256,
            "promote": True,
            "synergy": True,
        }
        summary["code_sha256"]["study_s68.py"] = "bad"
        study.atomic_write_json(out / "run_summary.json", summary)
        study.write_sha256sums(out)
        with pytest.raises(ValueError, match="code_sha256"):
            verify.verify_out_dir(out)
        summary["code_sha256"] = study.code_hashes()
        path = out / "replay_manifest.json"
        obj = json.loads(path.read_text())
        obj["rows"][0][1] = data.MARKERS[0]
        obj["sha256"] = data.digest(obj["rows"])
        study.atomic_write_json(path, obj)
        summary["replay_manifest_sha256"] = data.sha256_file(path)
        study.atomic_write_json(out / "run_summary.json", summary)
        study.write_sha256sums(out)
        with pytest.raises(ValueError, match="draw integrity"):
            verify.verify_out_dir(out)
        (out / "eval_base.json").unlink()
        with pytest.raises(ValueError, match="inventory"):
            verify.verify_out_dir(out)


def test_hygiene():
    # Build denylist at runtime so the test file also passes the scan.
    tokens = [
        "nvi" + "dia",
        "ge" + "force",
        "ra" + "deon",
        "in" + "tel",
        "ap" + "ple",
        "sil" + "icon",
        "light" + "ning",
        "co" + "lab",
        "run" + "pod",
        "goog" + "le",
        "ama" + "zon",
        "az" + "ure",
        "v" + "ram",
        "/Use" + "rs/",
        "/ho" + "me/",
        "/tm" + "p/",
        "/wo" + "rkspace/",
        "/con" + "tent/",
    ]
    for f in (*study.RUNNERS, "veto_s68_cpu.py", "test_s68.py"):
        text = (HERE / f).read_text().lower()
        assert not any(x in text for x in tokens + [chr(8211), chr(8212)])
        assert not re.search(
            r"\b(?:[ahl]100|[lt]4|[ah]10g?|[ah]800|rt"
            + "x|a"
            + "md|aw"
            + "s|gc"
            + "p)\b",
            text,
        )


def test_two_graph_training_step():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = [SimpleNamespace(moe=SimpleNamespace(topk=2))]
            self.weight = torch.nn.Parameter(torch.eye(8, dtype=torch.bfloat16))

        def hidden(self, x, valid):
            for _ in range(8):
                torch.nn.functional.one_hot(x, 16).float().topk(2)
            return torch.nn.functional.one_hot(x, 8).float() @ self.weight

        def head(self, x):
            return x

    chat = data.SftRow("c", "math", 1, (1, 2, 3, 4), (0, 0, 1, 1), 2, 4, 2)
    replay = data.SftRow("r", "replay", 0, (1, 4, 5), (0, 1, 1), 1, 3, 2)
    records = {}
    for arm in mu.ARMS:
        lm = Tiny()
        opt = mu.Study68MuonOptimizer(
            [(mu.NAMES[0], lm.weight)], arm=arm, seed=6811, tiny=True
        )
        target = records["PR"]["proposed"] if arm == "CR" else None
        t = records[arm] = study.train_step(
            lm, opt, [chat] * 4, [replay], torch.device("cpu"), target
        )
        assert (t["C"], t["R"], t["prefix"]) == (8, 2, 12)
        assert sum(t["chat_prefix"][-1]) == 24 and sum(t["chat_labels"][-1]) == 16
        assert t["loss"] == pytest.approx(
            (t["chat_ce"] + (arm in mu.REPLAY) * t["replay_ce"]) / 10
        )
    assert records["PR"]["proposed"] == pytest.approx(
        records["CR"]["proposed"], rel=1e-5
    )
    assert records["PR"]["proposed"] == pytest.approx(0.69 * records["BR"]["proposed"])
    assert records["P0"]["loss"] == records["B0"]["loss"] < records["PR"]["loss"]
