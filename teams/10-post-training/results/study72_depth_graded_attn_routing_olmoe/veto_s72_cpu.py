"""Study 72 CPU admission checks. Only admission needs the prior study and raw audit."""

import errno
import importlib.util
import inspect
import math
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import data_s72 as data
import muon_s72 as mu
import study_s72 as study
import verify_s72 as verify
from data_s72 import require, sha


def split_veto():
    parts = data.load(audit=True)
    for seed in verify.SEEDS:
        order = [r["id"] for rows in study.batches(parts, seed) for r in rows]
        require(
            sha(order) == verify.config(False)["train_order"][str(seed)], "train order"
        )
    return {
        "fresh": 1024,
        "prior": 1024,
        "mbpp": 974,
        "math500": 500,
        "overlap": 0,
        "licenses": data.LICENSES,
        "retention_only": list(data.SOURCES[2:]),
    }


def schedule_veto():
    q = math.sqrt((0.5**2 + 0.88**2) / 2)
    expected = {
        "B0": (1.0, 1.0),
        "P": (0.69, 0.69),
        "E": (0.5, 0.88),
        "J": (0.88, 0.5),
        "D": (0.5, 0.5),
        "Q": (q, q),
    }
    for depth in (2, 4, 16):
        counts = np.tile([9, 2, 0, 1], (depth, 1))
        for arm, pair in expected.items():
            scale = mu.Scaling(arm, depth, 4)
            scale.after_write(np.tile([1, 9, 0, 2], (depth, 1)))
            before = scale.ema.copy()
            attn, weights = scale.factors(counts)
            require(np.array_equal(attn, np.repeat(pair, depth // 2)), "layer split")
            require(
                np.array_equal(before, scale.ema) and (weights[:, 2] == 1).all(), "idle"
            )
            require(
                np.allclose(weights[:, [0, 1, 3]].mean(1), 1, rtol=0, atol=1e-12),
                "active mean",
            )
            require(bool((weights == 1).all()) == (arm == "B0"), "routed scaling")
            if arm in ("E", "J", "Q"):
                require(abs(np.sqrt((attn**2).mean()) - q) < 1e-12, "RMS")
    require(tuple(expected) == verify.ARMS == mu.ARMS, "arm order")
    return q


def replay_veto():
    spec = importlib.util.spec_from_file_location(
        "prior_muon", data.PRIOR.parent / "muon_s70.py"
    )
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    for seed in verify.SEEDS:
        keys = [mu.philox_key_u32_s60(seed, j) for j in range(3136)]
        require(
            len(set(keys)) == 3136
            and keys == [prior.philox_key_u32_s60(seed, j) for j in range(3136)],
            "Philox keys",
        )
        for arm in ("B0", "P"):
            a, b = study.tiny_base(), study.tiny_base()
            left, right = mu.Muon(a, arm, seed), prior.Muon(b, arm, seed)
            require(torch.equal(left.keys, right.keys), "key pairing")
            for step in range(3):
                counts = np.array([[6, 1, 0, 1], [1, 3, 4, 0]])
                counts = np.roll(counts, step, axis=1)
                for (p, layer, ids, expert), (other, *_) in zip(
                    left.blocks, right.blocks, strict=True
                ):
                    grad = torch.randn_like(p)
                    if expert is not None:
                        mu.view(grad, len(ids))[counts[layer, expert] == 0] = 0
                    p.grad = grad
                    other.grad = grad.clone()
                x, y = left.step(counts), right.step(counts)
                require(
                    all(
                        x[k] == y[k]
                        for k in ("attention", "routed", "realized", "norm")
                    ),
                    "update energy",
                )
                require(
                    all(
                        torch.equal(u, v)
                        for u, v in zip(a.parameters(), b.parameters(), strict=True)
                    ),
                    "replay",
                )
                require(
                    all(
                        torch.equal(u, v) and u.dtype == torch.bfloat16
                        for u, v in zip(left.momentum, right.momentum, strict=True)
                    ),
                    "momentum",
                )
                require(np.array_equal(left.scale.ema, right.scale.ema), "load state")
                require(
                    all(
                        t.dtype != torch.float32
                        for t in (*a.parameters(), *left.momentum, left.keys)
                    ),
                    "master copy",
                )
    return {"q": schedule_veto(), "replayed": ["B0", "P"], "paired_keys_per_seed": 3136}


@torch.no_grad()
def cascade_veto():
    """Four frozen gates. Experts 1 and 2 push the residual in opposite directions."""
    m = study.tiny_base(layers=4, hidden=32, normalize=True).float()
    traffic = mu.Traffic(m)
    traffic.capture = True
    for i, layer in enumerate(m.model.layers):
        w = layer.mlp.gate.weight
        w.zero_()
        w[:, 0] = torch.tensor([3.0, 1.0, 1.0, -3.0])
        w[1, 1 if i < 2 else 2] = 1
        w[2, 1 if i < 2 else 2] = -1
    values = torch.tensor([0.0, 1.0, -1.0, 0.0])

    def run(margin):
        h = torch.zeros(1, 32)
        h[0, :2] = torch.tensor([1.0, margin])
        gates = []
        for i, layer in enumerate(m.model.layers):
            logits, weights, ids = layer.mlp.gate(h)
            target = logits.softmax(-1).gather(1, ids)
            target /= target.sum(-1, keepdim=True)
            require(torch.equal(weights, target), "live gate")
            gates.append(weights)
            h[0, 2] += (values[ids] * weights).sum()
        return (
            torch.stack([traffic.routes[i] for i in range(4)]),
            torch.stack(gates),
            torch.stack([h[0, 2], -h[0, 2]]),
        )

    ids, weights, base = run(0.05)
    free_ids, _, free = run(-0.05)
    with study.clamp(m, ids[:2]):
        same, _, null = run(0.05)
        fixed_ids, live, fixed = run(-0.05)
    require(torch.equal(same, ids) and torch.equal(base, null), "null")
    require(
        (ids[:, :, 1] == 1).all() and (free_ids[:, :, 1] == 2).all(),
        "rank swap propagation",
    )
    require(
        torch.equal(fixed_ids, ids) and not torch.equal(live[:2], weights[:2]),
        "cascade blocked with live gates",
    )
    k_free, k_fixed, k_null = [float(study.kl(base, v)) for v in (free, fixed, null)]
    require(k_free > k_fixed >= 0 and abs(k_null) <= 1e-6, "cascade KL")
    return {
        "free_kl": k_free,
        "clamped_kl": k_fixed,
        "null_kl": k_null,
        "early_overlap": [1.0, 1.0],
        "late_free_overlap": [0.5, 0.5],
    }


@torch.no_grad()
def real_veto():
    import transformers
    from transformers.models.olmoe.modeling_olmoe import OlmoeSparseMoeBlock

    require(transformers.__version__ == "5.22.1", "transformers pin")
    require(
        list(inspect.signature(OlmoeSparseMoeBlock.forward).parameters)
        == ["self", "hidden_states"],
        "sparse interface",
    )
    rows = data.synthetic()["ret"][:8]
    for normalize in (False, True):
        m = study.tiny_base(layers=4, hidden=32, normalize=normalize)
        t = mu.Traffic(m)
        lp, _, ids, prefix = study.logs(m, t, rows)
        fixed, _, again, _ = study.logs(m, t, rows, ids[:2])
        require(
            torch.equal(lp, fixed)
            and torch.equal(ids, again)
            and study.kl(lp, fixed).abs().max() <= 1e-6,
            "null KL",
        )
        m.model.layers[0].mlp.gate.weight.neg_()
        free, _, new, _ = study.logs(m, t, rows)
        clamped, _, actual, _ = study.logs(m, t, rows, ids[:2])
        overlap = study.per_prompt_overlap(actual, ids, prefix)
        require(
            (overlap[:2] == 1).all()
            and not torch.equal(ids[0], new[0])
            and not torch.equal(free, clamped),
            "real clamp",
        )
        require(torch.equal(study.logs(m, t, rows)[2], new), "hook leak")
    return {
        "version": transformers.__version__,
        "normalization": [False, True],
        "bit_exact_null": True,
    }


def fixture():
    """Full-size synthetic positive controls, explicitly ineligible for promotion."""
    cfg = verify.config(False, True)
    frozen = sha("fixture")
    cells = {}
    for cell in verify.CELLS:
        seed, _, arm = cell.partition("_")
        is_base = not arm
        loss = {
            "": 1.1,
            "B0": 1.05,
            "P": 1.01,
            "E": 1.0,
            "J": 1.02,
            "D": 1.03,
            "Q": 1.04,
        }[arm]
        drift = {
            "": 0.0,
            "B0": 0.12,
            "P": 0.11,
            "E": 0.09,
            "J": 0.14,
            "D": 0.13,
            "Q": 0.1,
        }[arm]
        x = {
            "cell": cell,
            "order_sha256": sha([] if is_base else seed),
            "frozen": [frozen, frozen],
            "train_s": 0.0 if is_base else 100.0,
            "wall_s": 120.0,
            "eval_s": 10.0,
            "peak_bytes": 200,
            "L_math": [loss] * 128,
            "L_code": [loss] * 128,
            "trace": [],
        }
        for mode in ("free", "clamped"):
            k = drift if mode == "free" else min(0.08, drift)
            for src in data.SOURCES[2:]:
                x["K_" + src + "_" + mode] = [k] * 128
            x["general_nll_" + mode] = [1.0] * 256
            x["overlap_" + mode] = [1.0 if mode == "clamped" else 1 - k] * 8 + [
                1 - k
            ] * 8
            x["late_churn_" + mode] = [k] * 256
        if is_base:
            x.update(
                groups=data.groups(data.synthetic()),
                split_hashes=cfg["ids"],
                probe={
                    "sr": True,
                    "grouped": True,
                    "covered": 3136,
                    "peak_bytes": 200,
                    "limit_bytes": 300,
                    "frozen": frozen,
                },
            )
        else:
            for j in range(1, 65):
                x["trace"].append(
                    {
                        "attention": 1.0,
                        "routed": 3.0,
                        "norm": 2.0,
                        "attention_total": j,
                        "routed_total": 3 * j,
                        "realized": 2.0,
                        "clip": 0.0,
                        "clipped_mass": 0.0,
                        "cv": 0.0,
                        "weighted_excess": 0.0,
                    }
                )
        cells[cell] = x
    return cfg, cells


def recovery(root):
    cfg, cells = fixture()

    def crash(phase):
        if phase == point:
            raise InterruptedError(phase)

    # Every boundary is exercised for every ordinal, including both sides of rename.
    for point in (
        "before_payload",
        "after_payload",
        "after_payload_sync",
        "before_manifest",
        "before",
        "published",
        "synced",
        "after",
    ):
        folder = root / point
        folder.mkdir()
        with patch.object(
            study.os, "link", side_effect=OSError(errno.EOPNOTSUPP, "mount")
        ):
            for i, x in enumerate(cells.values()):
                try:
                    study.publish(folder, cfg, x, crash)
                except InterruptedError as exc:
                    require(str(exc) == point, "fault phase")
                else:
                    raise AssertionError("fault not reached")
                resumed = verify.read_cells(folder, cfg, partial=True)
                committed = point in ("published", "synced", "after")
                require(len(resumed) == i + int(committed), "torn resume")
                if not committed:
                    study.publish(folder, cfg, x)
            require(verify.read_cells(folder, cfg) == cells, "recovery mismatch")
    return 8 * len(cells)


def rounding_veto():
    words = torch.arange(65536, dtype=torch.int32)
    for high in (0x3F80, -16512):
        for low in (0, 1, 32768, 65535):
            raw = torch.full_like(words, (high << 16) + low)
            result = mu.sr_bf16_from_u16_s60(raw.view(torch.float32), words)
            expected = torch.full_like(words, high)
            expected[:low] += 1
            require(torch.equal(result.view(torch.int16), expected.short()), "rounding")
    study.parity(torch.device("cpu"))
    with tempfile.TemporaryDirectory(dir=data.OPS) as tmp:
        faults = recovery(Path(tmp))
    return {"words": 65536, "faults": faults, "cells": 13}


def main():
    torch.set_num_threads(1)
    report = {
        "paid_ready": False,
        "passed": 0,
        "code_sha256": verify.config(False)["code_sha256"],
    }
    dest = data.HERE / "cpu_veto_report.json"
    dest.write_bytes(data.encode(report))
    for check in (split_veto, replay_veto, cascade_veto, rounding_veto, real_veto):
        report[check.__name__] = check()
        report["passed"] += 1
        print(check.__name__, report[check.__name__], flush=True)
    report["paid_ready"] = report["passed"] == 5
    dest.write_bytes(data.encode(report))
    print("STUDY72_CPU_VETO_PASS 5/5 paid_ready=True")


if __name__ == "__main__":
    main()
