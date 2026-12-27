"""Offline CPU veto suite. Device startup is separate and cannot be certified here."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import data_s70 as data
import muon_s70 as mu
import study_s70 as study
import verify_s70 as verify
from data_s70 import encode, require, sha

REFERENCE = "bb027bff3b822afe929aa242eae3e16ef01f9ef5e4fcc42373ce629fbdc97ca3"


def check_data():
    p = data.load(audit=True)
    require(
        [len(p[k]) for k in ("train", "eval", "ret")] == [512, 256, 256], "split counts"
    )
    return {
        "licenses": data.LICENSES,
        "deny": [974, 500],
        "split": data.hashes(p),
        "cold": True,
        "offline": True,
        "overlap": 0,
    }


def replay():
    path = data.HERE.parent / "study68_prod_wd_replay_p_dr2" / "load_muon_s68.py"
    ref = {}
    exec(compile(data.checked(path.read_bytes(), REFERENCE), path.name, "exec"), ref)  # noqa: S102 - pinned local oracle, no imports from its directory
    original = ref["Scaling"]("P0")
    current = mu.Scaling("P", 8, 16)
    rng = np.random.default_rng(7011)
    for i in range(64):
        counts = rng.integers(0, i + 1, (8, 16))
        counts[i % 8] = 0
        counts[:, 0] = 0
        alpha, a = current.factors(counts)
        m, w = original.factors(counts)
        require(
            a.tobytes() == w.tobytes() and np.all(m[ref["ATTENTION"]] == alpha),
            "a68 replay",
        )
        original.after_write(counts, np.zeros_like(counts))
        current.after_write(counts)
        require(original.ema.tobytes() == current.ema.tobytes(), "a68 update")
    return {"reference": REFERENCE, "steps": 64}


def grouped(k, empty):
    m = study.tiny_base(k)
    ex = m.model.layers[0].mlp.experts
    n = 24
    x = torch.randn(n, 16, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.arange(n * k).view(n, k) % (k if empty else 4)
    w = torch.randn(n, k).softmax(-1).bfloat16()
    y = ex(x, ids, w)
    z = torch.zeros_like(x)
    for i in range(4):
        indices, slot = (ids == i).nonzero(as_tuple=True)
        if indices.numel() == 0:
            continue
        gate, up = F.linear(x[indices], ex.gate_up_proj[i]).chunk(2, -1)
        value = F.linear(F.silu(gate) * up, ex.down_proj[i]) * w[indices, slot, None]
        z = z.index_add(0, indices, value)
    params = (x, ex.gate_up_proj, ex.down_proj)
    upstream = torch.randn_like(y)
    grads = torch.autograd.grad(y, params, upstream)
    reference = torch.autograd.grad(z, params, upstream)
    for a, b in [(y, z), *zip(grads, reference)]:
        torch.testing.assert_close(a, b, atol=2e-5, rtol=0.025)
    for grad in grads[1:]:
        require(
            (grad.abs().sum((1, 2)) > 0).tolist()
            == [i < (k if empty else 4) for i in range(4)],
            "empty experts",
        )


def optimizer_run(arm, hits, alpha=None, target=None):
    m, _t = study.make(True)
    opt = mu.Muon(m, arm, 7011)
    for p, *_ in opt.blocks:
        p.grad = torch.randn_like(p)
    opt.scale.after_write(hits)
    step = opt.step(hits, target=target, alpha=alpha)
    require(
        all(p.dtype == torch.bfloat16 for p in opt.momentum)
        and all(p.dtype == torch.bfloat16 for p in m.parameters() if p.requires_grad),
        "master",
    )
    return torch.cat([p.detach().flatten() for p, *_ in opt.blocks]), step


def tiny():
    torch.set_num_threads(1)
    for k in (1, 2, 4):
        grouped(k, False)
        if k < 4:
            grouped(k, True)
    rows = next(study.batches(data.synthetic(), 7011))
    m, t = study.make(True)
    frozen = mu.frozen(m)
    t.force = True
    opt = mu.Muon(m, "P", 7011)
    calls = []

    def observe(*args):
        calls.append(1)

    handle = m.model.layers[0].mlp.gate.register_forward_hook(observe)
    hits, mass = study.backward(m, t, rows)
    require(len(calls) > 4 and len(t.records) == 8, "checkpoint count")
    handle.remove()
    expect = np.zeros_like(hits)
    for j in range(0, 8, 2):
        _, _, p, s = study.batch(rows[j : j + 2], m.device)
        for i, mask in enumerate((p, s)):
            ids = torch.arange(mask.numel() * 2).view(*mask.shape, 2) % 4
            expect[i] += np.bincount(ids[mask].flatten().numpy(), minlength=4)
    require(np.array_equal(hits, expect) and opt.coverage() == 32, "mask or coverage")
    study.logs(m, t, rows)
    require(np.array_equal(t.finish(4)[0], hits), "eval charge")
    require(np.array_equal(study.backward(m, t, rows)[0], hits), "repeated forward")
    opt.step(hits, weighted=mass)
    require(mu.frozen(m) == frozen, "frozen drift")
    t.reset()
    new = mu.Muon(m, "P", 7011)
    require(
        not t.records
        and not new.step_count
        and not new.scale.ema.any()
        and all(not x.any() for x in new.momentum),
        "reset",
    )
    for c, arm, alpha in [(np.ones_like(hits), "U", None), (hits, "O", 1.0)]:
        require(
            torch.equal(optimizer_run("P", c, alpha)[0], optimizer_run(arm, c)[0]),
            "paired limiting case",
        )
    return {"coverage": 32, "checkpoint_forwards": len(calls), "top_k": [1, 2, 4]}


def controls():
    torch.set_num_threads(1)
    rng = np.random.default_rng(7099)
    ratios = []
    # Each IID expert marginal is Binomial(T,k/E), since top-k has no duplicates.
    for e, k in [(8, 2), (16, 2), (64, 8), (256, 8), (256, 16)]:
        h = max(1, 19 * (e / k - 1) / 7)
        d = (h - 1) / (h + 1)
        T = 128
        m = np.ones(16000)
        for i in range(1, 65):
            r = rng.binomial(T, k / e, len(m)) * e / (T * k)
            m = d * m + (1 - d) * r
            if i in (1, 8, 64):
                predicted = (e / k - 1) / (T * h) * (1 - d ** (2 * i))
                ratio = float(m.var() / predicted)
                require(abs(ratio - 1) < 0.06, "IID variance")
                ratios.append(ratio)
        for mode in ("uniform", "skew", "burst"):
            a, b = mu.Scaling("S", 1, e), mu.Scaling("S", 1, e)
            perm = rng.permutation(e)
            for step in range(64):
                ids = np.arange(T * k) % e
                if mode == "skew" or (mode == "burst" and step % 8 < 4):
                    ids = ids % k
                c = np.bincount(ids, minlength=e)[None, :]
                w = a.factors(c)[1]
                require(
                    w.min() >= 0.5
                    and w.max() <= 2
                    and np.array_equal(w[:, perm], b.factors(c[:, perm])[1]),
                    "scaling",
                )
                a.after_write(c)
                b.after_write(c[:, perm])
    hits = np.array([[1, 1, 4, 2], [8, 2, 5, 1]])
    p = optimizer_run("P", hits)[1]
    c = optimizer_run("C", hits, target=p["norm"])[1]
    z = torch.randn(12, 64).log_softmax(-1)
    require(
        abs(c["norm"] / p["norm"] - 1) < 1e-5
        and float(study.kl(z, z).abs().max()) < 1e-6,
        "C or K",
    )
    return {"variance_ratio": [min(ratios), max(ratios)], "control_error": c["error"]}


def rounding():
    u = torch.arange(65536, dtype=torch.int32)
    for upper in (0x3F80, -16512):
        for low in (0, 1, 32768, 65535):
            v = torch.full_like(u, (upper << 16) + low).view(torch.float32)
            out = mu.sr_bf16_from_u16_s60(v, u).view(torch.int16)
            require(torch.equal(out, (upper + (u < low).int()).short()), "rounding")
    key = torch.zeros(1, dtype=torch.long)
    require(
        mu.philox4x32_10_batched_u16(key, key, 0, 1).item() == 0x6627,
        "Philox known answer",
    )
    keys = torch.tensor([mu.philox_key_u32_s60(7011, i) for i in range(3)]).T
    words = [mu.philox4x32_10_batched_u16(*keys, step, 128) for step in (3, 3, 4)]
    require(
        torch.equal(*words[:2])
        and not torch.equal(words[0], words[-1])
        and not torch.equal(words[0][0], words[0][1]),
        "paired keys",
    )
    study.parity(torch.device("cpu"))


def fixture(tiny=False):
    cfg = verify.config(tiny, synthetic=not tiny)
    frozen = "a" * 64
    groups = data.groups(data.synthetic())
    for cell in verify.CELLS:
        base = cell == "base"
        seed, arm = ("0", "base") if base else cell.split("_")
        effect = {
            "base": 0.0,
            "B0": 0.05,
            "P": 0.03,
            "O": 0.048,
            "C": 0.049,
            "U": 0.047,
            "F": 0.029,
            "S": 0.027,
        }[arm]
        trace = [
            {
                "g": 1.0,
                "norm": 1.0,
                "raw": 1.0,
                "attention": 0.4,
                "routed": 0.6,
                "error": 0.0,
                "realized": 1.0,
                "clip": 0.0,
                "clipped_mass": 0.0,
                "cv": 0.5,
                "weighted_excess": 0.01,
            }
            for _ in range(0 if base else cfg["steps"])
        ]
        x = {
            "cell": cell,
            "trace": trace,
            "frozen": [frozen] * 2,
            "order_sha256": sha(seed),
            "peak_bytes": 1,
            "train_s": 0 if base else 1,
            "eval_s": 1,
            "wall_s": 3,
            "general_nll": [1.0] * 256,
            "overlap": [1.0] * (2 if tiny else 16),
        }
        for k in verify.FIELDS:
            x[k] = [effect + (1 if k.startswith("L") else 0)] * 128
        if base:
            x.update(
                groups=groups,
                split_hashes=cfg["ids"],
                probe={
                    "frozen": frozen,
                    "grouped": True,
                    "sr": True,
                    "covered": 32 if tiny else 3136,
                    "peak_bytes": 1,
                    "limit_bytes": 2,
                    "attention_kl": 0.0,
                    "routed_kl": 0.0,
                },
            )
        yield x


def recovery():
    cfg = verify.config(True)

    class Interrupted(Exception):
        pass

    phases = (
        "before_payload",
        "after_payload",
        "after_payload_sync",
        "before_manifest",
        "before",
        "published",
        "synced",
        "after",
    )
    for phase in phases:

        def fault(event, phase=phase):
            if event == phase:
                raise Interrupted

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in fixture(True):
                try:
                    study.publish(root, cfg, item, fault)
                except Interrupted:
                    pass
                else:
                    raise RuntimeError("fault not injected")
                if item["cell"] not in verify.read_cells(root, cfg, True):
                    study.publish(root, cfg, item)
            require(list(verify.read_cells(root, cfg)) == verify.CELLS, "resume")
    return len(phases) * 15


def sr_and_crash():
    rounding()
    return {"words": 65536, "crashes": recovery()}


def main():
    report = {
        "passed": 0,
        "device_probe": "pending",
        "license_note": "WinoGrande dataset CC-BY (eval-only retention KL, zero training, permissive with attribution per PREREG_STUDY70.md)",
        "code_sha256": verify.config(False)["code_sha256"],
        "paid_ready": data.LICENSES
        == {
            "math": "MIT",
            "code": "BSD-3-Clause",
            "openbookqa": "Apache-2.0",
            "winogrande": "CC-BY",
        },
    }
    for fn in (check_data, replay, tiny, controls, sr_and_crash):
        try:
            report[fn.__name__] = fn()
            report["passed"] += 1
            print("S70_CPU", fn.__name__, report[fn.__name__], flush=True)
        finally:
            (data.HERE / "cpu_veto_report.json").write_bytes(encode(report) + b"\n")
    print("STUDY70_CPU_VETO_PASS 5/5")
    if report["paid_ready"]:
        print("S70_PAID_READY licenses_reconciled=1 device_probe=pending")
    else:
        print("S70_PAID_HOLD license mismatch and device probe pending")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    main()
