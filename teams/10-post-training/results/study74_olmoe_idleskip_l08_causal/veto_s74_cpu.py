"""Study 74 CPU admission checks. Only admission needs the prior study and raw audit."""

import importlib.util
import inspect
import json
import math
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import data_s74 as data
import muon_s74 as mu
import study_s74 as study
import verify_s74 as verify
from data_s74 import require, sha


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
    return 65536


def reference(path, pin):
    data.checked(path.read_bytes(), pin)
    spec = importlib.util.spec_from_file_location("ref_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def history():
    root = data.HISTORY
    report = json.loads(
        data.checked(
            (root / "out/verify_report.txt").read_bytes(),
            "03691b152b57f5b36a9555f547e5cc8618129e4d03abf5f4cd98641ac0e50de7",
        ).splitlines()[0]
    )
    require(
        sha(
            {
                n.replace("74", "72"): data.digest(
                    (root / (n.replace("74", "72") + ".py")).read_bytes()
                )
                for n in verify.SOURCES
            }
        )
        == report["code_sha256"]
        and report["frozen"] == verify.FROZEN
        and report["data_sha256"] == data.HISTORY_META,
        "reference code",
    )
    cells = {}
    for seed in verify.SEEDS:
        for arm, old in zip(verify.HIST, ("B0", "P", "Q", "E", "J"), strict=True):
            manifest = json.loads(
                (root / f"out/COMMITTED_{seed}_{old}.json").read_bytes()
            )
            require(
                manifest.pop("checksum") == sha(manifest)
                and all(
                    manifest[k] == report[k]
                    for k in ("code_sha256", "config_sha256", "data_sha256")
                ),
                "reference manifest",
            )
            c = json.loads(
                data.checked(
                    (root / "out" / (manifest["key"] + ".json")).read_bytes(),
                    manifest["sha256"],
                )
            )
            require(
                c["frozen"] == [verify.FROZEN] * 2
                and c["overlap_clamped"][:8] == [1.0] * 8,
                "reference freeze/clamp",
            )
            cells[f"{seed}_{arm}"] = {
                "eval": c["L_math"] + c["L_code"],
                "trace": c["trace"],
                "ret": {
                    mode: {
                        "K": c["K_openbookqa_" + mode] + c["K_winogrande_" + mode],
                        "G": c["general_nll_" + mode],
                    }
                    for mode in ("free", "clamped")
                },
            }
    return verify.reconstruct(cells)


def masks():
    tok = data.tokenizer()
    parts, *_ = data.priors()
    rows = [
        r
        for split in ("train", "eval", "ret")
        for r in (parts[split][0], parts[split][-1], max(parts[split], key=length))
    ] + [min(parts["train"], key=length)]
    x, y, prefix, mask = study.batch(rows, "cpu")
    previews = []
    for i, r in enumerate(rows):
        labels = r["ids"][r["start"] :]
        require(
            y[i, mask[i]].tolist() == labels
            and x[i, prefix[i]].tolist() == r["ids"][:-1]
            and not (mask[i] & ~prefix[i]).any(),
            "mask shift",
        )
        previews.append([tok.decode(r["ids"][: r["start"]]), tok.decode(labels)])
        require(all(previews[-1]), "decode")
    (data.OPS / "decoded_masks.json").write_bytes(data.encode(previews))
    require(
        data.tokenize(tok, "word " * 500, "answer") is None
        and data.tokenize(tok, "word " * 500, "") is None,
        "truncation",
    )
    require((~prefix).any() and not (mask & ~prefix).any(), "padding")
    y[~prefix] = 12345
    require(not (y[mask] == 12345).any(), "padding labels")
    return {
        k: {
            "length": np.quantile(
                list(map(length, v)), [0, 0.25, 0.5, 0.75, 1]
            ).tolist(),
            "targets": sum(length(r) - r["start"] for r in v),
        }
        for k, v in parts.items()
    }


def length(row):
    return len(row["ids"])


def split_veto():
    data.stage()
    parts = data.load(audit=True)
    groups = [
        r["group"] for k in ("dev", "target") for r in parts[k] if r["source"] == "code"
    ]
    require(
        len(groups) == 192 and groups == sorted(set(groups), key=data.order),
        "module order",
    )
    return {k: len(v) for k, v in parts.items()}


def replay_veto():
    legacy = reference(
        data.HISTORY / "muon_s72.py",
        "2f5731e4b74d3d867673f1ea1b276339b05ff491a537a203dbb03404ba8934cb",
    )
    # PR 2349 head cf26d44efd47d65d714b4c393e215ff42bbffa99.
    active = reference(
        data.HERE.parent
        / "pr_worktrees/g10_hybrid_optim_bf16_sr/teams/10-post-training/capstone/hybrid_optim.py",
        "4695df7962f761978a17f5997f4715cfe267072ad021756771d41c395775b0d0",
    )
    cases = (
        "cold_zero",
        "active",
        "warm_idle",
        "reactivate",
        "hit_zero",
        "mixed_bank",
        "zero_downstream",
        "decay_only",
    )
    moved = 0
    for seed in verify.SEEDS:
        require(
            all(
                mu.philox_key_u32_s60(seed, i) == legacy.philox_key_u32_s60(seed, i)
                for i in range(3136)
            ),
            "Philox",
        )
        # Square views isolate the skip rule from the unrelated aspect-ratio scaling.
        model = study.tiny_base()
        a = mu.Muon(model, "B_0", seed)
        b = mu.Muon(study.tiny_base(), "B_1", seed)
        ref = legacy.Muon(study.tiny_base(), "B0", seed)
        params = {
            i: torch.nn.Parameter(row.detach().clone())
            for p, _, ids, _ in b.blocks
            for i, row in zip(ids, mu.view(p, len(ids)), strict=True)
        }
        oracle = active.Muon(
            list(params.values()),
            lr=mu.LR,
            weight_decay=mu.WD,
            skip_zero_grad=True,
            bf16_stochastic_rounding=True,
        )
        for step, case in enumerate(cases, 1):
            hit = np.ones((16, 4), dtype=int)
            if case in ("cold_zero", "warm_idle", "decay_only"):
                hit.fill(0)
            if case == "mixed_bank":
                hit[:, 1] = 0
            for (p, l, ids, expert), (u, *_), (v, *_) in zip(
                a.blocks, b.blocks, ref.blocks, strict=True
            ):
                g = torch.randn_like(p)
                if ids[0] != 0 and case in (
                    "cold_zero",
                    "warm_idle",
                    "hit_zero",
                    "decay_only",
                ):
                    g.zero_()
                if expert is not None and case == "mixed_bank":
                    mu.view(g, len(ids))[expert == 1] = 0
                if expert is not None and case == "zero_downstream":
                    mu.view(g, len(ids))[::2] = 0
                if case == "decay_only":
                    for opt in (a, b, ref):
                        for buf in opt.momentum:
                            buf.zero_()
                    for state in oracle.state.values():
                        state["buf"].zero_()
                for i, row in zip(ids, mu.view(g, len(ids)), strict=True):
                    params[i].grad = row.clone()
                p.grad = g
                u.grad = g.clone()
                v.grad = g.clone()
            stats = a.step(hit)
            other = b.step(hit)
            ref.step(hit)
            # Only substitute the random input: PR 2349 consumes sequential
            # draws, whereas the study pairs counters by logical matrix.
            live = [i for i, p in params.items() if torch.count_nonzero(p.grad)]
            keys = torch.tensor([legacy.philox_key_u32_s60(seed, i) for i in live]).T
            draws = iter(
                legacy.philox4x32_10_batched_u16(*keys, step, params[0].numel())
            )

            def draw(lo, hi, shape, draws=draws, **kwargs):
                require((lo, hi) == (0, 65536), "SR bounds")
                return next(draws).view(shape)

            with patch.object(torch, "randint", draw):
                oracle.step()
            require(next(draws, None) is None, "missing reference write")
            if case == "warm_idle":
                moved += sum(x[14] for x in stats["layer"])
            require(
                not np.array(other["layer"])[:, [8, 9, 15]].any()
                and a.step_count == b.step_count == step,
                "zero writes",
            )
            for j, ((p, l, ids, _), (q, *_), (r, *_)) in enumerate(
                zip(a.blocks, b.blocks, ref.blocks, strict=True)
            ):
                require(
                    torch.equal(p, r) and torch.equal(a.momentum[j], ref.momentum[j]),
                    "legacy parity",
                )
                for i, w, mom in zip(
                    ids,
                    mu.view(q, len(ids)),
                    mu.view(b.momentum[j], len(ids)),
                    strict=True,
                ):
                    require(
                        torch.equal(w, params[i])
                        and torch.equal(
                            mom,
                            oracle.state.get(params[i], {}).get(
                                "buf", torch.zeros_like(mom)
                            ),
                        ),
                        f"skip parity {case} {i}",
                    )
            require(
                torch.equal(a.blocks[0][0], b.blocks[0][0]), "paired active sentinel"
            )
    require(moved > 0, "warmed fixture")
    return {"cases": cases, "legacy_warm_changes": moved, "keys_per_seed": 3136}


def schedule():
    require(mu.ARMS == verify.ARMS, "arms")
    for arm in mu.ARMS:
        sc = mu.Scaling(arm, 16, 64)
        counts = np.tile(np.arange(64), (16, 1))
        a, r = sc.factors(counts)
        require((r == 1).all(), "prior only")
        sc.after_write(counts)
        before = sc.ema.copy()
        a, r = sc.factors(counts)
        w = np.sqrt(np.clip(64 * before / before.sum(1, keepdims=True), 0.25, 4))
        w[:, 1:] /= w[:, 1:].mean(1, keepdims=True)
        w[:, 0] = 1
        if arm[0] in "BA":
            w.fill(1)
        require(np.allclose(r, w) and np.array_equal(sc.ema, before), "factor")
        require(
            np.array_equal(a, np.repeat(mu.SCHEDULE[arm], 8)) and np.all(r[:, 0] == 1),
            "damping",
        )
    return len(mu.ARMS)


@torch.no_grad()
def corners():
    import copy

    rows = data.synthetic(True)["ret"]
    m = study.tiny_base()
    for i in (3, 10):
        m.model.layers[i].mlp.gate.weight.zero_()
    e, j, q = (copy.deepcopy(m) for _ in range(3))
    for model in (j, q):
        for p, *_ in mu.entries(model):
            p.add_(torch.randn_like(p) * 0.02)
    t = mu.Traffic(m)
    lp, _, ids, _ = study.logs(m, t, rows)
    early = ids[:8]
    donors = {"E": e, "J": j, "Q": q}
    tails = {k: study.host_tail(x) for k, x in donors.items()}
    cached = {}
    for name, model in donors.items():
        records = []
        study.capture(model, mu.Traffic(model), rows, early, records)
        cached[name] = records[0]
    for code in verify.CORNERS:
        study.install(m, tails, code[1:])
        got = study.replay(m, t, rows, cached[code[0]])
        full = study.tiny_base()
        full.load_state_dict(donors[code[0]].state_dict())
        for i in range(8, 16):
            block = full.model.layers[i]
            for name in "qkvo":
                src = donors[code[1 if name in "qk" else 2]].model.layers[i]
                getattr(block.self_attn, name + "_proj").load_state_dict(
                    getattr(src.self_attn, name + "_proj").state_dict()
                )
            block.mlp.experts.load_state_dict(
                donors[code[3]].model.layers[i].mlp.experts.state_dict()
            )
        want = study.logs(full, mu.Traffic(full), rows, early)
        require(
            torch.equal(got[0], want[0]) and torch.equal(got[2], want[2][8:]),
            "corner " + code,
        )
        if code.count("J") == 1:
            require(not torch.equal(got[0], lp), "inactive donor")
    study.install(m, tails, "EEE")
    require(torch.equal(lp, study.logs(m, t, rows)[0]), "restoration")
    return len(verify.CORNERS)


def arithmetic():
    from statistics import NormalDist

    for term in ("H", "W", "q", "v", "x", "I", "null"):
        f = {}
        for c in verify.CORNERS:
            h, q, v, x = [int(a == "J") for a in c]
            f[c] = {
                "H": h,
                "W": (q + v + x) / 3,
                "q": q,
                "v": v,
                "x": x,
                "I": h * q * v * x,
                "null": 0,
            }[term]
        d = verify.decomposition(f)
        require(
            np.isclose(d["T"], int(term != "null"))
            and (term == "null" or np.isclose(d[term], 1)),
            "injected " + term,
        )
        if term == "I":
            require(np.isclose(d["h"], 0.5) and np.isclose(d["w"], 0.5), "symmetry")
    z = NormalDist().inv_cdf(1 - verify.TAIL) + NormalDist().inv_cdf(0.8)
    require(abs(z - 3.797) < 0.002 and abs(0.005 * 32 / z - 0.0421) < 0.0001, "power")
    v = np.arange(20.0)
    samples = verify.bootstrap(
        np.stack([v, v + 2], 1), np.random.Generator(np.random.PCG64(7499))
    )
    require(
        samples.shape == (100000, 2) and np.allclose(samples[:, 1] - samples[:, 0], 2),
        "pairing",
    )
    p = torch.tensor([[0.75, 0.25]], dtype=torch.double).log()
    q = torch.tensor([[0.5, 0.5]], dtype=torch.double).log()
    require(
        abs(float(study.kl(p, q)) - (0.75 * math.log(1.5) + 0.25 * math.log(0.5)))
        < 1e-12,
        "KL",
    )
    m = study.tiny_base()
    with torch.no_grad():
        m.lm_head.weight.zero_()
    _, nll, _, _ = study.logs(m, mu.Traffic(m), data.synthetic(True)["ret"])
    require(torch.allclose(nll, torch.full_like(nll, math.log(32))), "known NLL")
    return z


def fixture():
    """Full-size deterministic outcomes. No model or private rows."""
    cfg = verify.config(False, True)
    parts = data.synthetic()
    layout = verify.layout(parts)

    def diag(first=0):
        return {
            str(i): {
                "n": 64,
                "rho": 0,
                "offset": 0,
                "raw_range": 0,
                "overload": 1,
                "overload_proposed": 1,
                "margin": 0.01,
                "alignment": 0.1,
                "router_delta": 0,
                "kappa": None,
                "proposed": [8] * 64,
                "dispatched": [8] * 64,
                "changed_ids": 0,
            }
            for i in range(first, 16)
        }

    def ret(k, g, n=1024, first=0):
        return {
            "K": [k] * n,
            "G": [g] * n,
            "diag": diag(first),
            "layers": [0] * (16 - first),
            "churn": [0] * n,
        }

    def point(loss, ret):
        return {
            "L": [loss] * 128,
            "K": ret["K"],
            "G": ret["G"],
            "dev_diag": diag(),
            "ret_diag": ret["diag"],
        }

    cells = {}
    for cell in verify.CELLS:
        base = cell == "base"
        seed, arm = (7211, "base") if base else cell.split("_", 1)
        idx = int(seed) - 7211
        trace = []
        old_l, old_k = verify.HIST.get(arm, (1.0, 0.1))
        g = 3.0 + (verify.GAPS[idx] if arm == "P_0" else 0)
        if arm == "J":
            old_k = verify.HIST["E"][1] + verify.FREE[idx]
        old_c = (
            old_k
            if arm != "J"
            else verify.HIST["E"][1] + [0.024721935450524944, -0.00678158952838344][idx]
        )
        loss = 0.89 if arm == "P_1" else 0.9
        k = 0 if base else 0.09 if arm == "P_1" else 0.12 if arm == "J" else 0.1
        new = ret(k, g)
        old = ret(0 if base else old_k, g, 256)
        c = {
            "cell": cell,
            "trace": trace,
            "order": [],
            "frozen": [verify.FROZEN] * 2,
            "wall_s": 3.0,
            "peak_bytes": 1000,
            "train_s": 0 if base else 1.0,
            "eval": [old_l] * 256,
            "target": [loss] * 256,
            "eval_diag": diag(),
            "target_diag": diag(),
            "ret": {"free": old, "clamped": ret(0 if base else old_c, g, 256)},
            "fresh": {"free": new, "clamped": new},
        }
        cells[cell] = c
        if base:
            c.update(
                config=json.loads(data.encode(cfg)),
                layout=layout,
                initial=point(1.1, new),
            )
            continue
        c["order"] = verify.order_hashes(layout["train"], int(seed), 64)
        for i in range(64):
            trace.append(
                {
                    "layer": [[0] * 16] * 16,
                    "hits": [[8] * 64] * 16,
                    "diag": diag(),
                    "attention": 1.0,
                    "attention_total": i + 1,
                    "quarters": [0.25] * 4,
                    "clip": 0.0,
                    "realized": 1.0,
                    "routed": 1.0,
                    "routed_total": i + 1,
                    "norm": math.sqrt(2),
                    "clipped_mass": 0.0,
                    "cv": 0.0,
                    "weighted_excess": 0.0,
                }
            )
        if arm in ("B_1", "P_1"):
            c["checks"] = {
                str(i * 16): point(1.1 + (loss - 1.1) * i / 4, new) for i in range(5)
            }
            c["checks"]["0"] = cells["base"]["initial"]
        if arm == "J":
            c["swaps"] = {}
            for panel, n in (("ret", 256), ("fresh", 1024)):
                swaps = {}
                for code in verify.CORNERS:
                    if len(set(code)) == 1:
                        r = cells[f"{seed}_{code[0]}"][panel]["clamped"]
                        swaps[code] = ret(r["K"][0], r["G"][0], n, 8)
                    else:
                        swaps[code] = ret(0.1 + 0.005 * code.count("J"), 3.0, n, 8)
                c["swaps"][panel] = swaps
    return cfg, cells


def synthetic_run(root):
    root.mkdir(exist_ok=True, parents=True)
    cfg, cells = fixture()
    for row in cells.values():
        study.publish(root, cfg, row)
    return verify.verify(root)


def integration():
    import contextlib

    with tempfile.TemporaryDirectory(dir=data.OPS) as tmp:
        root = Path(tmp)
        with (data.OPS / "tiny.log").open("w") as f, contextlib.redirect_stdout(f):
            original = study.snapshot

            def interrupt(path, identity, obj):
                original(path, identity, obj)
                raise InterruptedError("cursor")

            with patch.object(study, "snapshot", interrupt):
                try:
                    study.run(root / "tiny", True)
                except InterruptedError:
                    pass
                else:
                    raise AssertionError("interruption")
            require(
                study.run(root / "tiny", True, True) == 22
                and study.run(root / "tiny", True, True) == 0,
                "resume",
            )
            a = verify.verify(root / "tiny")
        with (data.OPS / "synthetic.log").open("w") as f, contextlib.redirect_stdout(f):
            b = synthetic_run(root / "full")
        require(
            not a["eligible"] and not b["eligible"] and b["diagnostics"]["recipe"],
            "fixture decision",
        )
    return {"tiny": a["cells"], "full": b["cells"], "contrasts": len(b["intervals"])}


def cost():
    import launch_s74 as launch

    require(
        launch.allowance(0, 0, 1.25, 6) == 14400
        and launch.allowance(1, 2000, 2.35) < 7600,
        "cap",
    )
    seconds = launch.allowance(4.860214, 9961, 2.35, 6)
    require(
        seconds > 1150
        and 9961 + seconds + 300 <= 14700
        and 4.860214 + (seconds + 300) * 2.35 / 3600 <= 6,
        "cost",
    )
    with patch.dict(study.os.environ, S74_DEADLINE="1"):
        try:
            study.budget({})
        except ValueError:
            return "deadline enforced"
        raise AssertionError("deadline")


def main():
    torch.set_num_threads(1)
    data.OPS.mkdir(exist_ok=True)
    checks = (
        history,
        masks,
        schedule,
        replay_veto,
        cascade_veto,
        real_veto,
        rounding_veto,
        corners,
        arithmetic,
        cost,
        integration,
        split_veto,
    )
    report = {
        "paid_ready": False,
        "passed": 0,
        "required": len(checks),
        "errors": {},
        "code_sha256": verify.config()["code_sha256"],
    }
    path = data.HERE / "cpu_veto_report.json"
    path.write_bytes(data.encode(report))
    for f in checks:
        try:
            report[f.__name__] = f()
            report["passed"] += 1
            print(f.__name__, "PASS", flush=True)
        except (
            AssertionError,
            ValueError,
            OSError,
            RuntimeError,
            ArithmeticError,
            KeyError,
            TypeError,
            ImportError,
        ) as exc:
            report["errors"][f.__name__] = str(exc)
            print(f.__name__, "FAIL", exc, flush=True)
        path.write_bytes(data.encode(report))
    report["data_sha256"] = verify.config()["data_sha256"]
    report["paid_ready"] = not report["errors"] and bool(report["data_sha256"])
    path.write_bytes(data.encode(report))
    if not report["paid_ready"]:
        print("STUDY74_CPU_VETO_FAIL", report["errors"])
        raise SystemExit(1)
    print("STUDY74_CPU_VETO_PASS")


if __name__ == "__main__":
    main()
