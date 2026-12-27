"""CPU-only vetoes, including native suffixes and forced live matrix coverage."""

from unittest.mock import patch

import numpy as np
import torch

import data_s73 as data
import eval_s73 as ev
import muon_s73 as mu
import study_s73 as study
from data_s73 import OPS, check


def suffix(rows, rid):
    row = next(r for r in rows if r["id"].endswith("/" + str(rid)))
    k = max(np.nonzero(row["loss_mask"])[0])
    return {"input_ids": row["input_ids"][k - 8 : k + 1], "loss_mask": [0] * 8 + [1]}


def signature(p, b):
    return (p._version, mu.bits(p), None if b is None else (b._version, mu.bits(b)))


def native_gate(bundle, d):
    lm = bundle.model
    train, _ = mu.prepare(lm)
    initial = study.snapshot(train)
    check(sum(p.numel() for _, p in train) == 156237824, "weights")
    print("frozen", mu.frozen_all_sha256(lm), "matrices", len(train), flush=True)
    rows = d["train"]
    receipts = []
    # Attention damping changes the next route even with paired draws.
    for arm, active, idle in (("P", 188, 228), ("B0", 185, 231)):
        study.restore(train, initial)
        receipts.extend(suffix_gate(lm, train, rows, arm, active, idle))
    for arm in mu.ARMS:
        study.restore(train, initial)
        opt = mu.Muon(train, 7311, arm)
        inputs = ev.sequence(suffix(rows, 10015)["input_ids"])
        rec = study.train_step(
            lm, opt, [inputs], [d["plans"]["7311"]["replay"][0][0][:9]], "cpu", True
        )
        check(
            rec["gradient"]
            == rec["writes"]
            == rec["state"]
            == rec["exposure"]
            == list(range(416))
            and all(not torch.equal(v, p) for v, (_, p) in zip(initial, train)),
            "coverage",
        )
        check(mu.frozen_all_sha256(lm) == mu.FROZEN, "freeze")
        receipts.append(rec)
        print(arm, "416/416 moved", flush=True)
    study.restore(train, initial)
    study.atomic(OPS / "veto_trace.json", receipts)
    return train


def suffix_gate(lm, train, rows, arm, second_active, second_idle):
    opt = mu.Muon(train, 7311, arm)
    receipts = []
    index = 7 * 52 + 4 + 3 * 4
    p = opt.params[index]
    ref = data.module(data.REF)
    for t, rid in enumerate([10015, 10035, 10015], 1):
        lm.zero_grad(set_to_none=True)
        c, loss = study.backward(lm, [suffix(rows, rid)], "cpu", 1)
        print(
            arm,
            "suffix",
            rid,
            "hits",
            np.flatnonzero(c[-1]),
            "active",
            32 + 3 * (c > 0).sum(),
            "loss",
            loss,
            flush=True,
        )
        if t == 1:
            oracle = torch.nn.Parameter(p.detach().clone())
            refopt = ref.Muon(
                [oracle],
                lr=0.001,
                weight_decay=0.1,
                bf16_stochastic_rounding=True,
                skip_zero_grad=True,
            )
            legacy = torch.nn.Parameter(p.detach().clone())
            s68 = data.module(data.S / "load_muon_s68.py")
            old = s68.Study68MuonOptimizer(
                [(mu.NAMES[index], legacy)], seed=7311, arm="B0", tiny=True
            )
        if t <= 2:
            legacy.grad = p.grad.clone()
            prior = legacy.detach().clone()
            old.step(c, np.zeros_like(c), 8, 1, 0)
            if t == 2:
                changed = int((legacy != prior).sum())
                print("S68 idle negative control", changed, flush=True)
                check(changed == 7210, "legacy control")
        if t != 2:
            oracle.grad = p.grad.clone()
            draw = mu.philox4x32_10_batched_u16(
                *opt.keys[index : index + 1].T, t, p.numel()
            ).view_as(p)
            before_oracle = oracle.detach().clone()
            with patch.object(torch, "randint", return_value=draw):
                refopt.step()
            if t == 3:
                # The revived projection may have nonunit a68. Reconstruct its
                # scaled write using only the skip oracle's reference momentum.
                u = ref.zeropower_batched(
                    torch.lerp(oracle.grad, refopt.state[oracle]["buf"], 0.95)[None]
                )[0]
                m = mu.factors(opt.H, c, opt.arm)[index]
                scaled = torch.addcmul(
                    before_oracle.float() * 0.9999,
                    u.float(),
                    torch.tensor(m, dtype=torch.float32)
                    * (-0.001 * max(1.0, p.shape[0] / p.shape[1]) ** 0.5),
                )
                with patch.object(torch, "randint", return_value=draw):
                    oracle.data.copy_(ref.to_bf16_stochastic(scaled))
        before = {i: signature(v, opt.state.get(i)) for i, v in opt.params.items()}
        rec = opt.step(c, np.zeros_like(c))
        idle = set(opt.params) - set(rec["writes"])
        for i in idle:
            check(before[i] == signature(opt.params[i], opt.state.get(i)), ("idle", i))
        check(rec["writes"] == rec["exposure"] == rec["gradient"], "exposure")
        check(
            torch.equal(oracle, p)
            and torch.equal(opt.state[index], refopt.state[oracle]["buf"]),
            "skip oracle",
        )
        check(mu.frozen_all_sha256(lm) == mu.FROZEN, "frozen")
        warmed = len(idle.intersection(opt.state))
        print("step", t, "idle", len(idle), "warmed", warmed, "zero writes", flush=True)
        if t <= 2:
            check(
                rec["active"] == [200, second_active][t - 1]
                and set(np.flatnonzero(c[-1])) == [{4, 9}, {7, 8}][t - 1],
                ("real exposure", rec["active"]),
            )
            if t == 2:
                check((len(idle), warmed) == (second_idle, 72), "idle counts")
        receipts.append(dict(rec, arm=arm, idle_count=len(idle), warmed=warmed))
    return receipts


def eval_gate(bundle, d):
    p = data.prefix(d["dev"][0])
    tok = bundle.artifacts.tokenizer
    text = tok.encode("hello world").ids
    loop = tok.encode("alpha beta gamma " * 14).ids
    eos, end = 130822, 130816
    flags = [
        ev.flags(bundle, p, g)
        for g in ([eos, end], text, [end], loop + [end], text + [end, eos])
    ]
    print("judge", flags, flush=True)
    check(
        flags[0][3]
        and flags[1][4]
        and flags[2][-1]
        and flags[3][1]
        and flags[4][0]
        and flags[4][2],
        "judge",
    )
    prompts = [
        data.prefix(r) for r in sorted(d["dev"], key=lambda r: r["prompt_len"])[:2]
    ]
    batched = ev.greedy_many(bundle, prompts, 3)
    with torch.no_grad():
        for row, generated in zip(prompts, batched):
            tokens = row[:]
            for token in generated:
                x = torch.tensor([tokens])
                pred = bundle.model.head(
                    bundle.model.hidden(x, torch.ones_like(x, dtype=torch.bool))[:, -1]
                ).argmax(-1)
                check(token == pred.item(), "serial parity")
                tokens.append(token)
    print("serial greedy parity", flush=True)


def reference_gate():
    ref = data.module(data.REF)
    rng = torch.Generator().manual_seed(7311)
    for shape in [(9, 5), (5, 9), (16, 16)]:
        x = torch.randn(shape, generator=rng).bfloat16()
        a, b = [torch.nn.Parameter(x.clone()) for _ in range(2)]
        o = mu.Muon([(mu.NAMES[4], a)], 7311, "B0", True)
        oracle = ref.Muon(
            [b],
            lr=0.001,
            weight_decay=0.1,
            bf16_stochastic_rounding=True,
            skip_zero_grad=True,
        )
        hits = np.ones((8, 16), dtype=int)
        for live in (False, True, False, None, True):
            before = signature(a, o.state.get(4))
            a.grad = b.grad = (
                torch.randn(shape, generator=rng).bfloat16()
                if live
                else torch.zeros_like(x)
                if live is False
                else None
            )
            draws = torch.randint(0, 65536, shape, generator=rng, dtype=torch.int32)
            with patch.object(torch, "randint", return_value=draws):
                oracle.step()
            o.step(hits, hits, {4: draws} if live else {})
            check(
                torch.equal(a, b) and len(o.state) == len(oracle.state),
                "unit multiplier",
            )
            if o.state:
                check(torch.equal(o.state[4], oracle.state[b]["buf"]), "momentum")
            if not live:
                check(before == signature(a, o.state.get(4)), "idle versions")
    words = torch.arange(65536, dtype=torch.int32)
    for v in [1.001953125, -1.005859375]:
        x = torch.full((65536,), v)
        with patch.object(torch, "randint", return_value=words):
            check(
                torch.equal(
                    ref.to_bf16_stochastic(x), mu.sr_bf16_from_u16_s60(x, words)
                ),
                "all words",
            )
    print("reference #2349 injected draws, signed words", mu.parity("cpu"), flush=True)


def main():
    torch.set_num_threads(1)
    d = data.load()
    data.pinned()
    check(
        data.clean()
        == {k: v for k, v in d.items() if k not in ("docs", "pins", "runtime")},
        "decontamination replay",
    )
    bundle = data.native()
    check(data.windows(bundle) == d["docs"], "window replay")
    reference_gate()
    eval_gate(bundle, d)
    native_gate(bundle, d)
    study.self_test()
    import test_s73

    test_s73.test_factors()
    test_s73.test_replay_only()
    test_s73.test_weighting()
    test_s73.test_masks()
    import verify_s73

    report = verify_s73.synthetic(OPS / "synthetic")
    check(report["synthetic"] and not report["promote"], "synthetic")
    print("STUDY73_CPU_VETO_PASS", flush=True)


if __name__ == "__main__":
    main()
