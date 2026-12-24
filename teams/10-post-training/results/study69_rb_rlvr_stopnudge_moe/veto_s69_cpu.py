"""CPU-only numerical, parser, split, stochastic rounding and recovery vetoes."""

import contextlib
import importlib.util
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import data_s69 as data
import numpy as np
import rb_rlvr_s69 as rb
import study_s69 as study
import torch
import verify_s69 as verify

HERE = Path(__file__).resolve().parent


def enumeration():
    """Condition the exhaustive sampled policy gradient on absorbed content pairs.

    Each tree node has independent stop and binary-content logits. Integrate
    all suffix choices inside the collapsed 00 branch, including LOO scores.
    """
    paths = list(itertools.product(range(2), repeat=4))
    nodes = [p for t in range(4) for p in itertools.product(range(2), repeat=t)]
    idx = np.array([[nodes.index(p[:t]) for t in range(4)] for p in paths])
    r = np.array(
        [[int(p[:t] in ((1,), (1, 1), (0, 1), (1, 0, 1))) for t in range(4)] for p in paths]
    )
    z = np.linspace(-1.2, 1.1, 30)
    z[[nodes.index((1,)), nodes.index((0, 1))]] = -8.5

    def tree(x):
        h, q = (1 / (1 + np.exp(-x))).reshape(2, 15)[:, idx]
        content = np.where(paths, q, 1 - q).prod(1)
        S = np.cumprod(np.c_[np.ones(16), 1 - h], 1)
        mass = np.c_[S[:, :4] * h, S[:, 4]]
        return h, q, content, S, mass

    h, q, content, S, mass = tree(z)

    def value(x):
        *_, p, _, m = tree(x)
        return -(p * (m[:, :4] * r).sum(1)).sum() / 8

    stop = np.tile(np.arange(5), 16)
    path = np.repeat(np.arange(16), 5)
    probs = (content[:, None] * mass).ravel()
    times = np.arange(4)
    dh = (times == stop[:, None]) - h[path] * (times <= stop[:, None])
    dq = (np.array(paths)[path] - q[path]) * (times < stop[:, None])

    def scatter(a, b, i):
        out = np.zeros((len(i), 30))
        np.put_along_axis(out, idx[i], a, 1)
        np.put_along_axis(out, idx[i] + 15, b, 1)
        return out

    scores = scatter(dh, dq, path)
    R = np.c_[r, np.zeros(16)][path, stop]
    label = np.maximum(0, path - 3)
    pair = label[:, None] * 13 + label
    joint = np.outer(probs, probs)
    exact = -(R[:, None] - R)[..., None] * (scores[:, None] - scores) / 16

    def condition(y):
        num = np.zeros((169, y.shape[-1]))
        np.add.at(num, pair.ravel(), (joint[..., None] * y).reshape(-1, y.shape[-1]))
        return num / np.bincount(pair.ravel(), joint.ravel())[:, None]

    ids = np.array(list(itertools.product([0, *range(4, 16)], repeat=2))).ravel()
    a = torch.tensor(z[idx[ids]], requires_grad=True)
    b = torch.tensor(z[15 + idx[ids]], requires_grad=True)
    logq = torch.nn.functional.logsigmoid(b * (2 * torch.tensor(np.array(paths)[ids]) - 1))
    lengths = torch.tensor(np.where(ids == 0, 2, 4))
    args = (a.sigmoid(), torch.tensor(r[ids]), torch.full_like(lengths, 4), lengths, 2)
    w = rb.coefficients("B", *args)
    assert not w.requires_grad and not w[ids == 0, 2:].any()
    ga, gb = torch.autograd.grad(rb.surrogate(a, logq, w) * 169, (a, b))
    grad = scatter(ga.numpy(), gb.numpy(), ids).reshape(169, 2, 30).sum(1)
    err = np.max(abs(condition(exact) - grad))
    # Independently enumerate reach of first correct prefix with the virtual stop.
    args = (
        torch.tensor(h[path]),
        torch.tensor(r[path]),
        torch.tensor(stop),
        torch.full((80,), 4),
        2,
    )
    mask = (rb.coefficients("BN", *args) - rb.coefficients("B", *args))[..., 2].numpy() * (
        -80 * 8 / rb.GAMMA
    )
    target = np.zeros_like(h)
    for i, bits in enumerate(r):
        if bits.any():
            j = bits.argmax()
            if h[i, j] < 0.001 and S[i, j] >= 0.5:
                target[i, j] = S[i, j]
    reach = np.max(abs((mask.reshape(16, 5, 4) * mass[..., None]).sum(1) - target))
    eps = 1e-5
    fd = np.array([(value(z + d) - value(z - d)) / (2 * eps) for d in np.eye(30) * eps])
    diff = np.max(abs(fd - np.bincount(pair.ravel(), joint.ravel()) @ grad))
    assert joint.size == 6400 and len(np.unique(pair)) == 169 and target.any()
    assert err < 1e-12 and reach < 1e-12 and diff < 1e-8, (err, reach, diff)
    print("ENUM", joint.size, len(grad), "conditional", err, "reach", reach, "finite_diff", diff)


def parser():
    spec = importlib.util.spec_from_file_location(
        "data_s64", data.BUNDLE.parent.parent / "data_s64.py"
    )
    source = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = source
    spec.loader.exec_module(source)
    tok = data.tokenizer(offline=True)
    box = r"\boxed{1}"
    cases = [
        "",
        box,
        r"\boxed{0}",
        box + box,
        r"\boxed{",
        r"\boxed{01}",
        r"\boxed{1,00}",
        r"\boxed{+1} \]",
        r"\boxed{1}" + "\r\n",
        box + "☃",
        box + "\u2003",
        box + "\nwhy",
        r"\\boxed{1}",
        "####" + box,
        r"\boxed{-1}",
        box + "$",
        box + r"\)",
        box + "!?",
        r"\boxed{1,000}",
        r"\boxed{1/1}",
        box + "<|assistant|>",
        r"\boxed{2}" + box,
    ]
    for text in cases:
        ids = tok.encode(text, add_special_tokens=False)
        bits, dead = data.prefix_rewards(tok, ids + [tok.eos_token_id], 1)
        wrong = []
        for j in range(len(ids) + 1):
            prefix = tok.decode(ids[:j], skip_special_tokens=False)
            for eos in (True, False):
                assert data.score(prefix, 1, eos) == source.score(prefix, 1, eos)
            s, f, _ = source.score(prefix, 1, True)
            assert bits[j] == s and (j < dead or not s)
            if f and not s:
                wrong.append(j)
        assert data.first_wrong_box_prefix(tok, ids, 1) == next(iter(wrong), None)
        for eos in (True, False):
            row = ids + ([tok.eos_token_id, tok.pad_token_id] if eos else [])
            result = data.outcome(tok, row, 1)
            assert tuple(result[:3]) == source.score(
                tok.decode(ids, skip_special_tokens=False), 1, eos
            )
            assert result[4] == len(ids) + eos and result[3] == int(not eos)
    bad = tok.encode(r"\boxed{2}", add_special_tokens=False)
    end = [tok.eos_token_id]
    assert data.outcome(tok, bad + end, 1)[5:] == [1, 1, 1]
    assert data.outcome(tok, bad, 1)[5:] == [0, 0, 0]
    assert data.outcome(tok, bad + tok.encode(" ", add_special_tokens=False) + end, 1)[5:] == [
        1,
        0,
        1,
    ]
    assert data.outcome(tok, end * 2, 1)[4] == 1
    tails = [
        "".join(t)
        for t in itertools.product(
            ["", "{", "1", "}", " ", "$", "\\", ")", "!", "\n", "\r", "x", box], repeat=3
        )
    ]
    deaths = 0
    for text in cases + [box + "\\", r"\boxed", r"\boxed{1}" + "\n\t", box + "!!"]:
        if data.is_absorbing_strict(text, 1):
            deaths += 1
            assert not any(source.score(text + s, 1, True)[0] for s in tails)
    assert deaths > 5
    print("PARSER", len(cases), "death_suffixes", deaths * len(tails))


def edges():
    h = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.0001, 0.0001, 0.0],
            [0.51, 0.0001, 0.0, 0.0],
            [0.0, 0.0001, 0.0001, 0.0],
        ],
        dtype=torch.float64,
    )
    r = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 0], [0, 1, 1, 0], [0, 1, 1, 0]])
    args = h, r, torch.tensor([1, 1, 4, 0]), torch.tensor([2, 4, 4, 4]), 2
    for plain, nudged in [("G", "N"), ("B", "BN")]:
        base = rb.coefficients(plain, *args)
        extra = rb.coefficients(nudged, *args) - base
        assert extra.count_nonzero() == 1 and extra[1, 1, 2] == -rb.GAMMA / 32
        assert not base[0, 2:].any() and base[0, 1, 1] == 0
        assert not (
            rb.coefficients(nudged, h, r * 0, *args[2:])
            - rb.coefficients(plain, h, r * 0, *args[2:])
        ).any()
        assert torch.isfinite(rb.surrogate(torch.logit(h), torch.zeros_like(h), base))
    rb.verify_sr_fixture((4, 13, 29), "cpu")
    assert len({rb.philox_key_u32(s, i) for s in study.SEEDS for i in range(3136)}) == 6272


@contextlib.contextmanager
def rejected(error):
    try:
        yield
    except error:
        return
    raise AssertionError("invalid operation accepted")


def recovery():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        cfg = study.config(True)
        assert study.run(root, tiny=True) == 9
        assert study.run(root, tiny=True, resume=True) == 0
        cells = verify.read_cells(root, cfg)
        with study.lease(root), rejected(BlockingIOError), study.lease(root):
            pass
        with rejected(FileExistsError):
            study.publish(root, cfg, cells["base"])
        with rejected(ValueError):
            verify.read_cells(root, {**cfg, "H": 4})
        # Exit without unwinding the lease or cleaning up either side of publication.
        child = """
import json, os, sys
from pathlib import Path
import study_s69 as runner

root = Path(sys.argv[1])
def crash(point):
    if point == sys.argv[2]:
        os._exit(69)

with runner.lease(root):
    runner.publish(root, runner.config(True), json.load(sys.stdin), crash)
"""
        for phase in ("before", "after"):
            target = root / phase
            proc = subprocess.run(
                [sys.executable, "-B", "-c", child, str(target), phase],
                input=study.encode(cells["base"]),
                cwd=HERE,
                check=False,
                timeout=60,
            )
            assert proc.returncode == 69
            with study.lease(target):
                assert bool(verify.read_cells(target, cfg, partial=True)) == (phase == "after")
        manifest = root / "COMMITTED_6912_G.json"
        manifest.unlink()
        assert study.run(root, tiny=True, resume=True) == 1
        x = verify.read_cells(root, cfg)["6912_G"]
        assert x["outcomes"] == cells["6912_G"]["outcomes"]
        blob = root / (json.loads(manifest.read_bytes())["key"] + ".json")
        blob.write_bytes(b"{}")
        with rejected(ValueError):
            study.run(root, tiny=True, resume=True)
        print("RECOVERY 9 committed, 9 skipped, 1 replayed, corruption rejected")


def split():
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        data.stage(Path(tmp))
        tok = data.tokenizer(offline=True)
        train, sealed = (data.load(tok, p, Path(tmp)) for p in ("train", "sealed"))
        assert (
            len(train) == 96 and len(sealed) == 348 and len({r.id for r in train + sealed}) == 444
        )
        print("SPLIT 896 excluded 444 fresh 348 sealed 96 train overlap=0", data.FRESH)


def ns5_veto():
    """Tiny train-only CPU control, using a real backbone projection Jacobian.

    Two random disjoint K=8 groups per prompt per mask. Work counts actual
    reached decisions. No claim about full-model timing or covariance.
    """
    tok = study.TinyTokenizer()
    model = study.tiny_base()
    P, D, K, H, M = 8, 16, 8, 5, 256
    n = P * D
    prompts = [(4,) * (1 + i) for i in range(P) for _ in range(D)]
    keys = [(6911, data.digest(f"train{i}".encode()), j) for i in range(P) for j in range(D)]
    paths, h, _, _ = study.decode(model, tok, prompts, keys, 1, H, absorb=lambda paths, H: [H] * n)
    r, dead = zip(
        *(data.prefix_rewards(tok, ids, 1 + i // D % 2) for i, ids in enumerate(paths)), strict=True
    )
    r = torch.tensor(r)
    dead = torch.tensor(dead)
    assert r.any()
    # Give every row its own identical attention output matrix for the VJP.
    layer = model.model.layers[0].self_attn.o_proj
    bank = layer.weight.detach().expand(n, -1, -1).contiguous().requires_grad_()

    def project(x):
        return torch.bmm(x, bank.mT)

    layer.forward = project
    ids, m = study.left_pad_sequences(prompts, 0, model.device)
    y = torch.tensor(paths)
    ids = torch.cat([ids, y[:, :-1]], 1)
    m = torch.cat([m, torch.ones_like(y[:, :-1])], 1)
    hidden = model.model(
        input_ids=ids, attention_mask=m, position_ids=study.compute_positions(m), use_cache=False
    ).last_hidden_state[:, -H:]
    a, q = rb.project(model.lm_head(hidden), y, 1)
    jac = torch.stack(
        [
            torch.autograd.grad(u.sum(), bank, retain_graph=True)[0].flatten(1)
            for u in torch.cat([a, q], 1).T
        ],
        1,
    ).float()
    rng = np.random.Generator(np.random.PCG64(6998))
    index = torch.from_numpy(rng.random((M, P, D)).argsort(2) + np.arange(P)[None, :, None] * D)
    uniforms = torch.from_numpy(rng.random((M, n, H)))
    stops = torch.where(uniforms < h, torch.arange(H), H).amin(2)
    stop = stops.gather(1, index.reshape(M, n)).flatten()
    idx = index.flatten()
    hazard = h[idx]

    def draws(arm):
        length = dead[idx] if arm == "B" else (stop + 1).clamp_max(H)
        wh, wq, we, wc = rb.coefficients(arm, hazard, r[idx], stop, length, K).unbind(-1)
        da = (wh * hazard + we) * (1 - hazard) - wc * hazard
        c = torch.cat((da, wq), 1).reshape(M * P * 2, K, 2 * H).float() * (M * 2)
        # Sum per-row VJPs without materializing a masks x paths x Jacobian tensor.
        grad = torch.cat(
            [
                torch.einsum("bkt,bktf->bf", v, jac[i])
                for v, i in zip(c.split(128), idx.view(-1, K).split(128), strict=True)
            ]
        )
        updates = grad.reshape(M, P, 2, -1).transpose(1, 2).sum(2).reshape(M * 2, 16, 16)
        work = length.reshape(M, P, 2, K).sum((1, 3)).flatten()
        return updates, work

    b, bwork = draws("B")
    g, gwork = draws("G")
    # Average over all possible choices of the other seven paths analytically.
    wh, wq, _, _ = rb.coefficients("B", h, r, torch.full_like(dead, H), dead, D).unbind(-1)
    coeff = torch.cat([wh * h * (1 - h), wq], 1) * ((K - 1) * D / (K * (D - 1)))
    full = torch.einsum("it,itf->f", coeff.float(), jac).reshape(16, 16)
    target = rb.ns5_bf16(full.bfloat16()).float().flatten()
    assert target.norm() > 0

    def cosine(x):
        u = rb.ns5_bf16(x.bfloat16()).float().flatten(1)
        return torch.nn.functional.cosine_similarity(u, target[None]).mean().item()

    relative_work = bwork.double().mean() / gwork.double().mean()
    ratio = (b.var(0).sum() * relative_work / g.var(0).sum()).item()
    # Resample complete K=8 groups up to a common reached-token budget.
    budget = min(bwork.sum(), gwork.sum())

    def matched(x, work):
        perm = rng.permutation(len(x))
        keep = work[perm].cumsum(0) <= budget
        return cosine(x[perm][keep])

    cb, cg = matched(b, bwork), matched(g, gwork)
    print(
        "TINY_NS5 128x256",
        {"B": cb, "G": cg, "trace_work_ratio": ratio, "token_work": relative_work.item()},
    )
    assert ratio <= 0.80 and cb >= cg


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.set_num_threads(1)
    enumeration()
    edges()
    parser()
    split()
    ns5_veto()
    recovery()
    print("STUDY69_CPU_VETO_PASS")
