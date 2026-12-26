"""Native DR2 full-epoch Study 73. No network services required."""

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import data_s73 as data
import eval_s73 as ev
import muon_s73 as mu
from data_s73 import ROOT, SEEDS, J, check, encode, file_sha

GRID = (61, 122, 183, 243)
ORDER = [(s, a) for s in SEEDS for a in (mu.ARMS if s == 7311 else mu.ARMS[::-1])]
PROGRAM = ("data_s73.py", "eval_s73.py", "muon_s73.py", "study_s73.py", "verify_s73.py")


def signature():
    return J([data.CONTENT] + [file_sha(ROOT / p) for p in PROGRAM])


def atomic(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        f.write(encode(record))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def save_cell(out, key, body, tag, crash=False):
    file = out / (key + ".json")
    atomic(file, body)
    if crash:
        raise InterruptedError(key)
    atomic(
        out / ("COMMITTED_" + key + ".json"),
        {"key": key, "sha": file_sha(file), "tag": tag},
    )


def read_cell(out, key, tag):
    marker = out / ("COMMITTED_" + key + ".json")
    if not marker.exists():
        return None
    file = out / (key + ".json")
    check(
        json.loads(marker.read_bytes())
        == {"key": key, "sha": file_sha(file), "tag": tag},
        "invalid receipt " + key,
    )
    return json.loads(file.read_bytes())


class Routes(torch.overrides.TorchFunctionMode):
    def __init__(self, force=False):
        super().__init__()
        self.ids = []
        self.force = force

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func.__name__ == "topk" and args[0].shape[-1] == 16:
            scores, k = args[:2]
            check(k == 2, "top two")
            if self.force:
                choice = (
                    torch.arange(scores.numel() // 8, device=scores.device).reshape(
                        *scores.shape[:-1], 2
                    )
                    % 16
                )
                result = torch.return_types.topk((scores.gather(-1, choice), choice))
            else:
                result = func(*args, **(kwargs or {}))
            self.ids.append(result.indices.detach())
            return result
        return func(*args, **(kwargs or {}))


def backward(lm, rows, device, denom, force=False):
    counts = torch.zeros((8, 16), device=device, dtype=torch.long)
    total = torch.zeros((), device=device)
    for batch in ev.chunks(rows):
        x, y, valid, mask, causal = ev.collate(batch, device)
        check(x.numel() <= 1024, "training microbatch")
        with (
            Routes(force) as traffic,
            torch.autocast(torch.device(device).type, dtype=torch.bfloat16),
        ):
            h = lm.hidden(x, valid)
        check(len(traffic.ids) == 8, "missing routes")
        idx = torch.stack(traffic.ids).reshape(8, -1)
        weights = (
            torch.stack([causal] * 7 + [mask]).reshape(8, -1).repeat_interleave(2, 1)
        )
        counts.scatter_add_(1, idx, weights.long())
        selected = h[mask].float()
        targets = y[mask]
        # Free each vocabulary graph before creating the next. Backpropagate
        # through the trunk exactly once per microbatch.
        leaf = selected.detach().requires_grad_()
        for chunk, labels in zip(leaf.split(256), targets.split(256)):
            loss = (
                F.cross_entropy(lm.head(chunk).float(), labels, reduction="sum") / denom
            )
            total += loss.detach()
            loss.backward()
        selected.backward(leaf.grad)
    return counts.cpu().numpy(), float(total)


def train_step(lm, opt, chat, replay, device, force=False):
    lm.zero_grad(set_to_none=True)
    n = sum(sum(r["loss_mask"][1:]) for r in chat)
    extra = sum(len(x) - 1 for x in replay) if opt.arm in mu.REPLAY else 0
    c, loss = backward(lm, chat, device, n + extra, force)
    r = np.zeros_like(c)
    if extra:
        r, term = backward(lm, list(map(ev.sequence, replay)), device, n + extra, force)
        loss += term
    check(
        np.all(
            c.sum(1)
            == [2 * sum(max(np.nonzero(x["loss_mask"])[0]) for x in chat)] * 7 + [2 * n]
        )
        and np.all(r.sum(1) == 2 * extra)
        and math.isfinite(loss),
        "support",
    )
    trace = opt.step(c, r)
    lm.zero_grad(set_to_none=True)
    return dict(trace, loss=loss, n=n, extra=extra)


def restore(train, weights):
    with torch.no_grad():
        torch._foreach_copy_([p for _, p in train], weights)


def snapshot(train):
    return [p.detach().to("cpu", copy=True) for _, p in train]


def bisect(left, right, probe):
    lo, hi = left, right
    check(lo[1] > 5.55 >= hi[1] and hi[0] - lo[0] <= 61, "grid interval")
    probes = []
    while hi[0] - lo[0] > 1:
        step = (hi[0] + lo[0]) // 2
        point = [step, probe(step)]
        check(math.isfinite(point[1]), "probe")
        probes.append(point)
        if point[1] <= 5.55:
            hi = point
        else:
            lo = point
    check(len(probes) <= 6, "probe cap")
    return {
        "left": lo,
        "right": hi,
        "probes": probes,
        "overshoot": 5.55 - hi[1],
        "miss": hi[1] < 5.54,
    }


class Budget:
    def __init__(self, deadline, cells=8):
        self.deadline = deadline
        self.left = {"step": 243 * cells, "probe": 6 * cells, "suite": 5 * cells + 2}
        self.rates = {"step": 440 / 243, "probe": 32, "suite": 238}
        self.elapsed = dict.fromkeys(self.left, 0.0)
        self.done = dict.fromkeys(self.left, 0)

    def record(self, kind, seconds):
        self.left[kind] -= 1
        self.elapsed[kind] += seconds
        self.done[kind] += 1
        if time.time() >= self.deadline:
            raise TimeoutError("work deadline")
        if kind == "suite":
            self.forecast()

    def forecast(self):
        remaining = sum(
            n * (self.elapsed[k] / self.done[k] if self.done[k] else self.rates[k])
            for k, n in self.left.items()
        )
        print("FORECAST", round(remaining), self.left, flush=True)
        if time.time() + remaining + 90 >= self.deadline:
            raise TimeoutError("projection exceeds work window")


def timed(budget, kind, fn):
    start = time.monotonic()
    x = fn()
    budget.record(kind, time.monotonic() - start)
    return x


def fit(evaluator, initial, seed, arm, scratch, budget, w0, grid=GRID):
    train = evaluator.train
    restore(train, initial)
    torch.manual_seed(seed)
    lm = evaluator.lm
    opt = mu.Muon(train, seed, arm, tiny=grid != GRID)
    d = evaluator.d
    plan = d["plans"][str(seed)]
    scores = {}
    trace = []
    matched = None
    prev = [0, w0]
    elapsed = 0.0
    hashes = {}

    def load(t):
        path = scratch / f"{t}.pt"
        check(file_sha(path) == hashes[t], "snapshot hash")
        restore(train, torch.load(path, map_location="cpu", weights_only=True))

    for t in range(1, grid[-1] + 1):
        start = time.monotonic()
        rows = [d["train"][i] for i in plan["chat"][t - 1]]
        trace.append(train_step(lm, opt, rows, plan["replay"][t - 1], evaluator.dev))
        if matched is None:
            path = scratch / f"{t}.pt"
            torch.save(snapshot(train), path)
            hashes[t] = file_sha(path)
        duration = time.monotonic() - start
        elapsed += duration
        budget.record("step", duration)
        if grid == GRID and t == 5 and budget.done["step"] == 5:
            budget.forecast()
        if t not in grid:
            continue
        dev = evaluator.development()
        grid_nll = sum(dev) / evaluator.n_dev
        dev_seconds = time.monotonic() - start - duration
        crossing = None
        if matched is None and prev[1] > 5.55 >= grid_nll:

            def probe(j):
                load(j)
                return timed(budget, "probe", evaluator.probe)

            matched = bisect(prev, [t, grid_nll], probe)
            budget.left["probe"] -= 6 - len(matched["probes"])
            crossing = matched["right"][0]
            matched.update(
                tokens=sum(x["n"] + x["extra"] for x in trace[:crossing]), step=crossing
            )
            load(t)
        # Only dev is consulted for the bracket, before any suite in this interval.
        start = time.monotonic()
        scores[str(t)] = evaluator.suite(str(t), dev)
        budget.record("suite", time.monotonic() - start + dev_seconds)
        if crossing is not None:
            if crossing == t:
                scores["matched"] = scores[str(t)]
                budget.left["suite"] -= 1
            else:
                load(crossing)
                scores["matched"] = timed(
                    budget, "suite", lambda: evaluator.suite("matched")
                )
                load(t)
        for step in hashes:
            (scratch / f"{step}.pt").unlink()
        hashes.clear()
        prev = [t, grid_nll]
        print("SCORE", seed, arm, t, grid_nll, flush=True)
        if grid == GRID:
            check(mu.frozen_all_sha256(lm) == mu.FROZEN, "frozen")
            check(torch.cuda.max_memory_allocated() <= 5 * 2**30, "peak memory")
    if matched is None:
        matched = {"miss": True, "step": None, "probes": []}
        budget.left["probe"] -= 6
        budget.left["suite"] -= 1
    return {
        "seed": seed,
        "arm": arm,
        "trace": trace,
        "seconds": elapsed,
        "scores": scores,
        "match": matched,
        "frozen": mu.frozen_all_sha256(lm),
    }


def startup(evmodel, device):
    """Exercise full shapes before the Base suite. Keep pristine weights on CPU."""
    lm = evmodel.lm
    original = snapshot([(n, p) for n, p in lm.named_parameters() if n in mu.NAMES])
    ids = torch.randint(
        256, 100000, (2049,), generator=torch.Generator().manual_seed(73)
    ).tolist()
    scoring = [ev.sequence(ids)]
    base_ref = []
    ev.score_rows(lm, scoring, device, save=base_ref)
    train, _ = mu.prepare(lm)
    initial = snapshot(train)
    opt = mu.Muon(train, 7311, "PR")
    # Synthetic data only. The second backward runs with all momentum resident.
    for _ in range(2):
        record = train_step(
            lm, opt, [ev.sequence(ids[:1025])], [ids[1024:]], device, True
        )
        check(
            record["n"] == record["extra"] == 1024
            and record["active"] == len(opt.state) == 416
            and all(v.dtype == torch.bfloat16 for v in opt.state.values())
            and all(
                not torch.equal(p.detach().cpu(), w)
                for (_, p), w in zip(train, initial)
            ),
            "startup movement",
        )
    ev.score_rows(lm, scoring, device, ref=base_ref)
    restore(train, initial)
    with torch.no_grad():
        x = torch.randn((256, 512), device=device)
        check(
            ev.losses(lm, x, torch.zeros(256, dtype=torch.long, device=device), x)[:, 1]
            .abs()
            .max()
            == 0,
            "self KL",
        )
        with ev.expanded(train):
            prompts = sorted(
                map(data.prefix, data.panels(evmodel.d["dev"])["45"]), key=len
            )[-8:]
            ev.greedy_many(evmodel.b, prompts, 2, cache_steps=1536)
            ev.score_rows(lm, scoring, device, False)
    words = mu.parity(device)
    peak = torch.cuda.max_memory_allocated()
    check(
        peak <= 5 * 2**30 and mu.frozen_all_sha256(lm) == mu.FROZEN,
        "startup peak or frozen",
    )
    evmodel.cache_reference("indic", evmodel.indic)
    for (_, p), w in zip(train, original, strict=True):
        p.data = w.to(device)
    return {
        "peak": peak,
        "active": record["active"],
        "self_kl": 0,
        "words": words,
    }


def run(out, resume, deadline):
    d = data.load()
    check(
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported(including_emulation=False),
        "native accelerator required",
    )
    tag = signature()
    out.mkdir(parents=True, exist_ok=True)
    if not resume:
        check(not list(out.glob("COMMITTED*")), "use --resume")
    remaining = [(s, a) for s, a in ORDER if read_cell(out, f"{s}_{a}", tag) is None]
    budget = Budget(deadline, len(remaining))
    b = data.native("cuda")
    e = ev.Evaluator(b, d)
    e.n_dev = 168892
    gates = startup(e, "cuda")
    atomic(out / "startup.json", dict(gates, tag=tag, manifest=data.CONTENT))
    base = read_cell(out, "Base", tag)
    if base is None:
        base = timed(budget, "suite", lambda: e.suite("Base"))
        save_cell(out, "Base", base, tag)
    else:
        e.base = base["raw"]
        e.cache_reference("docs", e.windows)
        budget.left["suite"] -= 1
    m = base["metrics"]
    check(
        abs(m["bpb"] - 2.056086) <= 0.001
        and abs(m["eval_nll"] - 5.732080) <= 0.001
        and m["cl32"] == 0,
        "Base parity",
    )
    e.train, _ = mu.prepare(e.lm)
    initial = snapshot(e.train)
    budget.forecast()
    w0 = read_cell(out, "W0", tag)
    if w0 is None:
        w0 = timed(budget, "suite", lambda: e.suite("W0"))
        check(abs(w0["metrics"]["indic_K"]) <= 1.0e-10, "W0 KL")
        save_cell(out, "W0", w0, tag)
    else:
        budget.left["suite"] -= 1
    for seed, arm in remaining:
        with tempfile.TemporaryDirectory(dir=out.parent, prefix="roll73_") as directory:
            body = fit(
                e,
                initial,
                seed,
                arm,
                Path(directory),
                budget,
                w0["metrics"]["eval_nll"],
            )
            save_cell(out, f"{seed}_{arm}", body, tag)
            print("COMMITTED", seed, arm, flush=True)
    print("STUDY73_RUN_COMPLETE", flush=True)


class Tiny(torch.nn.Module):
    """Small differentiable fixture with eight observed top-two operations."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(32, 8)
        self.head = torch.nn.Linear(8, 32)
        self.requires_grad_(False)
        self.q = torch.nn.Linear(8, 8, bias=False).bfloat16()

    def hidden(self, ids, valid):
        x = self.embed(ids)
        for _ in range(8):
            y = self.q(x)
            v = torch.cat((y, -y), -1).topk(2, -1).values
            x = x + 0.01 * y + v.mean(-1, keepdim=True) * 0.01
        return x


class MiniEval:
    def __init__(self):
        self.lm = Tiny()
        self.dev = "cpu"
        self.train = [(mu.NAMES[0], self.lm.q.weight)]
        self.n_dev = 4
        self.rows = [ev.sequence([1, 2, 3, 4, 5])]
        self.d = {
            "train": self.rows,
            "plans": {
                str(s): {"chat": [[0]] * 3, "replay": [[[7, 8, 9]]] * 2 + [[]]}
                for s in SEEDS
            },
        }

    def development(self):
        with ev.expanded(self.train):
            return [ev.score_rows(self.lm, self.rows, "cpu", False)[0][0]]

    def probe(self):
        return sum(self.development()) / 4

    def suite(self, name, dev=None):
        return {"dev": dev or self.development(), "weight": mu.bits(self.lm.q.weight)}


def tiny(out, resume=False, fault=None):
    torch.manual_seed(7300)
    e = MiniEval()
    initial = snapshot(e.train)
    tag = "tiny73"
    budget = Budget(float("inf"))
    results = {}
    for s, a in ORDER:
        key = f"{s}_{a}"
        body = read_cell(out, key, tag)
        if body is not None:
            check(resume, "tiny resume")
        else:
            out.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                body = fit(e, initial, s, a, Path(tmp), budget, e.probe(), grid=(1, 3))
            save_cell(out, key, body, tag, crash=key == fault)
        results[key] = {k: v for k, v in body.items() if k != "seconds"}
    return J(results)


def smoke():
    d = data.load()
    b = data.native()
    lm = b.model
    lm.eval()
    example = ev.sequence([130725, 12, 33, 36])
    v = ev.score_rows(lm, [example], "cpu")
    check(v[0][0] > 0, "base loss")
    train, _ = mu.prepare(lm)
    h = []
    ev.score_rows(lm, [example], "cpu", save=h)
    check(ev.score_rows(lm, [example], "cpu", ref=h)[0][1] == 0, "self KL")
    with ev.expanded(train):
        dev = ev.score_rows(lm, [example], "cpu", False)
        prompt = data.prefix(min(d["dev"], key=lambda r: r["prompt_len"]))
        ev.flags(b, prompt, ev.greedy_many(b, [prompt], 2)[0])
    c, loss = backward(lm, [example], "cpu", 3)
    check(
        c.sum() == 48 and math.isfinite(loss) and mu.frozen_all_sha256(lm) == mu.FROZEN,
        "native backward",
    )
    print("STUDY73_NATIVE_SMOKE_PASS", v, dev, loss)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        gold = tiny(root / "gold")
        try:
            tiny(root / "retry", fault="7311_BR")
        except InterruptedError:
            pass
        else:
            raise AssertionError("crash not reached")
        check(gold == tiny(root / "retry", True), "resume parity")
        print("STUDY73_SELF_TEST_PASS", gold)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    p.add_argument("--persist-dir", type=Path)
    p.add_argument("--deadline", type=float, default=float("inf"))
    modes = p.add_mutually_exclusive_group()
    for opt in ("tiny", "smoke", "self-test"):
        modes.add_argument("--" + opt, action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.smoke:
        smoke()
    elif a.tiny:
        if a.persist_dir:
            print(tiny(a.persist_dir, a.resume))
        else:
            self_test()
    else:
        run(a.persist_dir or ROOT / "out", a.resume, a.deadline)
