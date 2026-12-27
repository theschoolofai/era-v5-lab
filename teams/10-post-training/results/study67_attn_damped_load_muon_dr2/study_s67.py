"""Study 67 native load-scaled Muon screening experiment."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import data_s67 as data
import load_muon_s67 as mu
from data_s67 import SEEDS, sha256_file
from load_muon_s67 import (
    ARMS,
    fused_philox_sr_bf16,
    philox_key_u32_s60,
    sr_bf16_from_u16_s60,
)

HERE = Path(__file__).resolve().parent
RUNNERS = ("data_s67.py", "load_muon_s67.py", "study_s67.py", "verify_s67.py")
PAIRS = [f"{a}-{b}" for a, b in itertools.permutations(ARMS, 2)]
ORDER = [f"{sd}_{arm}" for i, sd in enumerate(SEEDS) for arm in ARMS[i:] + ARMS[:i]]
METRICS = ("code", "math", "L", "K", "D")
RESAMPLES = np.array(list(itertools.product(range(4), repeat=4)))


def code_hashes():
    return {name: sha256_file(HERE / name) for name in RUNNERS}


def log(msg: str) -> None:
    print(f"[S67] {msg}", flush=True)


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def write_sha256sums(out_dir: Path) -> None:
    files = sorted(
        p
        for p in out_dir.iterdir()
        if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(".tmp")
    )
    lines = [f"{sha256_file(p)}  {p.name}\n" for p in files]
    tmp = out_dir / "SHA256SUMS.txt.tmp"
    tmp.write_text("".join(lines))
    tmp.replace(out_dir / "SHA256SUMS.txt")


def load_dr2_bundle(repo_dir: Path, adapter_yaml: Path, device: str) -> Any:
    for rel in (
        "teams/10-post-training/rl-loop",
        "teams/10-post-training/capstone",
        "teams/07-infrastructure",
        "teams/05-architecture",
    ):
        p = str(repo_dir / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
    import team5_adapter as ta

    return ta.build(adapter_yaml, device=device).require_bundle()


def verify_gpu_sr_parity(device: torch.device) -> None:
    """Veto 4 GPU requirement: exact same-word BF16_SR parity between CPU and GPU before Fit #1."""
    if device.type != "cuda" or not mu._HAS_TRITON:
        raise RuntimeError("Fused device parity required")
    u16_cpu = torch.arange(65536, dtype=torch.int32)
    u16_gpu = u16_cpu.to(device)
    fixtures = [
        1.0 + 0.25 * (2.0**-7),
        1.0 - 0.25 * (2.0**-8),
        -1.0 - 0.75 * (2.0**-7),
        -1.0 + 0.75 * (2.0**-8),
        0.125 + 0.5 * (2.0**-10),
        -0.5,
    ]
    for val in fixtures:
        v_cpu = torch.full((65536,), val, dtype=torch.float32)
        v_gpu = v_cpu.to(device)
        out_cpu = sr_bf16_from_u16_s60(v_cpu, u16_cpu).view(torch.int16)
        out_gpu = sr_bf16_from_u16_s60(v_gpu, u16_gpu).cpu().view(torch.int16)
        if not torch.equal(out_cpu, out_gpu):
            raise RuntimeError(f"GPU/CPU BF16_SR parity mismatch on fixture {val}")

    # Also verify fused Triton Philox4x32-10 + BF16_SR matches CPU reference bit-for-bit!
    g_rng = torch.Generator().manual_seed(6604)
    v_rand = torch.randn((8, 64, 64), generator=g_rng, dtype=torch.float32) * 0.5
    v_rand[0, 0, :6] = torch.tensor(fixtures, dtype=torch.float32)
    keys = [philox_key_u32_s60(6711, i) for i in range(8)]
    k0_c = torch.tensor([k[0] for k in keys], dtype=torch.int64)
    k1_c = torch.tensor([k[1] for k in keys], dtype=torch.int64)
    for test_step in (1, 17):
        ref_cpu = fused_philox_sr_bf16(v_rand, k0_c, k1_c, step=test_step).view(
            torch.int16
        )
        got_gpu = (
            fused_philox_sr_bf16(
                v_rand.to(device), k0_c.to(device), k1_c.to(device), step=test_step
            )
            .cpu()
            .view(torch.int16)
        )
        if not torch.equal(ref_cpu, got_gpu):
            diff = int((ref_cpu != got_gpu).sum().item())
            raise RuntimeError(
                f"GPU fused Triton Philox+SR mismatch at step={test_step} vs CPU ref: {diff} words differ"
            )
    log(
        "GPU/CPU BF16_SR + fused Triton Philox same-word parity PASSED (6x65536 + 2x8x64x64)"
    )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def endpoints(totals):
    code, math_nll, drift, kl = [
        totals[k] / totals[f"{k}_tokens"] for k in ("code", "math", "D", "K")
    ]
    if totals["D_tokens"] != totals["K_tokens"]:
        raise ValueError("KL support mismatch")
    return dict(code=code, math=math_nll, L=(code + math_nll) / 2, D=drift, K=kl)


@torch.no_grad()
def evaluate(lm, rows, device, base=None, batch_size=8):
    """Use precisely the same valid positions and unrounded Base hiddens for full-vocabulary KL."""
    start = time.perf_counter()
    totals = {}
    saved = []
    indic = np.zeros((8, 16), dtype=np.int64)
    for source in ("code", "math", "D"):
        items = rows["drift"] if source == "D" else rows["test_by_src"][source]
        total = kl = 0.0
        n = 0
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            if source == "D":
                pad = torch.nn.utils.rnn.pad_sequence
                inp = pad(
                    [torch.tensor(r.input_ids[:-1]) for r in chunk], batch_first=True
                ).to(device)
                tgt = pad(
                    [torch.tensor(r.input_ids[1:]) for r in chunk],
                    batch_first=True,
                    padding_value=-100,
                ).to(device)
                mask = valid = tgt != -100
            else:
                inp, tgt, valid, mask, _ = data.collate_sft_batch(chunk, device)
            if source == "D":
                h, counts = data.routed_hidden(lm, (inp, tgt, valid, mask, valid))
                indic += counts.sum(0)
            else:
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    h = lm.hidden(inp, valid)
            x = h[mask].float()
            y = tgt[mask]
            n += y.numel()
            if source == "D":
                if base is None:
                    saved.append(x.cpu())
                else:
                    ref = base[i // batch_size].to(device)
                    if ref.shape != x.shape:
                        raise ValueError("Unpaired drift positions")
            for j in range(0, len(x), 256):
                sl = slice(j, j + 256)
                lp = F.log_softmax(lm.head(x[sl]).float(), dim=-1)
                total -= float(lp.gather(1, y[sl, None]).double().sum())
                if source == "D" and base is not None:
                    lb = F.log_softmax(lm.head(ref[sl]).float(), dim=-1)
                    kl += float((lb.exp() * (lb - lp)).double().sum())
        totals[source] = total
        totals[source + "_tokens"] = n
        if source == "D":
            totals.update(K=kl, K_tokens=n)
    return dict(
        indic_counts=indic.tolist(),
        passages=len(rows["drift"]),
        totals=totals,
        metrics=endpoints(totals),
        eval_seconds=time.perf_counter() - start,
    ), saved


def check_budget(deadline, remaining=0.0):
    peak = torch.cuda.max_memory_allocated() / 2**30
    if peak > 6.5 or time.time() + remaining + 120 > deadline:
        raise RuntimeError(
            f"Memory or deadline veto, peak={peak}, remaining={remaining}"
        )
    return peak


def check_frozen(lm):
    actual = mu.frozen_all_sha256(lm)
    if actual != mu.FROZEN:
        raise RuntimeError("Frozen hash changed")
    return actual


def coverage(lm, trainables):
    if [n for n, p in trainables] != mu.NAMES or any(
        p.grad is not None for p in lm.parameters() if not p.requires_grad
    ):
        raise ValueError("Allowlist or frozen gradients")
    present = [(n, p.grad) for n, p in trainables if p.grad is not None]
    norms = (
        torch.stack(torch._foreach_norm([g for _, g in present], float("inf")))
        .float()
        .cpu()
    )
    if not torch.isfinite(norms).all():
        raise FloatingPointError("Nonfinite gradients")
    return dict(
        grad_none=sorted(n for n, p in trainables if p.grad is None),
        grad_all_zero=sorted(
            n for (n, _), x in zip(present, norms, strict=True) if x == 0
        ),
        grad_nonzero=sorted(
            n for (n, _), x in zip(present, norms, strict=True) if x > 0
        ),
        frozen_grads=[],
    )


class CoverExperts(torch.overrides.TorchFunctionMode):
    """Route successive tokens to successive pairs, retaining native gate values."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func.__name__ == "topk" and args[0].shape[-1] == 16:
            scores, k = args[:2]
            if k != 2:
                raise ValueError("Expected top two experts")
            choice = (
                torch.arange(scores.numel() // 8, device=scores.device).reshape(
                    *scores.shape[:-1], 2
                )
                % 16
            )
            return torch.return_types.topk((scores.gather(-1, choice), choice))
        return func(*args, **(kwargs or {}))


def rule6(lm, trainables, batch, device):
    """Compare native and instrumented forward/backward before any step."""

    def compare(inputs):
        inp, target, valid, s, prefix = inputs
        paths = {}
        for fast in (False, True):
            torch.manual_seed(SEEDS[0])
            lm.zero_grad(set_to_none=True)
            if fast:
                h, counts = data.routed_hidden(lm, inputs)
            else:
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    h = lm.hidden(inp, valid)
            loss = data.balanced_loss(lm, h, target, s)
            if not torch.isfinite(loss):
                raise FloatingPointError("Coverage loss")
            loss.backward()
            del loss, h
            paths["on" if fast else "off"] = coverage(lm, trainables)
        live = counts.sum(0)
        exposure = mu.exposures(live, int(prefix.sum()), int(s.sum()))
        expected = sorted(n for n, e in zip(mu.NAMES, exposure, strict=True) if e)
        if paths["on"] != paths["off"] or paths["on"]["grad_nonzero"] != expected:
            raise ValueError("Gradient coverage disagrees with masked exposure")
        missing = paths["on"]["grad_none"] + paths["on"]["grad_all_zero"]
        return dict(
            **paths,
            live=live.tolist(),
            prefix=int(prefix.sum()),
            supervised=int(s.sum()),
            explanations={n: "zero masked exposure" for n in missing},
        )

    # Real next-token targets on the native suffix. Only the diagnostic route
    # selection is forced. The model, projections, head and loss remain intact.
    inp, _, valid, _, _ = batch
    mask = valid[:, 1:]
    with CoverExperts():
        full = compare((inp[:, :-1], inp[:, 1:], mask, mask, mask))
    if len(full["on"]["grad_nonzero"]) != 416:
        raise ValueError("All-active coverage")
    log("All-active native backward OFF/ON: 416 nonzero, 0 missing, 0 zero, 0 frozen")
    report = {}
    for arm in ARMS:
        row = report[arm] = compare(batch)
        log(
            f"Coverage {arm} none={len(row['on']['grad_none'])} zero={len(row['on']['grad_all_zero'])}"
        )
    lm.zero_grad(set_to_none=True)
    check_frozen(lm)
    return dict(all_active=full, arms=report, names_sha256=data.digest(mu.NAMES))


def analyze(evals, fits, audits):
    values = {
        a: np.array(
            [[evals[f"{s}_{a}"]["metrics"][m] for m in METRICS] for s in SEEDS],
            dtype=np.float64,
        )
        for a in ARMS
    }
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Invalid metrics")
    means = {a: dict(zip(METRICS, v.mean(axis=0).tolist())) for a, v in values.items()}

    def contrast(diff):
        lo, hi = np.percentile(
            diff[RESAMPLES].mean(axis=1), [2.5, 97.5], axis=0, method="linear"
        )
        return {
            m: dict(
                by_seed=dict(zip(map(str, SEEDS), diff[:, i].tolist())),
                mean=float(diff[:, i].mean()),
                lo=float(lo[i]),
                hi=float(hi[i]),
            )
            for i, m in enumerate(METRICS)
        }

    contrasts = {
        f"{a}-{b}": contrast(values[a] - values[b])
        for a, b in itertools.permutations(ARMS, 2)
    }
    contrasts["(P-U)-(O-B0)"] = contrast(
        (values["P"] - values["U"]) - (values["O"] - values["B0"])
    )

    def dominates(a, b):
        return all(a[m] <= b[m] for m in ("L", "K")) and any(
            a[m] < b[m] for m in ("L", "K")
        )

    pareto = {
        a: {m: v[m] for m in ("L", "K", "D")}
        for a, v in means.items()
        if not any(dominates(r, v) for r in means.values())
    }
    ratios = [
        fits[f"{sd}_P"]["fit_seconds"] / fits[f"{sd}_B0"]["fit_seconds"] for sd in SEEDS
    ]
    ratio = float(np.median(ratios))
    base = contrasts["P-B0"]
    gates = {
        pair: max(contrasts[pair]["L"]["by_seed"].values()) < 0
        and contrasts[pair]["L"]["hi"] < 0
        for pair in ("P-B0", "P-U", "P-C")
    }
    gates.update(
        code=max(base["code"]["by_seed"].values()) < 0,
        math=max(base["math"]["by_seed"].values()) < 0,
        drift=max(base["K"]["by_seed"].values()) <= 0 and base["K"]["hi"] <= 0,
        mean_loss=base["L"]["mean"] <= -0.010,
        matched_K=means["P"]["K"] <= means["C"]["K"],
        time=ratio <= 1.05,
        complete=set(fits) == set(ORDER) and set(evals) == set(ORDER + ["base"]),
        audits=audits is True,
    )
    promote = all(gates.values())
    return dict(
        resamples=len(RESAMPLES),
        means=means,
        contrasts=contrasts,
        pareto=pareto,
        gates=gates,
        median_time_ratio=ratio,
        paired_time_ratios=ratios,
        by_seed={k: ev["metrics"] for k, ev in evals.items()},
        promote=promote,
        winner="P" if promote else "B0",
        decision="opt-in validation only" if promote else "retain B0",
    )


def correlations(train, indic):
    """Across 128 experts, normalize each layer by its own traffic. Average tied ranks."""
    x, y = [mu.load_scores(v)[0].ravel() for v in (train, indic)]

    def ranks(a):
        return np.array([(a < v).sum() + 0.5 * (a == v).sum() for v in a])

    def corr(a, b):
        if not np.ptp(a) or not np.ptp(b):
            return None
        return float(np.corrcoef(a, b)[0, 1])

    return dict(pearson=corr(x, y), spearman=corr(ranks(x), ranks(y)))


def diagnostic(evals, fits):
    indic = {key: ev["indic_counts"] for key, ev in evals.items()}
    traces = {}
    for key, rec in fits.items():
        steps = [
            {
                k: t[k]
                for k in (
                    "step",
                    "live",
                    "prefix",
                    "supervised",
                    "ema",
                    "scores",
                    "active_ids",
                    "quartiles",
                )
            }
            for t in rec["telemetry"]
        ]
        total = np.sum([t["live"] for t in steps], axis=0)
        traces[key] = dict(
            seed=rec["seed"],
            arm=rec["arm"],
            steps=steps,
            sft=total.tolist(),
            vs_base=correlations(total, indic["base"]),
            vs_fit=correlations(total, indic[key]),
        )
    return dict(passages=256, indic=indic, fits=traces)


def train_step(lm, opt, items, device):
    _sync(device)
    started = time.perf_counter()
    lm.zero_grad(set_to_none=True)
    batch = data.collate_sft_batch(items, device)
    _, target, _, s, p = batch
    h, counts = data.routed_hidden(lm, batch)
    loss = data.balanced_loss(lm, h, target, s)
    value = float(loss.detach())
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    del loss, h
    step = opt.step(counts.sum(0), int(p.sum()), int(s.sum()))
    _sync(device)
    return dict(
        step,
        loss=value,
        seconds=time.perf_counter() - started,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30
        if device.type == "cuda"
        else 0.0,
    )


@torch.no_grad()
def reset(lm, trainables, initial):
    lm.zero_grad(set_to_none=True)
    for (_, p), base in zip(trainables, initial, strict=True):
        p.copy_(base)
    return check_frozen(lm)


def fit(lm, trainables, initial, rows, seed, arm, device, deadline):
    before = reset(lm, trainables, initial)
    torch.manual_seed(seed)
    schedule = rows["schedules"][seed]
    seal = data.digest([[r.row_id for r in batch] for batch in schedule])
    if seal != data.EXPECTED_SCHEDULES[str(seed)]:
        raise ValueError("Pairing mismatch")
    torch.cuda.reset_peak_memory_stats()
    opt = mu.Study67MuonOptimizer(trainables, arm=arm, seed=seed)
    telemetry = []
    _sync(device)
    start = time.perf_counter()
    for items in schedule:
        telemetry.append(train_step(lm, opt, items, device))
        peak = check_budget(deadline)
    _sync(device)
    seconds = time.perf_counter() - start
    lm.zero_grad(set_to_none=True)
    after = check_frozen(lm)
    return dict(
        seed=seed,
        arm=arm,
        schedule_sha256=seal,
        completed_steps=len(telemetry),
        fit_seconds=seconds,
        frozen_before=before,
        frozen_after=after,
        frozen_ok=before == after,
        nonfinites=0,
        telemetry=telemetry,
        ns_calls=opt.ns_calls,
        rng_draws=opt.rng_draws,
        peak_allocated_gib=peak,
    )


def coverage_batch(rows, device):
    # Short native suffixes exercise sparse dispatch and both zero and missing gradients.
    from dataclasses import replace

    items = rows["schedules"][SEEDS[0]][0]
    return data.collate_sft_batch(
        [
            replace(
                r, input_ids=r.input_ids[-9:], loss_mask=r.loss_mask[-9:], n_tokens=9
            )
            for r in items
        ],
        device,
    )


def save_progress(out, hashes, keys, saved=None):
    """Fit-boundary restart. Keep Base hidden states private and outside public output."""
    state = out.parent / (out.name + ".resume")
    state.mkdir(exist_ok=True)
    cache = state / "base.pt"
    if saved is not None:
        torch.save(saved, state / "base.tmp")
        (state / "base.tmp").replace(cache)
    files = ["eval_base.json"] + [
        f"{kind}_{key}.json" for key in keys for kind in ("fit", "eval")
    ]
    atomic_write_json(
        state / "progress.json",
        dict(
            code=hashes,
            keys=keys,
            cache=sha256_file(cache),
            files={f: sha256_file(out / f) for f in files},
        ),
    )


def verify_prefix(out, hashes):
    state = out.parent / (out.name + ".resume")
    obj = json.loads((state / "progress.json").read_text())
    keys = obj["keys"]
    cache = state / "base.pt"
    files = ["eval_base.json"] + [
        f"{kind}_{key}.json" for key in keys for kind in ("fit", "eval")
    ]
    if (
        obj["code"] != hashes
        or keys != ORDER[: len(keys)]
        or obj["cache"] != sha256_file(cache)
        or obj["files"] != {f: sha256_file(out / f) for f in files}
    ):
        raise ValueError("Checkpoint seal mismatch")

    return obj


def resume(out, hashes):
    keys = verify_prefix(out, hashes)["keys"]
    cache = out.parent / (out.name + ".resume") / "base.pt"

    def load(kind, keys):
        return {k: json.loads((out / f"{kind}_{k}.json").read_text()) for k in keys}

    return (
        load("eval", ["base"] + keys),
        load("fit", keys),
        torch.load(cache, map_location="cpu", weights_only=True),
    )


def run(args, out):
    started = time.time()
    device = torch.device("cuda")
    check_budget(args.deadline)
    hashes = code_hashes()
    verify_gpu_sr_parity(device)
    if sha256_file(args.ckpt) != data.EXPECTED_CKPT_SHA256:
        raise ValueError("Checkpoint mismatch")
    rows = data.build_study67_data(
        args.a4, args.math, args.heldout, args.heldout_sources, args.tok
    )
    lm = load_dr2_bundle(args.repo, args.adapter, str(device)).model
    trainables, _ = mu.prepare_dr2_study67_model(lm)
    if [p.numel() for _, p in trainables] != mu.NUMEL.tolist():
        raise ValueError("Matrix sizes")
    initial = [p.detach().cpu().clone() for _, p in trainables]
    coverage_report = rule6(lm, trainables, coverage_batch(rows, device), device)
    for arm in ARMS:
        reset(lm, trainables, initial)
        opt = mu.Study67MuonOptimizer(trainables, arm=arm, seed=SEEDS[0])
        train_step(lm, opt, rows["schedules"][SEEDS[0]][0], device)
        del opt
        check_budget(args.deadline)
    reset(lm, trainables, initial)
    if args.resume:
        evals, fits, saved = resume(out, hashes)
    else:
        base, saved = evaluate(lm, rows, device)
        check_frozen(lm)
        atomic_write_json(out / "eval_base.json", base)
        evals, fits = {"base": base}, {}
        save_progress(out, hashes, [], saved)
    check_budget(args.deadline, (24 - len(fits)) * (44 + evals["base"]["eval_seconds"]))
    fitting_start = time.time()
    offset = len(fits)
    for key in ORDER[offset:]:
        sd, arm = key.split("_")
        rec = fit(lm, trainables, initial, rows, int(sd), arm, device, args.deadline)
        atomic_write_json(out / f"fit_{key}.json", rec)
        ev, _ = evaluate(lm, rows, device, saved)
        check_frozen(lm)
        atomic_write_json(out / f"eval_{key}.json", ev)
        fits[key] = rec
        evals[key] = ev
        save_progress(out, hashes, list(fits))
        remaining = (
            (time.time() - fitting_start)
            / (len(fits) - offset)
            * (24 - len(fits))
            * 1.10
        )
        log(
            f"{key} fit={rec['fit_seconds']:.2f}s metrics={ev['metrics']} projected finish with reserve={time.time() + remaining + 120:.0f}"
        )
        check_budget(args.deadline, remaining)
    if code_hashes() != hashes:
        raise RuntimeError("Runner changed")
    path = out / "routing_diagnostic.json"
    atomic_write_json(path, diagnostic(evals, fits))
    summary = dict(
        study=67,
        status="complete",
        n_fits=len(fits),
        n_evals=len(evals),
        fit_order=list(fits),
        code_sha256=hashes,
        sr_parity=True,
        ckpt_sha256=data.EXPECTED_CKPT_SHA256,
        manifest_sha256=rows["manifest_sha256"],
        inputs=rows["inputs"],
        schedule_sha256=rows["schedule_sha256"],
        rule6_grad_coverage=coverage_report,
        routing_sha256=sha256_file(path),
        n_trainable_matrices=len(trainables),
        frozen_sha256=mu.FROZEN,
        wall_seconds=time.time() - started,
        analysis=analyze(evals, fits, True),
    )
    atomic_write_json(out / "run_summary.json", summary)
    write_sha256sums(out)
    from verify_s67 import verify_out_dir

    log(str(verify_out_dir(out)))
    check_budget(args.deadline)
    state = out.parent / (out.name + ".resume")
    for name in ("base.pt", "progress.json"):
        (state / name).unlink()
    state.rmdir()
    log("Study 67 complete")


def main():
    parser = argparse.ArgumentParser()
    for key in (
        "repo",
        "adapter",
        "ckpt",
        "tok",
        "a4",
        "math",
        "heldout",
        "heldout-sources",
        "out-dir",
    ):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) and not args.resume:
        raise ValueError("Require empty output directory")
    try:
        run(args, out)
    except BaseException as exc:
        atomic_write_json(
            out / "run_summary.json",
            dict(study=67, status="aborted", reason=type(exc).__name__),
        )
        write_sha256sums(out)
        raise


if __name__ == "__main__":
    main()
