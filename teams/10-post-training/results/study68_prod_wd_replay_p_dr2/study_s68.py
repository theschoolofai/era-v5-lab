"""Study 68 native load-scaled Muon screening experiment."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import data_s68 as data
import load_muon_s68 as mu
import numpy as np
import torch
import torch.nn.functional as F
from data_s68 import SEEDS, sha256_file
from load_muon_s68 import (
    ARMS,
    fused_philox_sr_bf16,
    philox_key_u32_s60,
    sr_bf16_from_u16_s60,
)

HERE = Path(__file__).resolve().parent
RUNNERS = ("data_s68.py", "load_muon_s68.py", "study_s68.py", "verify_s68.py")


def arm_order(seed):
    order = np.random.default_rng(seed).permutation(ARMS).tolist()
    i, j = order.index("PR"), order.index("CR")
    if i > j:
        order[i], order[j] = order[j], order[i]
    return order


ORDER = [f"{sd}_{arm}" for sd in SEEDS for arm in arm_order(sd)]
METRICS = ("code", "math", "L", "K", "D")
RESAMPLES = np.array(list(itertools.product(range(4), repeat=4)))


def code_hashes():
    return {name: sha256_file(HERE / name) for name in RUNNERS}


def log(msg: str) -> None:
    print(f"[S68] {msg}", flush=True)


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

    bundle = ta.build(adapter_yaml, device=device).require_bundle()
    if (
        bundle.manifest["checkpoint"]["sha256"] != data.EXPECTED_CKPT_SHA256
        or bundle.special["bos_id_g5"] != data.BOS
        or bundle.spec["vocab_size"] != data.VOCAB
    ):
        raise ValueError("Native bundle identity")
    return bundle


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
    keys = [philox_key_u32_s60(6811, i) for i in range(8)]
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
    return {
        "code": code,
        "math": math_nll,
        "L": (code + math_nll) / 2,
        "D": drift,
        "K": kl,
    }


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
    return {
        "indic_counts": indic.tolist(),
        "passages": len(rows["drift"]),
        "totals": totals,
        "metrics": endpoints(totals),
        "eval_seconds": time.perf_counter() - start,
    }, saved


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
    return {
        "grad_none": sorted(n for n, p in trainables if p.grad is None),
        "grad_all_zero": sorted(
            n for (n, _), x in zip(present, norms, strict=True) if x == 0
        ),
        "grad_nonzero": sorted(
            n for (n, _), x in zip(present, norms, strict=True) if x > 0
        ),
        "frozen_grads": [],
    }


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


def rule6(lm, trainables, batch, device, replay_batch):
    """Compare native and instrumented forward/backward before any step."""

    def compare(inputs, arm=None):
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
            chat_ce = data.stream_ce(lm, h, target, s)
            c = int(s.sum())
            loss = chat_ce / c
            if arm is not None:
                ri, rt, rv, rs, _ = replay_batch
                if fast:
                    rh, rep = data.routed_hidden(lm, replay_batch)
                else:
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        rh = lm.hidden(ri, rv)
                r = int(rs.sum())
                rep_ce = data.stream_ce(lm, rh, rt, rs)
                rep_ce.retain_grad()
                loss = data.objective(chat_ce, rep_ce, c, r, arm in mu.REPLAY)
            if not torch.isfinite(loss):
                raise FloatingPointError("Coverage loss")
            loss.backward()
            if arm is not None:
                if rep_ce.grad is None or (
                    arm not in mu.REPLAY and rep_ce.grad.item() != 0
                ):
                    raise ValueError("Dummy branch gradient")
                del rh, rep_ce
            del loss, h, chat_ce
            paths["on" if fast else "off"] = coverage(lm, trainables)
        live = counts.sum(0)
        extra = 0
        if arm in mu.REPLAY:
            live += rep.sum(0)
            extra = r
        exposure = mu.exposures(live, int(prefix.sum()) + extra, c + extra)
        expected = sorted(n for n, e in zip(mu.NAMES, exposure, strict=True) if e)
        if paths["on"] != paths["off"] or paths["on"]["grad_nonzero"] != expected:
            raise ValueError("Gradient coverage disagrees with masked exposure")
        missing = paths["on"]["grad_none"] + paths["on"]["grad_all_zero"]
        return dict(
            **paths,
            live=live.tolist(),
            prefix=int(prefix.sum()) + extra,
            supervised=c + extra,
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
        row = report[arm] = compare(batch, arm)
        log(
            f"Coverage {arm} none={len(row['on']['grad_none'])} zero={len(row['on']['grad_all_zero'])}"
        )
    lm.zero_grad(set_to_none=True)
    check_frozen(lm)
    return {"all_active": full, "arms": report, "names_sha256": data.digest(mu.NAMES)}


def coverage_replay(draws, device):
    # Limit the diagnostic to one fresh prefix even on an early sampled EOS.
    n = min(8, draws[0].index(data.EOS, 1)) if data.EOS in draws[0][1:] else 8
    return data.collate_sft_batch(data.slice_shard(draws, SEEDS[0], [n])[0], device)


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
        draws = diff[RESAMPLES].mean(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0, method="linear")
        return {
            m: {
                "draws": draws[:, i].tolist(),
                "by_seed": dict(zip(map(str, SEEDS), diff[:, i].tolist())),
                "mean": float(diff[:, i].mean()),
                "lo": float(lo[i]),
                "hi": float(hi[i]),
            }
            for i, m in enumerate(METRICS)
        }

    contrasts = {
        f"{a}-{b}": contrast(values[a] - values[b])
        for a, b in itertools.permutations(ARMS, 2)
    }
    interaction = "(PR-BR)-(P0-B0)"
    contrasts[interaction] = contrast(
        (values["PR"] - values["BR"]) - (values["P0"] - values["B0"])
    )
    ratios = [
        fits[f"{s}_PR"]["fit_seconds"] / fits[f"{s}_BR"]["fit_seconds"] for s in SEEDS
    ]
    median = float(np.median(ratios))
    gates = {
        "complete": set(fits) == set(ORDER) and set(evals) == set(ORDER + ["base"]),
        "audits": audits is True,
        "time": median <= 1.10,
    }
    for pair in ("PR-BR", "PR-CR"):
        d = contrasts[pair]
        gates[pair] = (
            all(
                max(d[m]["by_seed"].values()) < 0 and d[m]["hi"] < 0 for m in ("L", "K")
            )
            and d["L"]["mean"] <= -0.01
            and d["K"]["mean"] <= -0.001
            and d["code"]["mean"] < 0
            and d["math"]["mean"] < 0
            and d["D"]["mean"] <= 0.01
        )
    for pair in ("P0-B0", "PR-P0", "PR-PT"):
        gates[pair] = all(
            contrasts[pair][m]["mean"] <= 0
            if pair == "PR-PT"
            else contrasts[pair][m]["mean"] < 0
            for m in ("L", "K")
        )
    return {
        "resamples": 256,
        "means": means,
        "contrasts": contrasts,
        "gates": gates,
        "by_seed": {k: e["metrics"] for k, e in evals.items()},
        "paired_time_ratios": ratios,
        "median_time_ratio": median,
        "synergy": all(contrasts[interaction][m]["hi"] < 0 for m in ("L", "K")),
        "promote": all(gates.values()),
        "scope": "opt-in DR3 screening only",
    }


def stream(lm, rows, device, *, detail=False):
    inputs = data.collate_sft_batch(rows, device)
    _, target, _, s, p = inputs
    h, counts = data.routed_hidden(lm, inputs, detail=detail)
    ce = data.stream_ce(lm, h, target, s)
    n = int(s.sum())
    if n != sum(row.n_trained for row in rows):
        raise ValueError("Shifted label mismatch")
    totals = tuple(x.sum(0) for x in counts) if detail else counts.sum(0)
    return ce, totals, int(p.sum()), n


def train_step(lm, opt, chat, replay, device, target=None):
    _sync(device)
    start = time.perf_counter()
    lm.zero_grad(set_to_none=True)
    chat_ce, (pre, labels), p, c = stream(lm, chat, device, detail=True)
    live = np.concatenate((pre[:-1], labels[-1:]))
    # Two independent graphs ensure no cross-row attention. OFF executes both backwards.
    if replay:
        rep_ce, hits, rp, r = stream(lm, replay, device)
        if rp != r:
            raise ValueError("Replay prefix mask")
    else:
        rep_ce, hits, r = chat_ce.new_zeros(()), np.zeros_like(live), 0
    loss = data.objective(chat_ce, rep_ce, c, r, opt.arm in mu.REPLAY)
    value, cc, rc = torch.stack([loss, chat_ce, rep_ce]).detach().tolist()
    if not all(map(math.isfinite, (value, cc, rc))):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    del loss, chat_ce, rep_ce
    step = opt.step(live, hits, p, c, r, target)
    _sync(device)
    return dict(
        step,
        loss=value,
        chat_ce=cc,
        replay_ce=rc,
        chat_prefix=pre.tolist(),
        chat_labels=labels.tolist(),
        replay=hits.tolist(),
        prefix=p,
        C=c,
        R=r,
        chat_record=data.chat_record(chat),
        replay_sha256=data.replay_record(replay),
        seconds=time.perf_counter() - start,
    )


@torch.no_grad()
def reset(lm, trainables, initial):
    lm.zero_grad(set_to_none=True)
    for (_, p), base in zip(trainables, initial, strict=True):
        p.copy_(base)
    return check_frozen(lm)


def fit(lm, trainables, initial, rows, replay, seed, arm, device, deadline, targets):
    before = reset(lm, trainables, initial)
    torch.manual_seed(seed)
    opt = mu.Study68MuonOptimizer(trainables, arm=arm, seed=seed)
    schedule = rows["schedules"][seed]
    telemetry = []
    _sync(device)
    start = time.perf_counter()
    for i, (items, extra) in enumerate(zip(schedule, replay, strict=True)):
        target = targets[i] if arm == "CR" else None
        telemetry.append(train_step(lm, opt, items, extra, device, target))
        check_budget(deadline)
    seconds = time.perf_counter() - start
    lm.zero_grad(set_to_none=True)
    seal = data.digest([t["chat_record"] for t in telemetry])
    if seal != data.EXPECTED_SCHEDULES[str(seed)]:
        raise ValueError("Changed schedule")
    return {
        "seed": seed,
        "arm": arm,
        "schedule_sha256": seal,
        "completed_steps": len(telemetry),
        "fit_seconds": seconds,
        "frozen_before": before,
        "frozen_after": check_frozen(lm),
        "telemetry": telemetry,
    }


def run(args, out):
    from verify_s68 import check_manifest, check_rule6, check_steps, verify_out_dir

    started = time.time()
    device = torch.device("cuda")
    check_budget(args.deadline)
    hashes = code_hashes()
    verify_gpu_sr_parity(device)
    if sha256_file(args.ckpt) != data.EXPECTED_CKPT_SHA256:
        raise ValueError("Checkpoint mismatch")
    rows = data.build_study68_data(
        args.a4, args.math, args.heldout, args.heldout_sources, args.tok
    )
    lm = load_dr2_bundle(args.repo, args.adapter, str(device)).model
    trainables, _ = mu.prepare_dr2_study68_model(lm)
    if [p.numel() for _, p in trainables] != mu.NUMEL.tolist():
        raise ValueError("Trainable sizes")
    initial = [p.detach().clone() for _, p in trainables]
    reset(lm, trainables, initial)
    draws = data.draw_rows(lm, device, tick=lambda: check_budget(args.deadline))
    check_frozen(lm)
    if not all(
        torch.equal(p, x) for (_, p), x in zip(trainables, initial, strict=True)
    ):
        raise ValueError("Base weights changed during sampling")
    coverage_report = rule6(
        lm,
        trainables,
        coverage_batch(rows, device),
        device,
        coverage_replay(draws, device),
    )
    check_rule6(coverage_report)
    manifest, replays = data.plan_replay(rows["schedules"], draws)
    check_manifest(manifest)
    path = out / "replay_manifest.json"
    atomic_write_json(path, manifest)
    # Compile and check every policy before timing. No warmup state enters a fit.
    primary = None
    for arm in ARMS:
        reset(lm, trainables, initial)
        torch.manual_seed(SEEDS[0])
        opt = mu.Study68MuonOptimizer(trainables, arm=arm, seed=SEEDS[0])
        step = train_step(
            lm,
            opt,
            rows["schedules"][SEEDS[0]][0],
            replays[SEEDS[0]][0],
            device,
            primary if arm == "CR" else None,
        )
        if arm == "PR":
            primary = step["proposed"]
        del opt
        check_budget(args.deadline)
    reset(lm, trainables, initial)
    base, saved = evaluate(lm, rows, device)
    check_frozen(lm)
    base.update(key="base", step=0)
    atomic_write_json(out / "eval_base.json", base)
    evals, fits, targets = {"base": base}, {}, {}
    fitting_start = time.time()
    for key in ORDER:
        sd, arm = key.split("_")
        rec = fit(
            lm,
            trainables,
            initial,
            rows,
            replays[int(sd)],
            int(sd),
            arm,
            device,
            args.deadline,
            targets.get(sd),
        )
        check_steps(rec, manifest["shards"][sd], targets.get(sd))
        if arm == "PR":
            targets[sd] = [t["proposed"] for t in rec["telemetry"]]
        atomic_write_json(out / f"fit_{key}.json", rec)
        ev, _ = evaluate(lm, rows, device, saved)
        check_frozen(lm)
        ev.update(key=key, step=128)
        atomic_write_json(out / f"eval_{key}.json", ev)
        evals[key] = ev
        fits[key] = {"fit_seconds": rec["fit_seconds"]}
        remaining = (time.time() - fitting_start) / len(fits) * (24 - len(fits)) * 1.10
        log(
            f"{key} fit={rec['fit_seconds']:.2f}s metrics={ev['metrics']} remaining={remaining:.1f}s"
        )
        check_budget(args.deadline, remaining)
    if hashes != code_hashes():
        raise ValueError("Runner changed")
    summary = {
        "study": 68,
        "status": "complete",
        "n_fits": len(fits),
        "n_evals": len(evals),
        "fit_order": list(fits),
        "code_sha256": hashes,
        "sr_parity": True,
        "ckpt_sha256": data.EXPECTED_CKPT_SHA256,
        "manifest_sha256": rows["manifest_sha256"],
        "replay_manifest_sha256": sha256_file(path),
        "inputs": rows["inputs"],
        "schedule_sha256": rows["schedule_sha256"],
        "rule6_grad_coverage": coverage_report,
        "n_trainable_matrices": len(trainables),
        "frozen_sha256": mu.FROZEN,
        "wall_seconds": time.time() - started,
        "analysis": analyze(evals, fits, True),
    }
    atomic_write_json(out / "run_summary.json", summary)
    write_sha256sums(out)
    log(str(verify_out_dir(out)))
    check_budget(args.deadline)


def smoke_tiny():
    torch.set_num_threads(1)
    torch.manual_seed(68)
    live = np.ones((8, 16), dtype=int)
    ref = {}
    for arm in ARMS:
        pairs = [
            (mu.NAMES[i], torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16)))
            for i in (0, 4, 7)
        ]
        opt = mu.Study68MuonOptimizer(pairs, arm=arm, seed=SEEDS[0], tiny=True)
        for i in range(3):
            for _, p in pairs:
                p.grad = torch.eye(4, dtype=torch.bfloat16)
            row = opt.step(
                live,
                live if i < 2 else live * 0,
                8,
                8,
                8 if i < 2 else 0,
                ref[i] if arm == "CR" else None,
            )
            if arm == "PR":
                ref[i] = row["proposed"]
    log("STUDY68_SMOKE_TINY_PASS")


def main():
    if sys.argv[1:] == ["--smoke-tiny"]:
        return smoke_tiny()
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
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()) or not math.isfinite(args.deadline):
        raise ValueError("Require empty output and finite deadline")
    try:
        run(args, out)
    except BaseException as exc:
        atomic_write_json(
            out / "run_summary.json",
            {"study": 68, "status": "aborted", "reason": type(exc).__name__},
        )
        write_sha256sums(out)
        raise


if __name__ == "__main__":
    main()
