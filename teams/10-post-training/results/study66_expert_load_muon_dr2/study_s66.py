"""Study 66 native load-scaled Muon screening experiment."""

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

import data_s66 as data
import load_muon_s66 as mu
from data_s66 import SEEDS, sha256_file
from load_muon_s66 import (
    ARMS,
    fused_philox_sr_bf16,
    philox_key_u32_s60,
    sr_bf16_from_u16_s60,
)

HERE = Path(__file__).resolve().parent
RUNNERS = ("data_s66.py", "load_muon_s66.py", "study_s66.py", "verify_s66.py")
PAIRS = [
    "G-B0",
    "E-B0",
    "G-E",
    "F-B0",
    "F-R",
    "R-B0",
    "O-F",
    "O-B0",
    "O-G",
    "O-E",
    "O-R",
]
METRICS = ("code", "math", "L", "K", "D")
RESAMPLES = np.array(list(itertools.product(range(4), repeat=4)))


def code_hashes():
    return {name: sha256_file(HERE / name) for name in RUNNERS}


def log(msg: str) -> None:
    print(f"[S66] {msg}", flush=True)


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
    keys = [philox_key_u32_s60(6611, i) for i in range(8)]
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
        totals=totals,
        metrics=endpoints(totals),
        eval_seconds=time.perf_counter() - start,
    ), saved


def analyze(evals, fits, audits):
    values = {
        a: np.array(
            [[evals[f"{s}_{a}"]["metrics"][m] for m in METRICS] for s in SEEDS],
            dtype=np.float64,
        )
        for a in ARMS
    }
    means = {a: dict(zip(METRICS, v.mean(axis=0).tolist())) for a, v in values.items()}
    contrasts = {}
    for pair in PAIRS:
        a, b = pair.split("-")
        diff = values[a] - values[b]
        lo, hi = np.percentile(
            diff[RESAMPLES].mean(axis=1), [2.5, 97.5], axis=0, method="linear"
        )
        contrasts[pair] = {
            m: dict(
                by_seed=dict(zip(map(str, SEEDS), diff[:, i].tolist())),
                mean=float(diff[:, i].mean()),
                lo=float(lo[i]),
                hi=float(hi[i]),
            )
            for i, m in enumerate(METRICS)
        }

    def dominates(a, b):
        return all(a[m] <= b[m] for m in ("L", "K")) and any(
            a[m] < b[m] for m in ("L", "K")
        )

    pareto = {
        a: {m: v[m] for m in ("L", "K", "D")}
        for a, v in means.items()
        if not any(dominates(r, v) for r in means.values())
    }
    controls = {}
    for a in ("B0", "G", "E", "R"):
        d = contrasts["O-" + a]
        controls[a] = (
            max(d["L"]["by_seed"].values()) < 0
            and d["L"]["mean"] <= -0.010
            and d["L"]["hi"] < 0
            and d["code"]["mean"] < 0
            and d["math"]["mean"] < 0
            and d["K"]["hi"] <= 0
            and d["D"]["hi"] <= 0.005
            and (a != "B0" or max(d["K"]["by_seed"].values()) < 0)
        )
    equiv = all(
        -margin <= contrasts["O-F"][k]["lo"] and contrasts["O-F"][k]["hi"] <= margin
        for k, margin in {"L": 0.010, "K": 0.002, "D": 0.005}.items()
    )
    ratio = float(
        np.median(
            [
                fits[f"{s}_O"]["fit_seconds"] / fits[f"{s}_B0"]["fit_seconds"]
                for s in SEEDS
            ]
        )
    )
    promote = all(controls.values()) and equiv and ratio <= 1.05 and audits
    return dict(
        resamples=len(RESAMPLES),
        means=means,
        contrasts=contrasts,
        pareto=pareto,
        controls=controls,
        equivalence=equiv,
        median_time_ratio=ratio,
        audits=audits,
        promote=promote,
        winner="O" if promote else "B0",
    )


def paired_activity(fits):
    """Stepwise symmetric difference in active matrices and separate routed RMS differences."""
    out = {}
    for sd in SEEDS:
        for pair in PAIRS:
            a, b = pair.split("-")
            pairs = zip(
                fits[f"{sd}_{a}"]["telemetry"],
                fits[f"{sd}_{b}"]["telemetry"],
                strict=True,
            )
            out[f"{sd}_{pair}"] = [
                [
                    (int(x["active_bits"], 16) ^ int(y["active_bits"], 16)).bit_count(),
                    math.sqrt(x["mean_mu2"]) - math.sqrt(y["mean_mu2"]),
                ]
                for x, y in pairs
            ]
    return out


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


def fit(lm, trainables, initial, rows, seed, arm, static, device, deadline):
    lm.zero_grad(set_to_none=True)
    with torch.no_grad():
        for (_, p), base in zip(trainables, initial, strict=True):
            p.copy_(base)
    before = check_frozen(lm)
    schedule = rows["schedules"][seed]
    seal = data.digest([[r.row_id for r in batch] for batch in schedule])
    if seal != data.EXPECTED_SCHEDULES[str(seed)]:
        raise ValueError("Pairing mismatch")
    opt = mu.Study66MuonOptimizer(trainables, arm=arm, seed=seed, static=static)
    telemetry = []
    _sync(device)
    start = time.perf_counter()
    for items in schedule:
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
        telemetry.append(dict(step, loss=value))
        check_budget(deadline)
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
    )


def run(args, out):
    started = time.time()
    device = torch.device("cuda")
    check_budget(args.deadline)
    hashes = code_hashes()
    verify_gpu_sr_parity(device)
    if sha256_file(args.ckpt) != data.EXPECTED_CKPT_SHA256:
        raise ValueError("Checkpoint mismatch")
    rows = data.build_study66_data(
        args.a4, args.math, args.heldout, args.heldout_sources, args.tok
    )
    lm = load_dr2_bundle(args.repo, args.adapter, str(device)).model
    trainables, _ = mu.prepare_dr2_study66_model(lm)
    initial = [p.detach().cpu().clone() for _, p in trainables]
    static, n = data.calibrate(lm, rows["schedules"], device)
    calibration = {
        str(sd): dict(
            counts=c.tolist(), sha256=data.digest(c.tolist()), **mu.audit_static(c)
        )
        for sd, c in static.items()
    }
    check_budget(args.deadline)
    base, saved = evaluate(lm, rows, device)
    check_budget(args.deadline)
    atomic_write_json(out / "eval_base.json", base)
    evals = {"base": base}
    fits = {}
    log(f"Base complete, {n} unique calibration rows")
    fitting_start = time.time()
    for i, sd in enumerate(SEEDS):
        # Rotate to distribute first-fit overhead.
        for arm in ARMS[i:] + ARMS[:i]:
            key = f"{sd}_{arm}"
            rec = fit(
                lm,
                trainables,
                initial,
                rows,
                sd,
                arm,
                static[sd],
                device,
                args.deadline,
            )
            ev, _ = evaluate(lm, rows, device, saved)
            check_frozen(lm)
            rec["peak_allocated_gib"] = check_budget(args.deadline)
            atomic_write_json(out / f"fit_{key}.json", rec)
            atomic_write_json(out / f"eval_{key}.json", ev)
            fits[key] = rec
            evals[key] = ev
            remaining = (
                (time.time() - fitting_start) / len(fits) * (24 - len(fits)) * 1.10
            )
            log(
                f"{key} fit={rec['fit_seconds']:.2f}s metrics={ev['metrics']} projected finish with reserve={time.time() + remaining + 120:.0f}"
            )
            check_budget(args.deadline, remaining)
    if code_hashes() != hashes:
        raise RuntimeError("Runner changed")
    summary = dict(
        study=66,
        status="complete",
        n_fits=len(fits),
        n_evals=len(evals),
        code_sha256=hashes,
        sr_parity=True,
        ckpt_sha256=data.EXPECTED_CKPT_SHA256,
        manifest_sha256=rows["manifest_sha256"],
        inputs=rows["inputs"],
        schedule_sha256=rows["schedule_sha256"],
        calibration=calibration,
        unique_train_rows=n,
        n_trainable_matrices=len(trainables),
        frozen_sha256=mu.FROZEN,
        wall_seconds=time.time() - started,
        analysis=analyze(evals, fits, True),
        paired_active_diff_and_rms_delta=paired_activity(fits),
    )
    atomic_write_json(out / "run_summary.json", summary)
    write_sha256sums(out)
    log("Study 66 complete")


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
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Require empty output directory")
    try:
        run(args, out)
    except BaseException as exc:
        atomic_write_json(
            out / "run_summary.json",
            dict(study=66, status="aborted", reason=type(exc).__name__),
        )
        write_sha256sums(out)
        raise


if __name__ == "__main__":
    main()
