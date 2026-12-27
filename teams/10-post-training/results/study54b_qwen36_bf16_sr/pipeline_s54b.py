"""Study 54 Phase B: Zero-Memory BF16 Stochastic Rounding vs BF16 RTN vs FP32 Master
on Qwen/Qwen3.6-35B-A3B (3:1 Gated DeltaNet + 256E MoE, 100% Muon-Only SimPO + RLVR)."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from numbers import Real
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

import torch

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]
for sub in (HERE, TEAM / "capstone", TEAM / "rl-loop", TEAM / "rl", TEAM / "rl-data"):
    if sub.is_dir() and str(sub) not in sys.path:
        sys.path.append(str(sub))

from sr_muon_s54b import PrecisionMuonLearner36B
from verify_s54b import (
    ARMS,
    BASE_ARM,
    HARDWARE,
    PUBLIC_JSON,
    S2_ARMS,
    S3_ARMS,
    check_arm,
    check_hygiene_json,
    sha256_file,
    verify,
)

MODEL_REPO = "Qwen/Qwen3.6-35B-A3B"
MODEL_REV = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
SEED = 5454
CODE_EVAL_SEED = 5454
DRIFT_SEED = 54542
NIAH_SEED = 54543
S2_STEPS = 24
S2_BATCH_PAIRS = 8
S3_STEPS = 4
S3_PPS = 8
S3_K = 4
S3_MAX_NEW = 768
MUON_LR = 1e-4
NS_STEPS = 5

ARM_SPECS: dict[str, tuple[str, str, int]] = {
    "S2_FP32Master_1e4": ("s2", "fp32_master", 54541),
    "S2_BF16_RTN_1e4": ("s2", "bf16_rtn", 54542),
    "S2_BF16_SR_1e4": ("s2", "bf16_sr", 54543),
    "S3_FP32Master_1e4": ("s3", "fp32_master", 54544),
    "S3_BF16_RTN_1e4": ("s3", "bf16_rtn", 54545),
    "S3_BF16_SR_1e4": ("s3", "bf16_sr", 54546),
}


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _prompt_key(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _sample_unique(rows, field: str, n: int, rng: random.Random, forbidden: set[str] | None = None):
    forbidden = forbidden or set()
    pool = []
    seen = set()
    for row in rows:
        key = _prompt_key(row[field])
        if key in forbidden or key in seen:
            continue
        seen.add(key)
        pool.append(row)
    if len(pool) < n:
        raise ValueError(f"Only {len(pool)} unique rows available for {field}, need {n}")
    return rng.sample(pool, n)


def _write_json(path: Path, obj: dict) -> None:
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    check_hygiene_json(text)
    pending = path.with_suffix(".json.tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


def _write_manifest(out: Path) -> None:
    paths = sorted(p for p in out.glob("*.json") if p.name in PUBLIC_JSON)
    tmp = out / ".manifest.tmp"
    tmp.write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in paths), encoding="utf-8")
    tmp.replace(out / "SHA256SUMS.txt")


def _check_frozen_versions(frozen_versions) -> None:
    if any(
        p.requires_grad or p._version != version or p.data_ptr() != address
        for p, version, address in frozen_versions
    ):
        raise RuntimeError("frozen_parameter_changed")


def _eval_code_cached(model, routers, tokenizer, scorer, held, cache_fn, name, check_deadline, *, horizon=S3_MAX_NEW):
    from study_io import json_bytes
    from train_s28 import EVAL_CHUNK_PROMPTS, eval_policy_36b

    parts = []
    for begin in range(0, len(held), EVAL_CHUNK_PROMPTS):
        check_deadline()
        chunk = held[begin:begin + EVAL_CHUNK_PROMPTS]
        parts.append(
            cache_fn(
                f"code_{name}_{begin}",
                lambda ch=chunk, bg=begin: eval_policy_36b(
                    model, routers, tokenizer, scorer, ch,
                    max_new=horizon, rows=len(ch), seed=CODE_EVAL_SEED + bg,
                ),
            )
        )
    counts = [value for part in parts for value in part["success_counts"]]
    outcomes = Counter()
    for part in parts:
        outcomes.update(part["outcomes"])
    samples = len(counts) * S3_K
    return {
        "problems": len(counts),
        "samples": samples,
        "pass@1": sum(counts) / samples,
        "pass@4": sum(x > 0 for x in counts) / len(counts),
        "ext": sum(x["extractable"] * x["samples"] for x in parts) / samples,
        "trunc": sum(x["truncation"] * x["samples"] for x in parts) / samples,
        "no_code": outcomes["no_code"],
        "syntax": outcomes["syntax"],
        "outcomes": dict(outcomes),
        "success_counts": counts,
        "seconds": sum(x["seconds"] for x in parts),
        "ordered_cohort_sha256": hashlib.sha256(json_bytes([uid for uid, _ in held])).hexdigest(),
    }


def _paired_summary(arms: dict[str, dict]) -> dict:
    from pref_s38 import paired_bootstrap_ci

    s2_pairs = {}
    for a, b in combinations([n for n in (BASE_ARM, *S2_ARMS) if n in arms], 2):
        s2_pairs[f"{a}__vs__{b}"] = {
            "pref": paired_bootstrap_ci(
                arms[a]["pref_eval"]["per_pair_wins_mean"],
                arms[b]["pref_eval"]["per_pair_wins_mean"],
                seed=54551,
            ),
        }
    s3_pairs = {}
    for a, b in combinations([n for n in (BASE_ARM, *S3_ARMS) if n in arms], 2):
        ac, bc = arms[a]["code_eval"], arms[b]["code_eval"]
        if ac["ordered_cohort_sha256"] != bc["ordered_cohort_sha256"]:
            raise RuntimeError("ordered_code_cohort_changed")
        s3_pairs[f"{a}__vs__{b}"] = {
            "pass@1": paired_bootstrap_ci(
                [v / S3_K for v in ac["success_counts"]],
                [v / S3_K for v in bc["success_counts"]],
                seed=54552,
            ),
            "pref": paired_bootstrap_ci(
                arms[a]["pref_eval"]["per_pair_wins_mean"],
                arms[b]["pref_eval"]["per_pair_wins_mean"],
                seed=54553,
            ),
        }
    return {"stage2_simpo": s2_pairs, "stage3_rlvr": s3_pairs}


def run_study54b(
    vol_dir: Path,
    model_dir: Path,
    *,
    max_seconds: int = 3300,
    hourly_usd: float = 9.50,
    cap_usd: float = 8.25,
    commit_fn=None,
) -> dict:
    from pipeline_s52 import (
        _train_rlvr,
        _train_simpo,
        build_drift_eval_cache_36b,
        measure_forward_kl_drift_36b,
    )
    from pref_s38 import (
        MAX_SEQ_LEN,
        PREF_PINS,
        encode_pref_pair,
        eval_pref_split,
        verify_pref_inputs,
    )
    from pref_s40 import (
        NIAH_FILLER_LINES,
        NIAH_N_TASKS,
        build_echo_probe_tensors,
        build_niah_tasks,
        compute_echo_metrics,
        eval_niah_36b,
        extract_hidden_probe,
    )
    from study_io import PINS, verify as verify_rl
    from train_s28 import DetailedVerifier, make_policy_36b, tokenize

    _positive_int(max_seconds, "max_seconds")
    for val, label in ((hourly_usd, "hourly_usd"), (cap_usd, "cap_usd")):
        if isinstance(val, bool) or not isinstance(val, Real) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{label} must be positive and finite")

    started = time.monotonic()
    vol_dir, model_dir = Path(vol_dir), Path(model_dir)
    out, work = vol_dir / "out", vol_dir / "work_cache"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    commit = commit_fn or (lambda: None)

    identity = {
        "cache_schema": 1,
        "model": MODEL_REPO,
        "revision": MODEL_REV,
        "seed": SEED,
        "code_eval_seed": CODE_EVAL_SEED,
        "drift_seed": DRIFT_SEED,
        "niah_seed": NIAH_SEED,
        "input_pins": {**PINS, **PREF_PINS},
        "simpo_steps": S2_STEPS,
        "simpo_pairs_per_step": S2_BATCH_PAIRS,
        "rlvr_steps": S3_STEPS,
        "rlvr_prompts_per_step": S3_PPS,
        "code_samples_per_problem": S3_K,
        "code_max_new": S3_MAX_NEW,
        "muon_lr": MUON_LR,
        "ns_steps": NS_STEPS,
        "freeze_shared": True,
        "partition_qkv": True,
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    run_path = out / "run.json"
    previous_seconds = 0.0
    if run_path.exists():
        prior = json.loads(run_path.read_text(encoding="utf-8"))
        if prior["fingerprint"] != fingerprint:
            raise ValueError("prior run identity mismatch")
        previous_seconds = float(prior.get("cumulative_wall_seconds", 0.0))

    remaining_seconds = cap_usd * 3600.0 / hourly_usd - previous_seconds
    deadline = started + min(float(max_seconds), max(0.0, remaining_seconds - 60.0))

    def check_deadline() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("soft_deadline_or_budget")

    def save_public(name: str, value: dict) -> None:
        _write_json(out / f"{name}.json", value)
        _write_manifest(out)
        commit()

    def cache(key: str, make):
        path = work / f"{key}.pt"
        if path.exists():
            rec = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if rec["fingerprint"] != fingerprint:
                raise ValueError(f"cache identity mismatch for {key}")
            return rec["value"]
        check_deadline()
        value = make()
        pending = path.with_suffix(".tmp")
        torch.save({"fingerprint": fingerprint, "value": value}, pending)
        pending.replace(path)
        commit()
        return value

    arms: dict[str, dict] = {}
    for name in ARMS:
        path = out / f"{name}.json"
        if path.exists():
            text = path.read_text(encoding="utf-8")
            check_hygiene_json(text)
            arm = json.loads(text)
            check_arm(name, arm)
            if arm["fingerprint"] != fingerprint:
                raise ValueError(f"arm identity mismatch for {name}")
            arms[name] = arm

    def save_run(status: str, reason: str | None = None) -> dict:
        elapsed = time.monotonic() - started
        cumulative = previous_seconds + elapsed
        meta = {
            **{k: v for k, v in identity.items() if k != "input_pins"},
            "input_sha256": list(identity["input_pins"].values()),
            "study": "study54b_qwen36_bf16_sr",
            "hardware": HARDWARE,
            "fingerprint": fingerprint,
            "status": status,
            "stop_reason": reason,
            "arms_completed": [n for n in ARMS if n in arms],
            "total_wall_seconds": elapsed,
            "cumulative_wall_seconds": cumulative,
            "hourly_usd": hourly_usd,
            "cap_usd": cap_usd,
            "projected_usd": round(cumulative * hourly_usd / 3600.0, 4),
            "route_replay": "R3-idx",
            "adamw_states": 0,
        }
        save_public("run", meta)
        return meta

    if len(arms) == len(ARMS):
        save_public("paired", _paired_summary(arms))
        meta = save_run("DONE")
        verify(out)
        return meta

    status, reason = "DONE", None
    try:
        check_deadline()
        save_run("RUNNING")
        with tempfile.TemporaryDirectory(prefix="s54b-") as td:
            source = vol_dir / "inputs"
            source.chmod(0o700)
            inputs = Path(td) / "inputs"
            shutil.copytree(source, inputs)
            inputs.chmod(0o700)
            for filename in (*PINS, *PREF_PINS):
                (source / filename).chmod(0o600)
                (inputs / filename).chmod(0o600)
            train_rl, held_rl = verify_rl(inputs)
            pref_train, pref_eval = verify_pref_inputs(inputs)
            if len(pref_eval) != 128 or len(held_rl) < 64:
                raise ValueError("unexpected held-out cohort size")
            held_keys = {_prompt_key(r["prompt"]) for r in pref_eval}
            held_keys.update(_prompt_key(r["text"]) for r in held_rl)

            with DetailedVerifier(inputs, (source, inputs)) as scorer:
                check_deadline()
                model, tok, routers = make_policy_36b(model_dir, dry=False)
                model.config.use_cache = False
                device = next(model.parameters()).device
                learner = PrecisionMuonLearner36B(model)
                routing = learner.configure(
                    muon_lr=MUON_LR, rounding_mode="fp32_master",
                    freeze_shared=True, partition_qkv=True, ns_steps=NS_STEPS,
                )
                if routing["muon_matrices"] != 120 or routing["adamw_params"] != 0:
                    raise RuntimeError(f"unexpected active muon scope: {routing}")
                frozen_versions = [
                    (p, p._version, p.data_ptr())
                    for p in model.parameters()
                    if not p.requires_grad
                ]
                shared_ids = {id(p) for _, _, p in learner.shared_named}

                def guard() -> None:
                    check_deadline()
                    _check_frozen_versions(frozen_versions)

                hook = model.register_forward_pre_hook(lambda *_: check_deadline())
                try:
                    pref_eval_enc = [encode_pref_pair(tok, row, MAX_SEQ_LEN) for row in pref_eval]
                    held = tokenize(tok, held_rl[:64])
                    pref_rows = _sample_unique(
                        pref_train, "prompt", S2_STEPS * S2_BATCH_PAIRS,
                        random.Random(SEED), held_keys,
                    )
                    pref_train_enc = [encode_pref_pair(tok, r, MAX_SEQ_LEN) for r in pref_rows]
                    rl_rows = _sample_unique(
                        train_rl, "text", S3_STEPS * S3_PPS,
                        random.Random(SEED), held_keys,
                    )
                    rl_batches = [
                        tokenize(tok, rl_rows[i:i + S3_PPS])
                        for i in range(0, len(rl_rows), S3_PPS)
                    ]
                    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
                    echo_ids, echo_mask = build_echo_probe_tensors(pref_eval_enc, n_pairs=16, pad_id=pad)
                    niah_tasks = build_niah_tasks(
                        n_tasks=NIAH_N_TASKS, filler_lines=NIAH_FILLER_LINES, seed=NIAH_SEED,
                    )

                    pref_base, ref_rows = cache("pref_base", lambda: eval_pref_split(model, pref_eval_enc, device))
                    echo_base = cache("echo_base", lambda: extract_hidden_probe(model, echo_ids, device))
                    drift_cache = cache(
                        "drift_cache",
                        lambda: build_drift_eval_cache_36b(
                            model, tok, pref_eval, n_prompts=32, max_new=128,
                            seed=DRIFT_SEED, check_deadline=guard,
                        ),
                    )
                    niah_base = cache("niah_base", lambda: eval_niah_36b(model, tok, niah_tasks, device))

                    # Arm 0: Base_36B
                    if BASE_ARM not in arms:
                        t_arm = time.monotonic()
                        code_base = _eval_code_cached(
                            model, routers, tok, scorer, held, cache, BASE_ARM, guard,
                        )
                        base_report = {
                            "arm": BASE_ARM,
                            "stage": "base",
                            "rounding_mode": "base",
                            "hardware": HARDWARE,
                            "fingerprint": fingerprint,
                            "seed": SEED,
                            "code_eval_seed": CODE_EVAL_SEED,
                            "pref_eval": {"n": pref_base["n_pairs"], **pref_base},
                            "code_eval": code_base,
                            "niah": niah_base,
                            "kl_drift_nats": 0.0,
                            "echo": {
                                "common_mode_norm": 0.0,
                                "total_rms_drift": 0.0,
                                "common_mode_energy_frac": 0.0,
                                "vocab_well_max": 0.0,
                                "vocab_well_z": 0.0,
                            },
                            "route_flips": 0,
                            "seconds": time.monotonic() - t_arm,
                        }
                        check_arm(BASE_ARM, base_report)
                        arms[BASE_ARM] = base_report
                        save_public(BASE_ARM, base_report)
                        print(
                            f"S54B_ARM {BASE_ARM} pref={pref_base['pref_acc_mean']:.4f} "
                            f"pass@1={code_base['pass@1']:.4f} niah={niah_base['exact_strict']:.4f}",
                            flush=True,
                        )

                    # Trained arms: S2 (SimPO) then S3 (RLVR)
                    for name in (*S2_ARMS, *S3_ARMS):
                        if name in arms:
                            continue
                        stage, mode, sr_seed = ARM_SPECS[name]
                        guard()
                        t_arm = time.monotonic()
                        # Drop previous optimizer/masters before peak measurement
                        learner.optimizer = None
                        learner.masters = []
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                            torch.cuda.reset_peak_memory_stats(device)
                        routing = learner.configure(
                            muon_lr=MUON_LR,
                            rounding_mode=mode,
                            sr_seed=sr_seed if mode == "bf16_sr" else None,
                            freeze_shared=True,
                            partition_qkv=True,
                            ns_steps=NS_STEPS,
                        )
                        frozen_versions[:] = [
                            (p, v + int(id(p) in shared_ids), addr)
                            for p, v, addr in frozen_versions
                        ]
                        guard()
                        t_train = time.monotonic()
                        route_flips = 0
                        if stage == "s2":
                            train_logs = _train_simpo(
                                model, learner, pref_train_enc,
                                n_steps=S2_STEPS, batch_size=S2_BATCH_PAIRS, check_deadline=guard,
                            )
                        else:
                            train_logs = _train_rlvr(
                                model, routers, tok, scorer, learner, rl_batches,
                                horizon=S3_MAX_NEW, check_deadline=guard,
                            )
                            route_flip_rate_max = max(
                                (
                                    float(ep.get("teacher_route_flip_rate", 0.0))
                                    for ev in train_logs
                                    for ep in ev.get("epochs", [])
                                ),
                                default=0.0,
                            )
                            route_flips = int(route_flip_rate_max > 0.0)
                        train_seconds = time.monotonic() - t_train
                        peak_vram_mb = (
                            float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
                            if device.type == "cuda"
                            else 0.0
                        )
                        ps = learner.precision_summary()
                        if not ps["frozen_routed_digest"]["pass"] or not ps["frozen_shared_digest"]["pass"]:
                            raise RuntimeError(f"{name}: frozen digest changed")

                        # Release optimizer buffers before eval to keep VRAM low
                        learner.optimizer = None
                        learner.masters = []
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                        guard()
                        pref_res, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_rows)
                        echo_after = extract_hidden_probe(model, echo_ids, device)
                        echo_res = compute_echo_metrics(echo_after, echo_base, echo_mask, model.lm_head.weight)
                        kl_res = measure_forward_kl_drift_36b(model, drift_cache, check_deadline=guard)
                        niah_res = eval_niah_36b(model, tok, niah_tasks, device)

                        report = {
                            "arm": name,
                            "stage": stage,
                            "rounding_mode": mode,
                            "hardware": HARDWARE,
                            "fingerprint": fingerprint,
                            "seed": SEED,
                            "code_eval_seed": CODE_EVAL_SEED,
                            "routing": routing,
                            "precision_summary": ps,
                            "peak_vram_mb": peak_vram_mb,
                            "train_seconds": train_seconds,
                            "train_logs": train_logs,
                            "pref_eval": {"n": pref_res["n_pairs"], **pref_res},
                            "niah": niah_res,
                            "kl_drift_nats": kl_res,
                            "echo": echo_res,
                            "route_flips": route_flips,
                            "seconds": time.monotonic() - t_arm,
                        }
                        if stage == "s3":
                            code_res = _eval_code_cached(
                                model, routers, tok, scorer, held, cache, name, guard,
                            )
                            report["code_eval"] = code_res
                            report["seconds"] = time.monotonic() - t_arm

                        check_arm(name, report)
                        arms[name] = report
                        save_public(name, report)
                        code_str = f" pass@1={report['code_eval']['pass@1']:.4f}" if stage == "s3" else ""
                        surv = ps["mean_delta_survival_ratio"]
                        surv_str = f"{surv:.4f}" if surv is not None else "None"
                        print(
                            f"S54B_ARM {name} surv={surv_str} "
                            f"dW={ps['policy_delta_frobenius_total']:.4f} "
                            f"pref={pref_res['pref_acc_mean']:.4f} margin={pref_res['mean_margin']:.4f} "
                            f"kl={kl_res:.6f} echo={echo_res['common_mode_norm']:.4f} "
                            f"niah={niah_res['exact_strict']:.4f}{code_str}",
                            flush=True,
                        )
                finally:
                    hook.remove()
    except TimeoutError as exc:
        status, reason = "STOPPED", str(exc)

    if len(arms) == len(ARMS):
        save_public("paired", _paired_summary(arms))
        meta = save_run("DONE")
        verify(out)
        return meta
    if len(arms) >= 2:
        save_public("paired", _paired_summary(arms))
    meta = save_run(status, reason)
    verify(out, allow_partial=True)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run Study 54 Phase B on Qwen3.6-35B-A3B")
    ap.add_argument("--vol-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--max-seconds", type=int, default=3300)
    ap.add_argument("--hourly-usd", type=float, default=9.50)
    ap.add_argument("--cap-usd", type=float, default=8.25)
    args = ap.parse_args(argv)
    meta = run_study54b(
        args.vol_dir,
        args.model_dir,
        max_seconds=args.max_seconds,
        hourly_usd=args.hourly_usd,
        cap_usd=args.cap_usd,
    )
    print("STUDY54B_RUN_DONE:", json.dumps({k: meta[k] for k in ("status", "stop_reason", "arms_completed", "projected_usd")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
