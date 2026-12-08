"""Verify Study 18 checksums, 2-seed aggregate tables, Phase 2 selector, and frozen/routing invariants."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

TRAINED_ARMS = (
    "AdamW_1e4_s1234",
    "Muon_1e3_s1234",
    "Muon_2e3_s1234",
    "Muon_6e3_s1234",
    "AdamW_1e4_s4242",
    "Muon_best_s4242",
)
PHASE1_MUON_ARMS = ("Muon_1e3_s1234", "Muon_2e3_s1234", "Muon_6e3_s1234")
EXPECTED_STEPS = [61, 122, 183, 243]
DT_NLL_TARGET = 5.2705
S16_NLL_TARGET = 5.2400


def verify_checksums(root: Path) -> int:
    manifest = root / "SHA256SUMS.txt"
    lines = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    checked = 0
    for line in lines:
        expected, rel = line.split(None, 1)
        target = root / rel.strip()
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"checksum mismatch for {rel}: {actual} != {expected}")
        checked += 1
    if checked != 8:
        raise AssertionError(f"expected 8 checksummed JSON artifacts, got {checked}")
    return checked


def replay_phase2_selector(arms: dict[str, dict]) -> tuple[str, float, str]:
    qualifying: list[tuple[float, float, float, str]] = []
    fallback: list[tuple[float, int, float, str]] = []
    for name in PHASE1_MUON_ARMS:
        arm = arms[name]
        if arm["status"] != "COMPLETE":
            continue
        final = arm["checkpoints"][-1]
        nll = float(final["eval_nll"])
        closed = int(final["closed"])
        max_slice = float(final["max_slice"])
        lr = float(arm["plan"]["muon_lr"])
        if math.isfinite(nll):
            fallback.append((nll, -closed, lr, name))
            if closed >= 24 and nll <= DT_NLL_TARGET:
                qualifying.append((max_slice, nll, lr, name))
    if qualifying:
        qualifying.sort()
        _, _, lr, name = qualifying[0]
        return name, lr, "qualified_min_max_slice"
    if not fallback:
        raise AssertionError("no finite Phase 1 Muon arm available for selection")
    fallback.sort()
    _, _, lr, name = fallback[0]
    return name, lr, "fallback_min_eval_nll_then_max_closed_then_muon_lr"


def first_crossing(checkpoints: list[dict], threshold: float) -> dict | None:
    for ck in checkpoints:
        if float(ck["eval_nll"]) <= threshold:
            return ck
    return None


def verify_study18(root: Path) -> dict:
    t0 = time.perf_counter()
    checked = verify_checksums(root)
    out_dir = root / "out"
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

    if summary["status"] != "DONE":
        raise AssertionError(f"unexpected summary status: {summary['status']}")
    if int(summary["training_mbpp_rows"]) != 0:
        raise AssertionError(f"expected 0 MBPP training rows, got {summary['training_mbpp_rows']}")
    if summary["checkpoints"] != EXPECTED_STEPS:
        raise AssertionError(f"unexpected checkpoints: {summary['checkpoints']}")

    base = json.loads((out_dir / "Base.json").read_text(encoding="utf-8"))
    if base != summary["arms"]["Base"]:
        raise AssertionError("Base.json differs from summary.json")
    base_ck = base["checkpoints"][0]
    if abs(float(base_ck["eval_nll"]) - 5.7320803178) > 1e-6:
        raise AssertionError(f"Base eval_nll mismatch: {base_ck['eval_nll']}")
    if int(base_ck["closed"]) != 0:
        raise AssertionError(f"Base closed mismatch: {base_ck['closed']}")

    arms_loaded: dict[str, dict] = {}
    for name in TRAINED_ARMS:
        arm = json.loads((out_dir / f"{name}.json").read_text(encoding="utf-8"))
        if arm != summary["arms"][name]:
            raise AssertionError(f"{name}.json differs from summary.json")
        if arm["status"] != "COMPLETE":
            raise AssertionError(f"{name}: status={arm['status']}")
        if int(arm["optimizer_steps"]) != 243:
            raise AssertionError(f"{name}: expected 243 steps, got {arm['optimizer_steps']}")
        steps = [int(ck["step"]) for ck in arm["checkpoints"]]
        if steps != EXPECTED_STEPS:
            raise AssertionError(f"{name}: checkpoint steps {steps} != {EXPECTED_STEPS}")

        for check_key in ("frozen_sha256", "router_checksum", "router_bias_checksum"):
            if arm[check_key]["pass"] is not True:
                raise AssertionError(f"{name}: {check_key} failed")

        for side in ("before", "after"):
            route = arm["optimizer_routing"][side]
            if int(route["mlp_matrices"]) != 408 or int(route["mlp_matrix_elements"]) != 160432128:
                raise AssertionError(f"{name}: unexpected MLP scope in {side}: {route}")
            if route["marker_optimizer"] != "adamw" or int(route["marker_rows"]) != 9:
                raise AssertionError(f"{name}: unexpected marker routing in {side}: {route}")
            if arm["plan"]["optimizer"] == "hybrid_muon":
                if int(route["muon_matrices"]) != 408 or int(route["muon_params"]) != 160432128:
                    raise AssertionError(f"{name}: Muon routing mismatch in {side}: {route}")
                if route["skip_zero_grad"] is not True:
                    raise AssertionError(f"{name}: skip_zero_grad not enabled")
            else:
                if int(route["muon_matrices"]) != 0 or int(route["muon_params"]) != 0:
                    raise AssertionError(f"{name}: AdamW arm routed params to Muon in {side}: {route}")

        # Verify matched-proficiency table entries match raw checkpoints.
        for label, thresh in (("dt_5.2705", DT_NLL_TARGET), ("fullft_5.2400", S16_NLL_TARGET)):
            expected_ck = first_crossing(arm["checkpoints"], thresh)
            recorded = summary["matched_proficiency_first_observed_checkpoint"][label][name]
            if expected_ck is None:
                if recorded is not None:
                    raise AssertionError(f"{name}: expected null crossing for {label}, got {recorded}")
            else:
                if recorded is None or int(recorded["step"]) != int(expected_ck["step"]):
                    raise AssertionError(f"{name}: crossing step mismatch for {label}")
                if abs(float(recorded["max_slice"]) - float(expected_ck["max_slice"])) > 1e-12:
                    raise AssertionError(f"{name}: crossing max_slice mismatch for {label}")

        arms_loaded[name] = arm

    # Verify Study 16 reference reproduction on seed 1234.
    ref_final = arms_loaded["AdamW_1e4_s1234"]["checkpoints"][-1]
    if abs(float(ref_final["eval_nll"]) - 5.2370495391) > 1e-6 or int(ref_final["closed"]) != 27:
        raise AssertionError(f"AdamW_1e4_s1234 failed Study 16 reproduction: {ref_final}")

    # Replay Phase 2 automatic selector.
    sel_arm, sel_lr, sel_reason = replay_phase2_selector(arms_loaded)
    if sel_arm != summary["selected_source_arm"] or abs(sel_lr - float(summary["selected_muon_lr"])) > 1e-12:
        raise AssertionError(
            f"Phase 2 selector mismatch: replayed ({sel_arm}, {sel_lr}) vs summary "
            f"({summary['selected_source_arm']}, {summary['selected_muon_lr']})"
        )
    if sel_reason != summary["selected_reason"]:
        raise AssertionError(f"Phase 2 selector reason mismatch: {sel_reason} != {summary['selected_reason']}")
    if abs(float(arms_loaded["Muon_best_s4242"]["plan"]["muon_lr"]) - sel_lr) > 1e-12:
        raise AssertionError("Muon_best_s4242 did not run with selected_muon_lr")

    # Verify preregistered promotion rule keeps AdamW and default-LR warning triggers on Muon_6e3_s1234.
    muon_promotes = True
    for seed_tag, adam_name, muon_name in (
        ("1234", "AdamW_1e4_s1234", sel_arm),
        ("4242", "AdamW_1e4_s4242", "Muon_best_s4242"),
    ):
        af = arms_loaded[adam_name]["checkpoints"][-1]
        mf = arms_loaded[muon_name]["checkpoints"][-1]
        passes_seed = (
            int(mf["closed"]) >= 27
            and float(mf["eval_nll"]) <= float(af["eval_nll"]) + 0.005
            and float(mf["max_slice"]) <= float(af["max_slice"]) - 0.005
            and int(mf["slices_over_0.05"]) <= int(af["slices_over_0.05"])
        )
        muon_promotes = muon_promotes and passes_seed
    if muon_promotes:
        raise AssertionError("expected preregistered rule to keep AdamW, not promote Muon")

    m6_final = arms_loaded["Muon_6e3_s1234"]["checkpoints"][-1]
    default_lr_delta = float(m6_final["max_slice"]) - float(ref_final["max_slice"])
    if default_lr_delta < 0.05:
        raise AssertionError(f"expected Muon_6e3 worst-slice warning (>= +0.05), got {default_lr_delta:+.6f}")

    elapsed = time.perf_counter() - t0
    return {
        "checked_files": checked,
        "selected_source_arm": sel_arm,
        "selected_muon_lr": sel_lr,
        "muon_promotes": muon_promotes,
        "default_lr_max_slice_delta": default_lr_delta,
        "stable_rank_ratio_s1234": float(arms_loaded["Muon_2e3_s1234"]["checkpoints"][-1]["delta_stable_rank_mean"])
        / float(ref_final["delta_stable_rank_mean"]),
        "stable_rank_ratio_s4242": float(arms_loaded["Muon_best_s4242"]["checkpoints"][-1]["delta_stable_rank_mean"])
        / float(arms_loaded["AdamW_1e4_s4242"]["checkpoints"][-1]["delta_stable_rank_mean"]),
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    root = Path(__file__).resolve().parent
    res = verify_study18(root)
    print(
        f"STUDY 18 VERIFY PASS | files={res['checked_files']} | "
        f"selected={res['selected_source_arm']} (lr={res['selected_muon_lr']}) | "
        f"muon_promotes={res['muon_promotes']} | "
        f"default_6e3_max_slice_delta=+{res['default_lr_max_slice_delta']:.4f} | "
        f"stable_rank_ratio=({res['stable_rank_ratio_s1234']:.2f}x, {res['stable_rank_ratio_s4242']:.2f}x) | "
        f"elapsed={res['elapsed_seconds']:.4f}s"
    )


if __name__ == "__main__":
    main()
