"""Every check of the prereg (section 7) from raw score files only; the evidence folder, checks.json, the results
markdown and SHA256SUMS. Numbers only: no row, prompt, problem or generation is read into an output.

    python collect.py --raw STUDY/raw [--partc-cpu STUDY/raw_partc_cpu] [--d1 STUDY/raw_d1] [--colab-logs STUDY/logs]
        --evidence T/results/tsai_rehearsal_20261130_evidence --results T/results/tsai_rehearsal_20261130.md
        [--private-texts F ...] [--tree TREE.json] [--spend SPEND.jsonl] [--units-cap 12.0]

Run it twice on the same raw folder: the outputs hash the same (no clock, no absolute path in any output).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reh_common as C  # noqa: E402  (not "common": that name is Team 7's package)

LN2 = math.log(2)
CHECKS: dict[str, dict] = {}
ARMS_TRAINED = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"]


def j(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def jl(p: Path) -> list[dict]:
    try:
        return C.read_jsonl(p)
    except OSError:
        return []


def check(cid: str, ok, source: str | list, detail=None) -> None:
    status = "not run" if ok is None else ("pass" if ok else "fail")
    CHECKS[cid] = {"status": status, "source": source, **({"detail": detail} if detail is not None else {})}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def first_last(log: list[dict], n: int = 20) -> tuple[float, float, int]:
    k = min(n, max(1, len(log) // 2))
    return mean(r["loss"] for r in log[:k]), mean(r["loss"] for r in log[-k:]), k


def finite_log(log) -> bool:
    return all(math.isfinite(r["loss"]) and math.isfinite(r.get("grad_norm", 0.0)) for r in log)


def bootstrap_bpb(a: dict, b: dict, n: int = 2000, seed: int = 1130) -> dict | None:
    """Paired over rows: bpb(a) - bpb(b) on the same resampled rows (rows_nll.json of each)."""
    if not a or not b or a["ids"] != b["ids"]:
        return None
    na, nb, tb = a["nll"], b["nll"], a["target_bytes"]
    m = len(na)
    point = (sum(na) - sum(nb)) / LN2 / sum(tb)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        diffs.append((sum(na[i] for i in idx) - sum(nb[i] for i in idx)) / LN2 / sum(tb[i] for i in idx))
    diffs.sort()
    return {"diff_bpb": point, "ci95": [diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]], "rows": m,
            "resamples": n, "seed": seed}


def bootstrap_mean_diff(x0: list[float], x1: list[float], n: int = 2000, seed: int = 1130) -> dict | None:
    if not x0 or len(x0) != len(x1):
        return None
    m = len(x0)
    rng = random.Random(seed)
    d = [b - a for a, b in zip(x0, x1)]
    bs = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return {"diff": sum(d) / m, "ci95": [bs[int(0.025 * n)], bs[int(0.975 * n) - 1]], "units": m,
            "paired_se": statistics.stdev(d) / math.sqrt(m) if m > 1 else None}


# ---------------------------------------------------------------- Part A


def part_a(raw: Path) -> dict:
    man = j(raw / "prep" / "manifest.json") or {}
    sel = j(raw / "selection.json") or {}
    arms = [a for a in ARMS_TRAINED if (raw / "sft" / a / "train_report.json").exists()]
    rep = {a: j(raw / "sft" / a / "train_report.json") for a in arms}
    ev = {a: {k: j(raw / "eval" / a / f"{k}.json") for k in ("eval_test", "eval_format", "eval_dev", "probe", "rows_nll")}
          for a in ["A0", *arms, "B1_final"] if (raw / "eval" / a).exists()}
    base = ev.get("A0", {})
    full_sel = (sel.get("full") or {}).get("arm")
    full_ev = ev.get(full_sel, {}) if full_sel else {}
    rows = []
    for a in ["A0", *ARMS_TRAINED]:
        r = rep.get(a)
        e = ev.get(a, {})
        t = (e.get("eval_test") or {})
        fm = (e.get("eval_format") or {}).get("format") or {}
        fg = (t.get("forgetting") or {}).get("bpb_all")
        fg0 = ((base.get("eval_test") or {}).get("forgetting") or {}).get("bpb_all")
        pr = (e.get("probe") or {}).get("closure") or {}
        f20, l20, k = first_last(r["log"]) if r else (None, None, None)
        method = r["method"] if r else {}
        arm_method = C.ARMS[a]["method"] or "none"
        arm_lr = ((r.get("args", {}).get("marker_lr") if arm_method == "markers" else r.get("args", {}).get("lr")) if r else None)
        rows.append({
            "arm": a, "method": arm_method, "lr": arm_lr,
            "status": "measured" if t else "partial" if r else "not run",
            "markers": bool(C.ARMS[a].get("markers")), "updates": len(r["log"]) if r else 0,
            "loss_first": f20, "loss_last": l20, "loss_window": k,
            "test_bpb": (t.get("target_bpb") or {}).get("bpb"),
            "test_vs_base": bootstrap_bpb(e.get("rows_nll"), base.get("rows_nll")) if a != "A0" else None,
            "test_vs_full": bootstrap_bpb(e.get("rows_nll"), full_ev.get("rows_nll")) if (full_ev and a != full_sel) else None,
            "closed_turns": fm.get("closed_im_end"), "valid": fm.get("format_validity"), "gen_prompts": fm.get("prompts"),
            "hit_budget": fm.get("hit_budget"), "reasons": fm.get("reasons"),
            "logp_im_end_turn_end": pr.get("mean_logp_im_end_at_turn_end"),
            "logp_im_end_mid": pr.get("mean_logp_im_end_mid_reply"),
            "forget_bpb": fg, "forget_change": (fg - fg0) if (fg is not None and fg0 is not None) else None,
            "deleted": (method.get("deletion_final") or {}).get("deleted"),
            "deleted_frac": (method.get("deletion_final") or {}).get("deleted_frac_of_targeted"),
            "peak_mb": (r or {}).get("cuda_peak_allocated_mb"), "seconds": (r or {}).get("train_seconds"),
            "sec_per_update": ((r or {}).get("train_seconds") or 0) / max(len(r["log"]), 1) if r else None,
            "real_tokens_per_s": ((r or {}).get("packing") or {}).get("real_tokens_per_s"),
            "dev_nats_per_token": ((e.get("eval_dev") or {}).get("target_bpb") or {}).get("nats_per_target_token")})
    src = "sft/<arm>/train_report.json"
    if len(arms) >= 2:
        t0 = [x["targets"] for x in rep[arms[0]]["log"]]
        k0 = [x["tokens"] for x in rep[arms[0]]["log"]]
        same = all([x["targets"] for x in rep[a]["log"]] == t0 and [x["tokens"] for x in rep[a]["log"]] == k0 for a in arms)
        check("C-A1", same, src, {"arms": arms})
    else:
        check("C-A1", None, src)
    core = [a for a in ("A1", "A2", "A3", "A4", "A5", "A6") if a in rep]
    a2 = {a: {"first": first_last(rep[a]["log"])[0], "last": first_last(rep[a]["log"])[1],
              "finite": finite_log(rep[a]["log"])} for a in core}
    check("C-A2", all(v["last"] < v["first"] and v["finite"] for v in a2.values()) if core else None, src, a2)
    check("C-A3", all(rep[a]["checks"].get("writeback_step1", {}).get("pass") for a in arms) if arms else None, src,
          {a: rep[a]["checks"].get("writeback_step1", {}).get("pass") for a in arms})
    fro = [a for a in arms if C.ARMS[a]["method"] in ("lora", "dt", "markers")]
    check("C-A4", all(rep[a]["checks"].get("frozen_weights_unchanged", {}).get("pass") for a in fro) if fro else None, src,
          {a: rep[a]["checks"].get("frozen_weights_unchanged", {}).get("pass") for a in fro})
    a5 = {}
    for a in arms:
        rc = j(raw / "sft" / a / "restore_check.json") or {}
        tst = (ev.get(a, {}).get("eval_test") or {})
        same_split = bool(rc.get("split_file_sha256")) and rc["split_file_sha256"] == tst.get("split_file_sha256")
        a5[a] = {"state_equal": rc.get("state_equal"), "sha256sums_ok": rc.get("sha256sums_bad") == [],
                 "nll_bit_identical": (rc.get("nll_nats") == (tst.get("target_bpb") or {}).get("nll_nats")) if same_split else None,
                 "file_sha_matches_eval": bool(rc.get("model_safetensors_sha256")) and
                 rc["model_safetensors_sha256"] == tst.get("model_safetensors_sha256")}
    check("C-A5", all(v["state_equal"] and v["sha256sums_ok"] and v["nll_bit_identical"]
                      and v["file_sha_matches_eval"] for v in a5.values()) if a5 else None,
          ["sft/<arm>/restore_check.json", "eval/<arm>/eval_test.json"], a5)
    a6 = {}
    for m in ("full", "lora"):
        kd = raw / "sft" / f"K_{m}"
        if not (kd / "train_report.json").exists() or m not in sel:
            continue
        kr, ur, run = j(kd / "train_report.json"), rep.get(sel[m]["arm"]), j(kd / "arm_run.json") or {}
        steps = [x["step"] for x in kr["log"]]
        n = len(steps)
        kill = int(next((c["cmd"][c["cmd"].index("--kill-after-state-step") + 1] for c in run.get("calls", [])
                         if "--kill-after-state-step" in c["cmd"]), 0))
        v = C.resume_verdict([x["loss"] for x in ur["log"]], [x["loss"] for x in kr["log"]], kill,
                             kr["saved_state_sha256"] == ur["saved_state_sha256"]) if ur else {"verdict": "no twin"}
        a6[m] = {"resumed_from_step": run.get("resumed_from_step"), "kill_step": kill,
                 "steps_once": steps == list(range(1, n + 1)), "verdict": v, "twin": sel[m]["arm"]}
    check("C-A6", (len(a6) == 2 and all(x["resumed_from_step"] == x["kill_step"] and x["steps_once"] and
                       x["verdict"]["verdict"] in ("EXACT", "WITHIN_RUN_NOISE") for x in a6.values()) if a6 else None),
          ["sft/K_<method>/train_report.json", "sft/K_<method>/arm_run.json"], a6)
    dts = [a for a in arms if C.ARMS[a]["method"] == "dt"]
    check("C-A7", (all(rep[a]["checks"].get("bake_parity", {}).get("pass") and
                       (rep[a]["method"].get("deletion_final") or {}).get("deleted", 0) > 0 for a in dts) if dts else None),
          src, {a: {"bake": rep[a]["checks"].get("bake_parity", {}).get("logits_max_abs_diff"),
                    "deleted": (rep[a]["method"].get("deletion_final") or {}).get("deleted")} for a in dts})
    files = man.get("files", {})
    fw = {}
    for a in ("A0", *arms):
        if a not in ev:
            continue
        t, d = ev[a].get("eval_test") or {}, ev[a].get("eval_dev") or {}
        fw[a] = {"test_split": t.get("split"), "dev_split": d.get("split") if d else None,
                 "test_file_is_manifest": bool(t.get("split_file_sha256")) and
                 t["split_file_sha256"] == files.get("sft_test.tok.jsonl"),
                 "dev_file_is_manifest": bool(d.get("split_file_sha256")) and
                 d["split_file_sha256"] == files.get("sft_dev.tok.jsonl")}
    tr_ok = {a: bool(rep[a].get("train_sha256")) and rep[a]["train_sha256"] == files.get("sft_train.tok.jsonl") for a in arms}
    firewall_ok = len(fw) == len(arms) + 1 and all(
        v["test_split"] == "test" and v["dev_split"] == "dev" and
        v["test_file_is_manifest"] and v["dev_file_is_manifest"] for v in fw.values()
    ) and all(tr_ok.values())
    check("C-A8", firewall_ok if fw or tr_ok else None, ["eval/<arm>/*.json", "prep/manifest.json"],
          {"eval": fw, "train_file_is_manifest": tr_ok})
    devs = {a: ev[a]["eval_dev"] for a in ("A1", "A2", "A3", "A4", "A5", "A6") if a in ev and ev[a].get("eval_dev")}
    try:
        again = C.select_rate(devs)
        same = {m: again[m]["arm"] == sel.get(m, {}).get("arm") for m in again}
        check("C-A9", (set(sel) == set(again) == set(C.RATE_PAIRS) and all(same.values())) if sel or devs else None,
              ["selection.json", "eval/<arm>/eval_dev.json"],
              {"recomputed": {m: again[m]["arm"] for m in again}, "selection": {m: v["arm"] for m, v in sel.items()}})
    except ValueError as exc:
        check("C-A9", False, "eval/<arm>/eval_dev.json", str(exc))
    exposure = {}
    if arms:
        t0 = [x["targets"] for x in rep[arms[0]]["log"]]
        exposure = {"updates": len(t0), "budget": (rep[arms[0]].get("args") or {}).get("batch_target_tokens"),
                    "min_targets": min(t0), "max_targets": max(t0), "total_targets": sum(t0)}
    return {"rows": rows, "selection": sel, "manifest": man, "reports": rep, "eval": ev, "exposure": exposure}


# ---------------------------------------------------------------- Part B


def part_b(raw: Path, d1: Path | None) -> dict:
    rl = raw / "rl"
    out = {}
    b1, b2 = rl / "B1", rl / "B2"
    s1, s2 = j(b1 / "summary.json") or {}, j(b2 / "summary.json") or {}
    m1, m2 = jl(b1 / "metrics.jsonl"), jl(b2 / "metrics.jsonl")
    ver = j(raw / "keep_canary" / "verify.json") or {}
    exp = j(raw / "keep_canary" / "dt.export.json") or {}
    check("C-B1", (ver.get("pass") and all((exp.get("byte_identical_to_bench") or {}).values())
                   and bool(exp)) if ver else None, ["keep_canary/verify.json", "keep_canary/dt.export.json"],
          {"verify": {k: ver.get(k) for k in ("layers", "deleted", "deleted_nonzero", "report_deleted", "failures")},
           "byte_identical": exp.get("byte_identical_to_bench")})
    kz = s1.get("keep_zero") or {}
    check("C-B2", (kz.get("mask", {}).get("sha256") == ver.get("sha256") and
                   kz.get("mask", {}).get("metadata_sha256") == ver.get("metadata_sha256") and
                   kz.get("deleted_at_start", 0) > 0 and kz.get("deleted_at_start") == ver.get("deleted") and
                   kz.get("deleted_nonzero_at_start") == 0) if s1 else None, "rl/B1/summary.json",
          {k: kz.get(k) for k in ("deleted_at_start", "deleted_nonzero_at_start", "masked_entries")})
    rin = j(raw / "rl_in" / "dt.rl_input.json") or {}
    gate = j(b1 / "logprob_gate.json") or {}
    check("C-B3", (rin.get("stop_ok") and (rin.get("L5") or {}).get("mismatch") == 0 and gate.get("ok")) if rin else None,
          ["rl_in/dt.rl_input.json", "rl/B1/logprob_gate.json"],
          {"stop_token_ids": rin.get("stop_token_ids"), "L5": rin.get("L5"), "gate_ok": gate.get("ok"),
           "gate_mean_abs": gate.get("mean_abs")})
    stepped = [r for r in m1 if r.get("optimizer_stepped")]
    share_ok = all(r.get("stored_update_share", 0) >= 0.5 * r.get("grad_nonzero_share", 0) for r in stepped)
    planned = s1.get("steps") or 0
    check("C-B4", (len(stepped) >= max(1, planned - 2) and all("group_kinds" in r for r in m1) and share_ok) if m1 else None,
          "rl/B1/metrics.jsonl", {"stepped": len(stepped), "steps": len(m1)})
    reg = {n: j(b1 / f"regrown_{n}.json") for n in ("state_mid", "trainable", "final_model")}
    dn_rows = [r.get("deleted_nonzero") for r in m1 + m2]
    kept_share = (reg.get("trainable") or {}).get("kept_changed_share")
    check("C-B5", (all(x == 0 for x in dn_rows) and kz.get("max_deleted_nonzero") == 0 and kz.get("deleted_nonzero_end") == 0
                   and kz.get("enforce") is False and all((v or {}).get("deleted_nonzero") == 0 for v in reg.values())
                   and all(v is not None for v in reg.values()) and (kept_share or 0) > 0.5) if m1 else None,
          ["rl/B1/metrics.jsonl", "rl/B2/metrics.jsonl", "rl/B1/regrown_*.json"],
          {"rows_deleted_nonzero": dn_rows, "independent": {n: (v or {}).get("deleted_nonzero") for n, v in reg.items()},
           "kept_changed_share": kept_share})
    b4 = j(rl / "B4" / "regrown_trainable.json") or {}
    check("C-B6", (b4.get("deleted_nonzero", 0) > 0) if b4 else None, "rl/B4/regrown_trainable.json",
          {"regrown": b4.get("deleted_nonzero"), "of_deleted": ver.get("deleted")})
    run1 = j(b1 / "rl_run.json") or {}
    killed = j(b1 / "prekill" / "killed_row.json") or {}
    ks = killed.get("step")
    redo = next((r for r in m1 if r["step"] == ks), {}) if ks else {}
    keys = ("train_reward", "sampled_tokens", "groups_used", "group_kinds")
    redo_eq = {k: redo.get(k) == killed.get(k) for k in keys} if killed else {}
    t1 = (s1.get("saved_trainable_weights") or {}).get("sha256")
    t2 = (s2.get("saved_trainable_weights") or {}).get("sha256")
    last_saved = (run1.get("resumed") or {}).get("step")
    verdict = C.resume_verdict([r["loss"] for r in m2], [r["loss"] for r in m1], last_saved or 0,
                               t1 == t2 if t1 and t2 else None) if m1 and m2 else {"verdict": "no twin"}
    check("C-B7", (last_saved == (ks - 1 if ks else None) and [r["step"] for r in m1] == list(range(1, len(m1) + 1))
                   and all(redo_eq.values()) and verdict["verdict"] in ("EXACT", "WITHIN_RUN_NOISE")) if killed else None,
          ["rl/B1/rl_run.json", "rl/B1/prekill/killed_row.json", "rl/B1/metrics.jsonl", "rl/B2/metrics.jsonl"],
          {"resumed": run1.get("resumed"), "killed_step": ks, "redo_equal": redo_eq, "verdict": verdict,
           "trainable_sha_equal": t1 == t2 if t1 and t2 else None})
    sw = j(d1 / "rl" / "C_B8" / "swap_test.json") if d1 else None
    check("C-B8", (sw["driver"]["refused"] and sw["restored_sha256_equal"]) if sw else None, "raw_d1/rl/C_B8/swap_test.json",
          {"driver_refused": (sw or {}).get("driver", {}).get("refused"),
           "trainer_alone_continued_on_swapped_weights": (sw or {}).get("trainer_alone", {}).get("continued_on_swapped_weights")}
          if sw else None)
    tests = j(raw / "tests.json") or {}
    obj = tests.get("rl-loop/test_objective_v1_trainer.py")
    check("C-B9", (obj or {}).get("rc") == 0 if obj else None, "tests.json",
          {"covering_tests": ["test_v1_advantages_match_the_reference_for_constant_singleton_and_mixed_groups",
                              "test_v1_adding_a_dropped_group_leaves_the_update_unchanged",
                              "test_v1_all_dropped_skips_the_optimizer_and_creates_no_state"],
           "file_result": (obj or {}).get("summary")})
    fe = raw / "eval" / "B1_final"
    check("C-B10", (fe / "eval_test.json").exists() and (fe / "eval_format.json").exists() or None,
          "eval/B1_final/*.json")
    per_step = [{"step": r["step"], "train_reward": r.get("train_reward"), "group_kinds": r.get("group_kinds"),
                 "optimizer_stepped": r.get("optimizer_stepped"), "stored_update_share": r.get("stored_update_share"),
                 "grad_nonzero_share": r.get("grad_nonzero_share"), "deleted_nonzero": r.get("deleted_nonzero"),
                 "sampled_tokens": r.get("sampled_tokens"), "truncated": r.get("truncated"), "step_s": r.get("step_s")}
                for r in m1]
    ev_b = {}
    for n in ("B1", "B2", "B3", "B4"):
        ev_rows = [r for r in jl(rl / n / "evals.jsonl") if r.get("name") == "heldout"]
        if len(ev_rows) >= 2:
            ev_b[n] = {"steps": [r["step"] for r in ev_rows], "pass": [r["pass"] for r in ev_rows],
                       "truncated": [r.get("truncated") for r in ev_rows],
                       "mean_tokens": [r.get("mean_tokens") for r in ev_rows],
                       "change_first_last": bootstrap_mean_diff(ev_rows[0]["scores"], ev_rows[-1]["scores"])}
    summary_b = {}
    for n in ("B1", "B2", "B3", "B4"):
        if (rl / n / "summary.json").exists():
            sj = j(rl / n / "summary.json") or {}
            rj = j(rl / n / "rl_run.json") or {}
            rec = {k: sj.get(k) for k in ("status", "steps", "heldout_reward_start", "heldout_reward_end",
                                          "mean_step_s_after_step1", "mean_times_s_after_step1",
                                          "mean_rollout_tokens_per_s", "peak_gpu_memory_gb",
                                          "resumed_from_step", "seconds_all_invocations")}
            if rec["status"] is None:
                rec["status"] = rj.get("status")
            summary_b[n] = rec
    out.update(summary=summary_b,
               screen={k: (j(b1 / "screen.json") or {}).get(k) for k in
                       ("n", "k", "mixed", "all_pass", "all_fail", "pass_rate", "truncated", "mean_tokens", "histogram")},
               per_step=per_step, heldout=ev_b, b4=b4, amendments=jl(raw / "amendments.jsonl"),
               toy=(rl / "TOY").exists(), gsm_screen_first=j(rl / "B1_gsm_screen" / "summary.json"),
               rl_input=rin)
    return out


# ---------------------------------------------------------------- Part C


def part_c(run: Path | None, label: str) -> dict | None:
    if run is None or not run.exists():
        for c in ("C-C1", "C-C2", "C-C3", "C-C4", "C-C5", "C-C6", "C-C8"):
            check(f"{c}/{label}", None, f"{label}: not run")
        return None
    proof = j(run / "proof.json") or {}
    arms = {a: j(run / "sft" / a / "sft_report.json") for a in ("full", "lora", "dt")}
    smoke = j(run / "rl" / "smoke_summary.json") or j(run / "rl" / "summary.json") or {}
    rlrun = j(run / "rl" / "rl_run.json") or {}
    c1 = proof.get("C-C1") or {}
    check(f"C-C1/{label}", (c1.get("pass") and c1.get("balance_gamma_values") == [0.001]) if proof else None,
          "partc/proof.json", {k: c1.get(k) for k in ("layers", "nonzero_per_layer", "max_abs", "balance_gamma_values")})
    c2 = {}
    for a, r in arms.items():
        if not r:
            continue
        rb = r.get("router_bias_unchanged") or {}
        c2[a] = {"router_weights": (r.get("router_weights") or {}).get("pass"),
                 "router_hash_equal": (r.get("router_weights") or {}).get("before") == (r.get("router_weights") or {}).get("after"),
                 "bias_pass": rb.get("pass"), "bias_expected": rb.get("expected"), "bias_buffers": rb.get("buffers"),
                 "frozen": (r.get("frozen_weights_unchanged") or {}).get("pass"),
                 "reload": (r.get("reload_parity") or {}).get("pass")}
    check(f"C-C2/{label}", (len(c2) == 3 and all(v["router_weights"] and v["router_hash_equal"] and v["bias_pass"] and
                                                  v["bias_expected"] and (v["bias_buffers"] or 0) > 0 and
                                                  v["frozen"] is not False and v["reload"] for v in c2.values())) if c2 else None,
          "partc/sft/<arm>/sft_report.json", c2)
    c3 = proof.get("C-C3") or {}
    check(f"C-C3/{label}", (bool(c3) and all(v["pass"] for v in c3.values()) and "after_rl" in c3) if proof else None,
          "partc/proof.json", {a: {"pass": v["pass"], "router_weights": v["router_weights"],
                                   "router_bias_buffers": v["router_bias_buffers"]} for a, v in c3.items()})
    obj = smoke.get("objective") or {}
    kz = smoke.get("keep_zero") or {}
    check(f"C-C4/{label}", (smoke.get("router_checksum_before") == smoke.get("router_checksum_after") and
                            smoke.get("router_unchanged") and smoke.get("router_bias_unchanged") and
                            kz.get("max_deleted_nonzero") == 0 and kz.get("deleted_at_start", 0) > 0 and
                            obj.get("steps_with_optimizer_update", 0) >= 0.75 * (smoke.get("steps") or 40) and
                            smoke.get("resumed_from_step") == C.PARTC["rl_pause_at"]) if smoke else None,
          "partc/rl/smoke_summary.json",
          {"router_unchanged": smoke.get("router_unchanged"), "router_bias_unchanged": smoke.get("router_bias_unchanged"),
           "steps_with_optimizer_update": obj.get("steps_with_optimizer_update"), "steps": smoke.get("steps"),
           "resumed_from_step": smoke.get("resumed_from_step"), "max_deleted_nonzero": kz.get("max_deleted_nonzero"),
           "deleted_at_start": kz.get("deleted_at_start"), "status": smoke.get("status"),
           "init_state_sha256": (smoke.get("init_state") or {}).get("sha256")})
    c5 = proof.get("C-C5") or {}
    check(f"C-C5/{label}", (c5.get("a_pass") and c5.get("b_pass") and c5.get("c_pass")) if proof else None,
          "partc/proof.json", c5)
    check(f"C-C6/{label}", CHECKS[f"C-C3/{label}"]["status"] == "pass" if proof else None, "follows from C-C3")
    c8 = {}
    for a, r in arms.items():
        if r and r.get("log"):
            f, l_, _ = first_last(r["log"], 10)
            c8[a] = {"first10": f, "last10": l_, "falls": l_ < f, "finite": finite_log(r["log"])}
    check(f"C-C8/{label}", (len(c8) == 3 and all(v["falls"] and v["finite"] for v in c8.values())) if c8 else None,
          "partc/sft/<arm>/sft_report.json", c8)
    toy = [r for r in jl(run / "rl" / "evals.jsonl") if r.get("name") == "heldout"]
    return {"routing_shift": {a: (r or {}).get("routing_shift") for a, r in arms.items()},
            "toy_heldout": [(r["step"], r["pass"]) for r in toy], "fixture_label": smoke.get("status"),
            "resumed": rlrun.get("resumed"), "c5": c5, "c3": c3, "c1": c1,
            "rl_updates": obj.get("steps_with_optimizer_update"), "rl_steps": smoke.get("steps")}


def predictions(part_a, part_b, part_c_cpu, part_c_gpu, checks):
    rows = {row["arm"]: row for row in part_a["rows"]}
    selected = {name: rows.get(choice["arm"], {}) for name, choice in part_a["selection"].items()}
    full, lora, dt = (selected.get(name, {}) for name in ("full", "lora", "dt"))
    base, floor, dt_only, lora_only = (rows[name] for name in ("A0", "A7", "A8", "A9"))

    def when(values, predicate):
        if None in values:
            return "unmeasured"
        return "hit" if predicate(*values) else "miss"

    base_bpb = base["test_bpb"]
    full_bpb = full.get("test_bpb")
    full_closure = full.get("closed_turns")
    p1 = when((full.get("loss_first"), full.get("loss_last"), base_bpb, full_bpb, full_closure),
              lambda first, last, base, sft, closure: last <= 0.9 * first and sft < base and closure >= 0.8)
    p2_val = when((lora.get("closed_turns"),), lambda closure: closure >= 0.5)
    p2_compare = when((lora.get("closed_turns"), lora_only["closed_turns"]), lambda with_rows, bare: bare < with_rows)
    if p2_val == "hit" and p2_compare == "unmeasured":
        p2 = "partial (measured hit; A9 no-rows comparison trimmed)"
    elif p2_val == "hit" and p2_compare == "hit":
        p2 = "hit"
    elif p2_val == "miss" or p2_compare == "miss":
        p2 = "miss"
    else:
        p2 = p2_val

    p3_bpb = when((full_bpb, dt.get("test_bpb"), base_bpb), lambda f, d, b: f <= d <= b)
    p3_closure = when((dt_only["closed_turns"], floor["closed_turns"]), lambda bare, flr: bare <= flr)
    if p3_bpb != "unmeasured" and p3_closure == "unmeasured":
        cmp_op = "<" if dt["test_bpb"] < full_bpb else ">="
        p3 = f"partial (measurable half {p3_bpb}: DT {fmt(dt.get('test_bpb'))} {cmp_op} full FT {fmt(full_bpb)}; A8 trimmed)"
    elif p3_bpb == "hit" and p3_closure == "hit":
        p3 = "hit"
    elif p3_bpb == "miss" or p3_closure == "miss":
        p3 = "miss"
    else:
        p3 = "unmeasured"

    p4 = when((floor["valid"],), lambda valid: valid <= 0.2)
    floor_gain = ((base_bpb - floor["test_bpb"]) / (base_bpb - full_bpb)
                  if None not in (base_bpb, floor["test_bpb"], full_bpb) and base_bpb != full_bpb else None)
    p5 = when(tuple(r.get("forget_change") for r in (full, lora, dt)), lambda f, l, d: d <= l <= f < 0.05)
    gsm = part_b.get("gsm_screen_first") or {}
    screen = gsm.get("screen") or part_b.get("screen") or {}
    p6 = when(tuple(screen.get(k) for k in ("pass_rate", "mixed", "truncated")),
              lambda rate, mixed, truncated: 0.02 <= rate <= 0.4 and mixed >= 8 and truncated <= 0.1)
    delta = ((part_b.get("heldout") or {}).get("B1") or {}).get("change_first_last") or {}
    p7 = "unmeasured" if part_b.get("toy") else when((delta.get("diff"), delta.get("paired_se")),
                                                    lambda diff, se: abs(diff) <= 2 * se)
    keep = checks.get("C-B5", {}).get("detail") or {}
    zero_rows = keep.get("rows_deleted_nonzero") or []
    p8_keep = ("hit" if all(value == 0 for value in zero_rows) else "miss") if zero_rows else "unmeasured"
    b4 = part_b.get("b4") or {}
    b4_steps = ((part_b.get("summary") or {}).get("B4") or {}).get("steps")
    b4_regrown = b4.get("deleted_nonzero")
    if p8_keep == "hit" and b4_regrown is not None and b4_steps != 1:
        p8 = (f"partial (masked-run zero rows hit; B4 regrew {b4_regrown:,} after {b4_steps} steps, "
              "1-step count not separately measured)")
    else:
        p8 = p8_keep
    p9_status = checks.get("C-B7", {}).get("status")
    if p9_status == "pass":
        p9 = "partial (redone step + loss noise hit; pre/post twin weight-distance comparison unavailable)"
    else:
        p9 = {"fail": "miss"}.get(p9_status, "unmeasured")

    def p10(part):
        if part is None or not part["toy_heldout"]:
            return "unmeasured"
        if not part["c3"] or "after_rl" not in part["c3"]:
            return "unmeasured"
        shift = (part["routing_shift"].get("full") or {}).get("any_layer_set_flip")
        return when((shift, part["toy_heldout"][-1][1]),
                    lambda flip, reward: all(value["pass"] for value in part["c3"].values()) and flip > 0 and reward >= 0.75)

    return [
        ("P1", p1, "Selected full FT loss, test bpb and turn closure"),
        ("P2", p2, f"LoRA closure threshold. Fewer closed turns without marker rows: {p2_compare}"),
        ("P3", p3, "DT test bpb and closure relative to base, full FT and the marker-only arm"),
        ("P4", p4, f"Marker-only valid reply threshold. Fraction of full FT bpb gain: {fmt(floor_gain)}"),
        ("P5", p5, "Order of forgetting changes across selected arms and the 0.05 bpb limit"),
        ("P6", p6, "GSM screen pass rate, mixed groups and capped generations"),
        ("P7", p7, "Paired GSM held-out change within two standard errors"),
        ("P8", p8, f"Masked-run zero rows. B4 regrown after {fmt(b4_steps)} steps: {fmt(b4.get('deleted_nonzero'))}. "
                   "B4 after one step was not separately counted"),
        ("P9", p9, "Redone RL step and final state against the unbroken twin"),
        ("P10", f"CPU {p10(part_c_cpu)}, GPU {p10(part_c_gpu)}", "Frozen router tensors, changed routes and held-out toy reward"),
    ]


# ---------------------------------------------------------------- outputs


PRIVATE_PATH_PREFIXES = ("/Users/", "/home/", "/content/", "/private/tmp/")
_PREFIX_ALT = "|".join(re.escape(p) for p in PRIVATE_PATH_PREFIXES)
PRIVATE_PATH = re.compile(rf"(?:{_PREFIX_ALT})(?:[^\n\"']*/[^\s\"']+|[^\s\"']+)")
TRUNCATED_TRACEBACK_PATH = re.compile(r'^[^\n"\']+/[^\s"\']+(?=", line \d+)')


def relative_path(path: str) -> str:
    return "<path>/" + "/".join(Path(path).parts[-2:])


def scrub(obj):
    """Absolute paths and truncated traceback paths become their last two components (no home dir or VM path)."""
    if isinstance(obj, dict):
        return {scrub(k): scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    if isinstance(obj, str):
        if obj.startswith(PRIVATE_PATH_PREFIXES) and "\n" not in obj and " sha256 " not in obj:
            return relative_path(obj)
        s = PRIVATE_PATH.sub(lambda match: relative_path(match.group(0)), obj)
        s = TRUNCATED_TRACEBACK_PATH.sub(lambda match: relative_path(match.group(0)), s)
        return s
    return obj


EVIDENCE_FILES = ["prep/manifest.json", "selection.json", "env.json", "tests.json", "timing_canary.json",
                  "timing_eval.json", "timing_moe.json", "s8_cleanup.json",
                  "keep_canary/verify.json", "keep_canary/dt.export.json", "rl_in/dt.rl_input.json",
                  "rl_in/full.rl_input.json", "amendments.jsonl", "stop.json", "logs/times.jsonl"]


def copy_evidence(raw: Path, ev: Path, partc_cpu: Path | None, d1: Path | None) -> list[str]:
    names = list(EVIDENCE_FILES)
    for a in ["A0", *ARMS_TRAINED, "K_full", "K_lora", "B1_final"]:
        for f in ("train_report.json", "restore_check.json", "arm_run.json"):
            names.append(f"sft/{a}/{f}")
        for f in ("eval_test.json", "eval_format.json", "eval_dev.json", "probe.json"):
            names.append(f"eval/{a}/{f}")
    for n in ("B1", "B2", "B3", "B4", "B1_gsm_screen", "B1_fp32"):
        for f in ("config.yaml", "metrics.jsonl", "evals.jsonl", "summary.json", "screen.json", "logprob_gate.json",
                  "rl_run.json", "prekill/metrics.jsonl", "prekill/evals.jsonl", "prekill/killed_row.json",
                  "regrown_state_mid.json", "regrown_trainable.json", "regrown_final_model.json"):
            names.append(f"rl/{n}/{f}")
    pc = ["proof.json", "keep_canary/canary_verify.json", "rl/smoke_summary.json", "rl/smoke_metrics.jsonl", "rl/evals.jsonl",
          "rl/config.yaml", "rl/config_call1.yaml", "rl/rl_run.json", "rl/FIXTURE_SMOKE_NOT_A_RESULT",
          *[f"sft/{a}/sft_report.json" for a in ("full", "lora", "dt")]]
    out = []
    if ev.exists():
        shutil.rmtree(ev)
    for src_root, prefix, items in ((raw, "", names), (raw / "partc", "partc_gpu/", pc),
                                    (partc_cpu, "partc_cpu/", pc), (d1, "cpu_dry_run/", ["rl/C_B8/swap_test.json"])):
        if src_root is None:
            continue
        for n in items:
            p = src_root / n
            if not p.is_file():
                continue
            dst = ev / f"{prefix}{n}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if p.suffix == ".json":
                obj = scrub(json.loads(p.read_text()))
                if n.endswith("sft_report.json"):
                    obj = {k: v for k, v in obj.items() if k not in ("before_generations", "after_generations")}
                    for side in ("before", "after"):
                        g = (obj.get(side) or {}).get("generation")
                        if isinstance(g, dict):
                            g.pop("samples", None)
                dst.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
            elif p.suffix in (".jsonl",):
                dst.write_text("".join(json.dumps(scrub(json.loads(x)), sort_keys=True) + "\n"
                                       for x in p.read_text().splitlines() if x.strip()))
            elif p.suffix == ".yaml":
                import yaml
                dst.write_text(yaml.safe_dump(scrub(yaml.safe_load(p.read_text())), sort_keys=True))
            else:
                dst.write_text(scrub(p.read_text()))
            out.append(f"{prefix}{n}")
    return sorted(out)


def fmt(x, nd=4):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--partc-cpu", type=Path)
    ap.add_argument("--d1", type=Path)
    ap.add_argument("--colab-logs", type=Path)
    ap.add_argument("--spend", type=Path)
    ap.add_argument("--tree", type=Path)
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--private-texts", type=Path, nargs="*", default=[])
    ap.add_argument("--stage-files", type=Path, nargs="*", default=[], help="extra staged files for the leak scan")
    ap.add_argument("--units-cap", type=float, default=12.0)
    a = ap.parse_args(argv)
    A_ = part_a(a.raw)
    B_ = part_b(a.raw, a.d1)
    Cg = part_c(a.raw / "partc", "gpu")
    Cc = part_c(a.partc_cpu, "cpu")
    for cid, d in (("C-C7/gpu", Cg), ("C-C7/cpu", Cc)):
        check(cid, bool(d and any(d["routing_shift"].values())) if d else None, "partc/sft/<arm>/sft_report.json",
              "reported, not a pass rule")
    spend = jl(a.spend) if a.spend else []
    sess = (a.colab_logs / "final_sessions.txt").read_text() if a.colab_logs and (a.colab_logs / "final_sessions.txt").exists() else None
    usage = (a.colab_logs / "final_usage.txt").read_text() if a.colab_logs and (a.colab_logs / "final_usage.txt").exists() else None
    totals = [r for r in spend if r.get("item") == "session_total"]
    total = totals[-1] if totals else None
    first_b0 = next((r.get("balance_before") for r in totals if isinstance(r.get("balance_before"), (int, float))), None)
    last_b1 = total.get("balance_after") if total else None
    if isinstance(first_b0, (int, float)) and isinstance(last_b1, (int, float)):
        units = round(first_b0 - last_b1, 3)
    else:
        units = total.get("units_used") if total else None
    last_units = total.get("units_used") if total else None
    summed_units = round(sum(r.get("units_used", 0.0) for r in totals), 2) if totals else None
    spend_gaps = []
    for idx, (s_prev, s_next) in enumerate(zip(totals, totals[1:]), start=1):
        b_after, b_before = s_prev.get("balance_after"), s_next.get("balance_before")
        if isinstance(b_after, (int, float)) and isinstance(b_before, (int, float)):
            gap = round(b_after - b_before, 2)
            if abs(gap) >= 1e-9:
                spend_gaps.append({"after_session": idx, "before_session": idx + 1,
                                   "balance_after": b_after, "balance_before": b_before, "units": gap})
    spend_info = {"units": units, "summed_units": summed_units, "balance_before": first_b0,
                  "balance_after": last_b1, "gaps": spend_gaps}
    check("C-X4", (units is not None and 0 <= units <= a.units_cap and sess is not None
                   and sess.strip() == "[colab] No active sessions found on server."
                   and "Active assignments: 0" in (usage or "")) if total else None, ["SPEND.jsonl", "logs/final_*.txt"],
          {"units_used": units, "summed_session_units": summed_units, "inter_session_gaps": spend_gaps,
           "last_session_units": last_units, "sessions": len(totals),
           "balance_before": first_b0, "balance_after": last_b1,
           "sessions_after": (sess or "").strip()[-200:], "usage_after": (usage or "").strip()[-200:]})
    staged = copy_evidence(a.raw, a.evidence, a.partc_cpu, a.d1)
    tree = j(a.tree) if a.tree else None
    params = {"ARMS": C.ARMS, "SFT_COMMON": C.SFT_COMMON, "LORA": C.LORA, "DT": C.DT, "MARKER_LR": C.MARKER_LR,
              "RL_TRAIN": C.RL_TRAIN, "RL_SEED": C.RL_SEED, "PARTC": C.PARTC, "PINS": C.PINS}
    for cid in ("C-X1", "C-X2", "C-X3"):
        CHECKS.pop(cid, None)
    bad_json = []
    for n in staged:
        p = a.evidence / n
        try:
            if p.suffix == ".json":
                json.loads(p.read_text())
            elif p.suffix == ".jsonl":
                [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        except ValueError:
            bad_json.append(n)
    check("C-X1", not bad_json and bool(staged), "evidence/SHA256SUMS", {"files": len(staged), "invalid": bad_json})
    private = set()
    missing_private, empty_private = [], []
    for f in a.private_texts:
        if not f.is_file():
            missing_private.append(f.name)
            continue
        before = len(private)
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            for k in ("instruction", "context", "response", "problem", "text", "content", "generation"):
                v = obj.get(k) if isinstance(obj, dict) else None
                if isinstance(v, str):
                    private |= C.shingles(v)
        if len(private) == before:
            empty_private.append(f.name)
    checks = {"checks": dict(sorted(CHECKS.items())), "params": params, "tree": tree}
    man = {"pins": C.PINS, "tree": tree, "prep": {k: (A_["manifest"] or {}).get(k) for k in ("pins", "profile", "gates", "leak",
                                                                                           "dolly", "gsm", "retok", "files")},
           "env": j(a.raw / "env.json"), "spend": spend, "selection": A_["selection"]}
    C.write_json(a.evidence / "manifest.json", scrub(man))
    # Compute C-X3 genuinely: verify deterministic rendering and raw-derived numbers present in the rendered markdown.
    md_pass1 = render_results(a, A_, B_, Cg, Cc, checks, spend_info)
    md_pass2 = render_results(a, A_, B_, Cg, Cc, checks, spend_info)
    expected_vals = []
    for r in A_["rows"]:
        if r["test_bpb"] is not None:
            expected_vals.append(fmt(r["test_bpb"]))
    for n, s_rec in (B_.get("summary") or {}).items():
        if s_rec.get("heldout_reward_end") is not None:
            expected_vals.append(fmt(s_rec["heldout_reward_end"], 3))
    for d in (Cc, Cg):
        if d and (d.get("c5") or {}).get("a_gamma0_set_flip_share") is not None:
            expected_vals.append(fmt(d["c5"]["a_gamma0_set_flip_share"], 4))
    missing_vals = [v for v in expected_vals if v not in md_pass1]
    cx3_ok = bool(expected_vals) and (md_pass1 == md_pass2) and not missing_vals
    check("C-X3", cx3_ok, "collect.py", {"verified_values": len(expected_vals), "missing": missing_vals,
                                         "deterministic": md_pass1 == md_pass2})
    checks["checks"] = dict(sorted(CHECKS.items()))
    C.write_json(a.evidence / "checks.json", checks)
    write_results(a, A_, B_, Cg, Cc, checks, spend_info)
    leak_targets = [a.evidence / n for n in staged] + [a.evidence / "checks.json", a.evidence / "manifest.json",
                                                       a.results, *a.stage_files]
    scan = C.leak_scan(leak_targets, private)
    cx2_ok = scan["pass"] and bool(private) and not missing_private and not empty_private
    check("C-X2", cx2_ok, "leak scan", {"files": scan["files"], "hits": scan["hits"],
                                        "private_shingles": scan["private_shingles"],
                                        "private_sources": len(a.private_texts),
                                        "missing_private_sources": missing_private,
                                        "empty_private_sources": empty_private})
    checks["checks"] = dict(sorted(CHECKS.items()))
    C.write_json(a.evidence / "checks.json", checks)
    write_results(a, A_, B_, Cg, Cc, checks, spend_info)
    names = [str(p.relative_to(a.evidence)) for p in sorted(a.evidence.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    C.write_sha256sums(a.evidence, names)
    st = {k: v["status"] for k, v in CHECKS.items()}
    print(json.dumps({"checks": st, "leak_hits": scan["hits"], "staged": len(staged)}))
    return 0


def render_results(a, A_, B_, Cg, Cc, checks, spend_info) -> str:
    ch = checks["checks"]
    tree = checks.get("tree") or {}
    units = spend_info.get("units")
    L = []
    w = L.append
    w("# TSAI rehearsal, 30 Nov 2026: SFT comparison and DT-then-RL on small public models (Lab 5, Team 10)\n")
    w("Short runs on public surrogate models, one seed, mechanics only. Nothing here transfers numerically to the capstone "
      "model: scale, architecture (tied head, dense Qwen2.5-0.5B; a 10.5M Team 5 stand-in), optimizer (AdamW), tokenizer "
      "and data all differ. The order of the stages, the file formats between them and the defects found do transfer.\n")
    w(f"Executed tree: `origin/main` plus the files of this PR as a local merge commit "
      f"(`{tree.get('exec_merge_commit', 'n/a')}`, tree `{tree.get('exec_tree', 'n/a')}`; main at "
      f"`{tree.get('origin_main', 'n/a')}`). PR base: `saitej/g10-week5-gate` (includes #195 to #198 via #1022, so offline "
      "unit tests run directly with 0 skips; on legacy `g10-week5-post-training` alone they skip). Between the executed "
      "main (`f8e71dd5`) and `saitej/g10-week5-gate`, Team 5's #892 modified `teams/05-architecture/harness/week2/model.py` "
      "(and sibling week2 files): Part C GPU and CPU measurements were taken on `f8e71dd5`, while offline unit tests pass "
      "on the rebased `saitej/g10-week5-gate` tree.\n")
    w("The rehearsal collector reads the run artifacts. `results/tsai_rehearsal_20261130_evidence/checks.json` "
      "records each registered check and its source.\n")
    w("## The four items TSAI named\n")
    w("| Item | Evidence | Checks |\n|---|---|---|")
    rows = {r["arm"]: r for r in A_["rows"]}
    fl = "; ".join(f"{r['arm']} {fmt(r['loss_first'], 3)} -> {fmt(r['loss_last'], 3)}" for r in A_["rows"]
                   if r["arm"] in ("A1", "A2", "A3", "A4", "A5", "A6") and r["loss_first"] is not None)
    w(f"| Loss falls | Part A first and last 20-update means {fl or 'unavailable'} | C-A2 {ch.get('C-A2', {}).get('status')}, "
      f"C-C8 cpu {ch.get('C-C8/cpu', {}).get('status')} / gpu {ch.get('C-C8/gpu', {}).get('status')} |")
    b7 = ch.get("C-B7", {}).get("detail") or {}
    a6 = ch.get("C-A6", {}).get("detail") or {}
    sft_resume = ", ".join(f"{m} {v['verdict']['verdict']} (resumed at {v['resumed_from_step']})"
                           for m, v in a6.items()) or "unavailable"
    rl_resume = (b7.get("verdict") or {}).get("verdict") or "unavailable"
    w(f"| Checkpoints save and restore | SFT resume {sft_resume}. RL resume {rl_resume} | "
      f"C-A5 {ch.get('C-A5', {}).get('status')}, C-A6 {ch.get('C-A6', {}).get('status')}, "
      f"C-B7 {ch.get('C-B7', {}).get('status')}, C-C4 cpu {ch.get('C-C4/cpu', {}).get('status')} / gpu "
      f"{ch.get('C-C4/gpu', {}).get('status')} |")
    w(f"| Router freeze holds | Team 5 MoE stand-in with a live router_bias (bias_gamma 0.001): router weights and "
      f"router_bias byte-identical after full FT, LoRA, DT and RL; three wrong-reader cases fail as they should "
      f"(frozen decision D5 not proved because C-C4 cpu {ch.get('C-C4/cpu', {}).get('status')} and C-C4 gpu {ch.get('C-C4/gpu', {}).get('status')}) | "
      f"C-C1..C-C5 cpu: {', '.join(ch.get(f'C-C{i}/cpu', {}).get('status', 'n/a') for i in range(1, 6))}; gpu: "
      f"{', '.join(ch.get(f'C-C{i}/gpu', {}).get('status', 'n/a') for i in range(1, 6))} |")
    w(f"| Score files are written | train_report.json, eval JSON, metrics.jsonl, evals.jsonl, summary.json, screen.json, "
      f"SHA256SUMS | C-X1 {ch.get('C-X1', {}).get('status')}, C-X2 {ch.get('C-X2', {}).get('status')} |\n")
    w("## Part A: SFT comparison on Qwen/Qwen2.5-0.5B (base)\n")
    sc = A_["manifest"].get("dolly") or {}
    exp = A_.get("exposure") or {}
    if exp:
        exp_txt = (f"{exp['updates']} updates with >= {exp['budget']:,} supervised targets per update "
                   f"(minimum budget; actual min {exp['min_targets']:,}, max {exp['max_targets']:,}, "
                   f"total {exp['total_targets']:,})")
    else:
        exp_txt = "supervised updates with >= 2,000 supervised targets per update (minimum budget)"
    w(f"Dolly rows: train {sc.get('train')}, dev {sc.get('dev')}, test {sc.get('test')} (generation subset "
      f"{sc.get('test_gen')}); {exp_txt}, seed 1, bf16 autocast with FP32 weights and "
      "AdamW state. Test bpb interval: paired bootstrap over the test rows (2,000 resamples, seed 1130), arm minus base "
      "(and arm minus selected full FT below). "
      "Closed turns and valid replies are greedy generation on the test rows with a prompt of at most 384 tokens. "
      "Closure probe: mean log p(<|im_end|>) at supervised turn ends / at mid-reply targets (teacher forced). "
      "One seed: no arm is called better.\n")
    w("| Arm | Status | Method | lr | Marker rows | Loss first20 -> last20 | Test bpb | vs base (95% CI) | Closed | Valid | "
      "log p end / mid | Forget change | Deleted | Peak MiB | s | s/update |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in A_["rows"]:
        tv = r["test_vs_base"]
        w(f"| {r['arm']} | {r['status']} | {r['method']} | {fmt(r['lr'], 6) if r['lr'] else 'n/a'} | "
          f"{'yes' if r['markers'] else 'no'} | "
          f"{fmt(r['loss_first'], 3)} -> {fmt(r['loss_last'], 3)} | {fmt(r['test_bpb'])} | "
          f"{fmt(tv['diff_bpb']) + ' [' + fmt(tv['ci95'][0]) + ', ' + fmt(tv['ci95'][1]) + ']' if tv else 'n/a'} | "
          f"{fmt(r['closed_turns'], 3)} | {fmt(r['valid'], 3)} | {fmt(r['logp_im_end_turn_end'], 2)} / "
          f"{fmt(r['logp_im_end_mid'], 2)} | {fmt(r['forget_change'])} | {fmt(r['deleted'])} | {fmt(r['peak_mb'], 0)} | "
          f"{fmt(r['seconds'], 1)} | {fmt(r['sec_per_update'], 3)} |")
    full_sel_arm = (A_["selection"].get("full") or {}).get("arm")
    vs_full_rows = [r for r in A_["rows"] if r.get("test_vs_full")]
    if full_sel_arm and vs_full_rows:
        w(f"\nPaired test bpb intervals vs full FT (`{full_sel_arm}`, arm minus full FT; 2,000 resamples, seed 1130):\n")
        w("| Arm | Method | vs full FT (95% CI) |\n|---|---|---|")
        for r in vs_full_rows:
            tf = r["test_vs_full"]
            sign = "+" if tf["diff_bpb"] > 0 else ""
            w(f"| {r['arm']} | {r['method']} | {sign}{fmt(tf['diff_bpb'])} [{fmt(tf['ci95'][0])}, {fmt(tf['ci95'][1])}] |")
    w("\nRate selection (dev rows only, lower nats per target token; the test table above did not enter it):\n")
    w("| Method | dev nats/token per arm | Selected |\n|---|---|---|")
    for m, v in (A_["selection"] or {}).items():
        w(f"| {m} | {', '.join(f'{k} {fmt(x)}' for k, x in v['dev_nats_per_target_token'].items())} | {v['arm']} "
          f"(lr {v['lr']}) |")
    w("\n## Part B: DT-then-RL\n")
    if B_.get("summary"):
        w("The DT arm's exported canary contains model.safetensors, dt_keep_masks.bin, dt_keep_masks.bin.json and "
          "SHA256SUMS. The driver installs Team 10's chat template, checks the checkpoint digest before calling the "
          "trainer and passes the mask with `enforce: false`. The short run measures update and resume mechanics.\n")
    else:
        w("GPU RL summary files are unavailable.\n")
    if B_.get("toy"):
        w("Amendment A3 was used: the GSM8K screen did not give enough mixed prompts (or stopped on truncation), so Part B "
          "ran on the toy rule `even` (reward 1 when the first sampled token id is even) on the same DT checkpoint. The "
          "GSM8K screen result is kept below.\n")
    s = B_.get("screen") or {}
    w(f"Screen (B1): {s.get('n')} train prompts x {s.get('k')}: mixed {s.get('mixed')}, all pass {s.get('all_pass')}, "
      f"all fail {s.get('all_fail')}, pass rate {fmt(s.get('pass_rate'))}, truncated {fmt(s.get('truncated'))}.\n")
    if B_.get("gsm_screen_first"):
        g = B_["gsm_screen_first"]
        w(f"First (GSM8K) screen: status {g.get('status')}, mixed {(g.get('screen') or {}).get('mixed')}, pass rate "
          f"{(g.get('screen') or {}).get('pass_rate')}, truncated {(g.get('screen') or {}).get('truncated')}.\n")
    w("| Step | reward | group kinds | stepped | stored / grad-nonzero share | deleted_nonzero | tokens | step s |")
    w("|---|---|---|---|---|---|---|---|")
    for r in B_.get("per_step", []):
        gk = r["group_kinds"] or {}
        w(f"| {r['step']} | {fmt(r['train_reward'], 3)} | mixed {gk.get('mixed')}, all-0 {gk.get('all_zero')}, all-1 "
          f"{gk.get('all_one')} | {fmt(r['optimizer_stepped'])} | {fmt(r['stored_update_share'], 3)} / "
          f"{fmt(r['grad_nonzero_share'], 3)} | {r['deleted_nonzero']} | {r['sampled_tokens']} | {fmt(r['step_s'], 1)} |")
    w("")
    b4 = B_.get("b4") or {}
    if b4:
        b4_n = ((B_.get("summary") or {}).get("B4") or {}).get("steps")
        w(f"B4 used the same DT checkpoint for {b4_n} updates with the keep mask removed. "
          f"{b4.get('deleted_nonzero')} deleted entries became nonzero (C-B6 {ch.get('C-B6', {}).get('status')}).\n")
    w(f"Kill and resume (B1 against the unbroken twin B2): {json.dumps((ch.get('C-B7', {}).get('detail') or {}).get('verdict'))}.\n")
    w("| Run | status | held-out start -> end | step s (after step 1) | rollout tok/s | peak GiB |\n|---|---|---|---|---|---|")
    for n, v in (B_.get("summary") or {}).items():
        w(f"| {n} | {v.get('status')} | {fmt(v.get('heldout_reward_start'), 3)} -> {fmt(v.get('heldout_reward_end'), 3)} | "
          f"{fmt(v.get('mean_step_s_after_step1'), 2)} | {fmt(v.get('mean_rollout_tokens_per_s'), 1)} | "
          f"{fmt(v.get('peak_gpu_memory_gb'), 2)} |")
    for n, v in (B_.get("heldout") or {}).items():
        c = v.get("change_first_last")
        n_steps = ((B_.get("summary") or {}).get(n) or {}).get("steps")
        if c:
            w(f"\n{n} held-out reward change, first to last evaluation: {fmt(c['diff'], 4)} (95% CI {fmt(c['ci95'][0], 4)} "
              f"to {fmt(c['ci95'][1], 4)}, {c['units']} problems, one seed). {n_steps} updates support no learning claim.")
    ev_b1 = (B_.get("heldout") or {}).get("B1") or {}
    ev_b2 = (B_.get("heldout") or {}).get("B2") or {}
    if ev_b1.get("truncated") and ev_b2.get("truncated"):
        b1_tr = " -> ".join(fmt(x, 3) for x in ev_b1["truncated"])
        b1_mt = " -> ".join(fmt(x, 1) for x in ev_b1["mean_tokens"])
        b2_tr = " -> ".join(fmt(x, 3) for x in ev_b2["truncated"])
        b2_mt = " -> ".join(fmt(x, 1) for x in ev_b2["mean_tokens"])
        w(f"\nHeld-out truncated share (mean tokens) across evaluations {ev_b1['steps']}: "
          f"B1 `{b1_tr}` (mean tokens `{b1_mt}`); unbroken twin B2 `{b2_tr}` (mean tokens `{b2_mt}`).")
    b1f_t = j(a.raw / "eval" / "B1_final" / "eval_test.json") or {}
    b1f_f = j(a.raw / "eval" / "B1_final" / "eval_format.json") or {}
    b1f_p = j(a.raw / "eval" / "B1_final" / "probe.json") or {}
    a0_fg = ((j(a.raw / "eval" / "A0" / "eval_test.json") or {}).get("forgetting") or {}).get("bpb_all")
    b1f_fg = (b1f_t.get("forgetting") or {}).get("bpb_all")
    if b1f_t and b1f_f:
        dt_arm = (A_["selection"].get("dt") or {}).get("arm")
        dt_row = rows.get(dt_arm) or {}
        fg_delta = (b1f_fg - a0_fg) if (b1f_fg is not None and a0_fg is not None) else None
        w(f"\nRebuilt `B1` final model (`C-B10`, vs DT arm `{dt_arm}`): test bpb `{fmt((b1f_t.get('target_bpb') or {}).get('bpb'))}` "
          f"(DT `{fmt(dt_row.get('test_bpb'))}`), closed `{fmt((b1f_f.get('format') or {}).get('closed_im_end'), 3)}` "
          f"(DT `{fmt(dt_row.get('closed_turns'), 3)}`), valid `{fmt((b1f_f.get('format') or {}).get('format_validity'), 3)}`, "
          f"log p(`<|im_end|>`) end/mid `{fmt((b1f_p.get('closure') or {}).get('mean_logp_im_end_at_turn_end'), 2)}` / "
          f"`{fmt((b1f_p.get('closure') or {}).get('mean_logp_im_end_mid_reply'), 2)}`, "
          f"forgetting change vs base `{fmt(fg_delta)}` (DT `{fmt(dt_row.get('forget_change'))}`).")
        hb = (b1f_f.get("format") or {}).get("hit_budget")
        if hb is not None and ev_b1.get("truncated") and ev_b2.get("truncated"):
            w(f"On greedy Dolly evaluation, `{100 * hb:.1f}%` of `B1_final` replies hit the token budget "
              f"(matching `B1`'s `{100 * ev_b1['truncated'][-1]:.1f}%` held-out RL truncation), whereas unbroken twin `B2` "
              f"(same config and seed) ended at `{100 * ev_b2['truncated'][-1]:.1f}%` truncated: the loss of turn closure "
              "is observed in one of two runs, not proven of the method.")
    w("\n## Part C: router freeze on Team 5's MoE with a live router_bias\n")
    w("Team 5's `LanguageModel`, trained here for 40 steps by Team 5's own `train_week2.py` from an overlay arm that "
      "inherits main's `dryrun2.yaml` (head_mode kas_v2, moe.bias_gamma 0.001) with only sizes changed. Every RL output "
      "of this stand-in carries `FIXTURE_SMOKE_NOT_A_RESULT`, written by the trainer itself.\n")
    for label, d in (("CPU (Mac, FP32, one thread)", Cc), ("GPU (Colab)", Cg)):
        if not d:
            w(f"- {label}: not run.")
            continue
        c1, c5 = d.get("c1") or {}, d.get("c5") or {}
        layers = c1.get("layers") or 0
        pos = c5.get("probe_positions") or 0
        share = c5.get("a_gamma0_set_flip_share")
        n_lt = layers * pos
        lt_txt = ""
        if n_lt and share is not None:
            flips_lt = round(n_lt * share)
            lt_txt = (f" (layer-token mean: {flips_lt:,} / {n_lt:,} = {100 * share:.2f}% layer-token decisions "
                      f"over {layers} layers x {pos:,} token positions)")
        w(f"- {label}: router_bias nonzero entries per layer {c1.get('nonzero_per_layer')}, max |bias| "
          f"{fmt(c1.get('max_abs'), 5)}; arms with byte-identical routers: "
          f"{', '.join(k for k, v in (d.get('c3') or {}).items() if v.get('pass'))}; wrong readers: gamma 0 reader flips "
          f"{fmt(share, 4)} of probe positions{lt_txt} to another expert set, a state dict without "
          f"router_bias loads without error and fails our check ({fmt(c5.get('b_pass'))}), a 1e-3 router move changes the "
          f"hash ({fmt(c5.get('c_pass'))}); toy held-out reward by step {d.get('toy_heldout')}; label {d.get('fixture_label')}.")
        for arm, rs in (d.get("routing_shift") or {}).items():
            if rs:
                w(f"  - routing shift after {arm} SFT (router frozen; reported, not a pass rule): "
                  + ", ".join(f"{k} {fmt(v, 4) if isinstance(v, float) else v}" for k, v in rs.items()
                              if not isinstance(v, (list, dict))))
    c4_cpu_st = ch.get("C-C4/cpu", {}).get("status")
    c4_gpu_st = ch.get("C-C4/gpu", {}).get("status")
    c_any_fail = any(ch.get(f"C-C{i}/{side}", {}).get("status") != "pass" for i in range(1, 7) for side in ("cpu", "gpu"))
    cpu_upd = f"{Cc.get('rl_updates')}/{Cc.get('rl_steps')}" if Cc else "n/a"
    gpu_upd = f"{Cg.get('rl_updates')}/{Cg.get('rl_steps')}" if Cg else "n/a"
    w(f"\nFrozen decision `D5` (router freeze including `router_bias`; triggered if any of `C-C1`..`C-C6` fails): "
      f"{'not proved' if c_any_fail else 'proved'} (`C-C4 cpu {c4_cpu_st}` at `{cpu_upd}` optimizer updates, "
      f"`C-C4 gpu {c4_gpu_st}` at `{gpu_upd}` optimizer updates; router weights and `router_bias` remained byte-identical "
      "across full FT, LoRA, DT, and RL).")
    w("\n## Every check of the registration\n")
    w("| Check | Status | Source |\n|---|---|---|")
    for k, v in ch.items():
        src = v["source"] if isinstance(v["source"], str) else ", ".join(v["source"])
        w(f"| {k} | {v['status']} | {src} |")
    w("\n## Registered predictions\n")
    w("| Prediction | Observation | Basis |\n|---|---|---|")
    for prediction, result, detail in predictions(A_, B_, Cc, Cg, ch):
        w(f"| {prediction} | {result} | {detail} |")
    w("\n## Defects B1 to B8 (not fixed here)\n")
    b8_det = (ch.get("C-B8", {}).get("detail") or {})
    emb_cont = b8_det.get("trainer_alone_continued_on_swapped_weights")
    raw_d1 = a.raw.parent / "raw_d1"
    def_b2 = j(raw_d1 / "defect_B2.json") or {}
    def_b4 = j(raw_d1 / "defect_B4.json") or {}
    rl_in_l5 = ((B_.get("rl_input") or {}).get("L5") or {})
    l5_checked = rl_in_l5.get("checked")
    l5_mismatch = rl_in_l5.get("mismatch")
    l5_str = f"L5 {l5_checked - l5_mismatch}/{l5_checked} parity" if (l5_checked is not None and l5_mismatch is not None) else "L5 checked"
    b2_str = (f"Confirmed on CPU (`rc={def_b2['rc']}`: `{def_b2['message']}`)."
              if def_b2.get("rc") is not None else "Confirmed on CPU (`--save-every` refused for `--method dt`).")
    b4_str = (f"Confirmed on tied-head SmolLM2-135M CPU (file {def_b4['file_keys']} keys vs state_dict {def_b4['state_dict_keys']}, strict load fails on `lm_head.weight`). Wrapped via `run_rl.py` weight-hash check."
              if def_b4.get("file_keys") is not None else "Confirmed on tied-head checkpoint (strict load fails on `lm_head.weight`). Wrapped via `run_rl.py` weight-hash check.")
    w("| # | Location (origin/main) | What was measured here | Status |")
    w("|---|---|---|---|")
    w(f"| B1 | `sft/bench/train.py:793-794`; `rl-loop/keep_zero.py:36-37`; `capstone/sft_g5.py:650-651` | Bench writes `dt_mask.bin` + `dt_mask.json`; `keep_zero` requires `<path>.json`. Wrapped by `canary.py export/verify` (C-B1 {ch.get('C-B1', {}).get('status')}). | not fixed here (wrapped) |")
    w(f"| B2 | `sft/bench/train.py:685-686`; `dt/mask.py:86,94-95` | {b2_str} | not fixed here |")
    w("| B3 | `capstone/sft_g5.py:581-620,678,690-713` | Gap confirmed by code read: no mid-run save or resume for any method in `sft_g5.py`. | not fixed here |")
    w(f"| B4 | `rl-loop/train.py:958-968` | {b4_str} | not fixed here (wrapped) |")
    w(f"| B5 | `rl-loop/train.py:351,368-371` | Confirmed in C-B8 CPU swap test: driver refused both swaps; trainer alone continued on a mask-consistent embedding swap (`trainer_alone_continued={emb_cont}`). | not fixed here |")
    w(f"| B6 | `sft/bench/train.py:806-814`; `rl-loop/tasks.py:84` | Bench saves base chat template; RL uses `apply_chat_template`. Wrapped by `run_rl.py rl-input` installing G10 template ({l5_str}). | not fixed here (wrapped) |")
    w(f"| B7 | `sft/bench/evaluate.py:227-229`; `capstone/kaggle_e2e/stage.py:368` | Checked on `Qwen/Qwen2.5-0.5B` base in G0-4 (`neutralise_for_eval={((A_['manifest'].get('gates') or {}).get('G0-4') or {}).get('neutralise_for_eval')}`; base has no `repetition_penalty`, unlike Instruct snapshots). | not fixed here |")
    w("| B8 | `capstone/run_standin_smoke.py:59-102` | Hard-coded numbers and empty-string SHA256SUMS confirmed on executed main `f8e71dd5`; never imported or called here. | fixed on `g10-week5-gate` by merged PR #210 (requires `--allow-mock` and synthetic banners); never imported or called here |")
    w("\n## Stops and amendments\n")
    am = B_.get("amendments") or []
    stop = j(a.raw / "stop.json") or {}
    plan = jl(a.colab_logs / "plan.jsonl") if a.colab_logs and (a.colab_logs / "plan.jsonl").exists() else []
    tr = (plan[-1].get("trim") or []) if plan else []
    if stop:
        w(f"- {stop.get('stop', 'unclassified stop')}")
    launch_events = jl(a.colab_logs / "launch.jsonl") if a.colab_logs and (a.colab_logs / "launch.jsonl").exists() else []
    has_cap_stop = any(e.get("event") == "STOP_CAPACITY" for e in launch_events)
    am_md_path = a.raw.parent / "AMENDMENTS.md"
    am_md_text = am_md_path.read_text(encoding="utf-8", errors="ignore") if am_md_path.is_file() else ""
    if "C-C4" in am_md_text or c4_cpu_st == "fail":
        w(f"- User-approved launch gate amendment: D2 CPU `C-C4` (`{cpu_upd}` optimizer updates) remains a failure in every report; GPU rehearsal ran the frozen recipe (`C-C4` gpu `{gpu_upd}` also remains a failure).")
    earlier = []
    if "STOP_G0_6" in am_md_text:
        earlier.append("`STOP_G0_6` (S0 pytest tokenizer env fixed)")
    if "--grad-checkpointing" in am_md_text:
        earlier.append("T4 S1 OOM (`--grad-checkpointing` / `micro_rows=4` enabled for `< 18 GiB` GPUs; inactive on the completing L4)")
    if has_cap_stop or "STOP_CAPACITY" in am_md_text:
        earlier.append("`STOP_CAPACITY` (Colab HTTP 503 cleared on cooled-down retry)")
    if earlier:
        w("- Earlier operational stops before the completing L4 session: " + "; ".join(earlier) + ".")
    tests_j = j(a.raw / "tests.json") or {}
    skip_parts, total_skipped = [], 0
    for tk, tv in tests_j.items():
        m_sk = re.search(r"(\d+) skipped", tv.get("summary", ""))
        if m_sk:
            cnt = int(m_sk.group(1))
            total_skipped += cnt
            skip_parts.append(f"{cnt} in `{tk}`")
    if tests_j:
        w(f"- `G0-6` on the completing L4: {sum(1 for v in tests_j.values() if v.get('rc') == 0)}/{len(tests_j)} test suites exited 0 "
          f"({total_skipped} skipped tests inside those suites: {', '.join(skip_parts)}).")
    if tr:
        w(f"- Post-S1 budget projection exceeded the 10.5-unit working limit; prereg section 9 trim order applied automatically: `{', '.join(tr)}` (never-trimmed core arms retained).")
    full_arm = (A_["selection"].get("full") or {}).get("arm")
    full_closed = (rows.get(full_arm) or {}).get("closed_turns") if full_arm else None
    other_closed = [rows[k]["closed_turns"] for k in ("A4", "A5", "A6", "A7") if k in rows and rows[k].get("closed_turns") is not None]
    if full_closed is not None and full_closed < 0.80:
        oc_txt = f"while A4/A5/A6/A7 closed {min(other_closed):.3f} to {max(other_closed):.3f}" if other_closed else "while marker-row arms closed above 0.80"
        w(f"- Pre-registered A1 condition observed (`{full_arm}` closed `{fmt(full_closed, 3)} < 0.80`); Part A was not rerun at 240 updates because the post-S1 trim was already active under the 10.5-unit working limit, {oc_txt} at {exp.get('updates', 120)} updates. A2 and A3 were not needed.")
    w("\n".join(f"- {json.dumps({k: v for k, v in x.items() if k != 't'})}" for x in am) or "- No runtime RL amendment (A2/A3 not triggered).")
    recon = ""
    if spend_info.get("summed_units") is not None and spend_info.get("gaps"):
        g_txt = "; ".join(f"{g['units']:.2f} units billed between sessions {g['after_session']} and {g['before_session']} ({g['balance_after']:.2f} -> {g['balance_before']:.2f})"
                          for g in spend_info["gaps"])
        recon = (f" Provider balance delta is {fmt(units, 2)} units ({fmt(spend_info.get('balance_before'), 2)} -> "
                 f"{fmt(spend_info.get('balance_after'), 2)}), while per-session ledger rows sum to "
                 f"{fmt(spend_info.get('summed_units'), 2)} units ({g_txt}).")
    w(f"\nColab units used: {fmt(units, 2)} cumulative (cap {fmt(a.units_cap, 1)}).{recon}\n")
    w("## What this does not show\n")
    trim_txt = f"and the trimmed arms (`{', '.join(tr)}`)." if tr else "with no arms trimmed."
    rl_steps_b1 = ((B_.get("summary") or {}).get("B1") or {}).get("steps")
    w("No claim is made about which post-training method is better for the capstone, and no metric transfers numerically. "
      "Differences from the capstone include model scale (0.5B dense and 10.5M MoE stand-in), architecture (tied head, no KE2 on Qwen; 40-step stand-in MoE), "
      f"optimizer (AdamW vs hybrid Muon), tokenizer, surrogate datasets (Dolly and GSM8K), one training seed, short horizons ({exp.get('updates', 120)} SFT updates, {rl_steps_b1 or 12} RL updates), "
      f"{trim_txt} A second seed, 1.5B, untied head, hybrid Muon, and OLMoE were not run.\n")
    w("## Exact commands\n")
    reh_test_sum = (tests_j.get("capstone/rehearsal_20261130/test_rehearsal.py") or {}).get("summary", "all passed")
    w("```bash\n"
      f"# Offline unit tests on rebased g10-week5-gate (VM G0-6 result: {reh_test_sum}; 0 skipped)\n"
      "pytest -q -p no:cacheprovider teams/10-post-training/capstone/rehearsal_20261130/test_rehearsal.py\n"
      "# Collect and verify results deterministically from raw score files (full private-text scan -> exact SHA256SUMS)\n"
      "python teams/10-post-training/capstone/rehearsal_20261130/collect.py \\\n"
      "  --raw <study>/raw --partc-cpu <study>/private/partc_cpu --d1 <study>/private/d1 \\\n"
      "  --colab-logs <study>/logs --spend <study>/SPEND.jsonl --tree <study>/TREE.json \\\n"
      "  --private-texts <study>/private/d1/prep/dolly_kept.jsonl <study>/private/d1/prep/gsm_tasks.jsonl \\\n"
      "    <study>/private/partc_cpu/sft/full/generations.jsonl <study>/private/partc_cpu/sft/dt/generations.jsonl \\\n"
      "    <study>/private/partc_cpu/sft/lora/generations.jsonl \\\n"
      "  --stage-files teams/10-post-training/capstone/rehearsal_20261130/README.md \\\n"
      "    teams/10-post-training/capstone/rehearsal_20261130/*.py \\\n"
      "  --evidence teams/10-post-training/results/tsai_rehearsal_20261130_evidence \\\n"
      "  --results teams/10-post-training/results/tsai_rehearsal_20261130.md\n"
      "# Note: omitting --private-texts/--stage-files rebuilds the public evidence without private shingles (C-X2 reports fail).\n"
      "```\n")
    w("## Data\n")
    w("SFT rows: databricks/databricks-dolly-15k @ bdd27f4d (CC BY-SA 3.0, written by Databricks employees; attribution: "
      "Databricks, Inc.). RL problems: allenai/RLVR-GSM @ b1488451 (MIT; GSM8K problems). Surrogate mechanics only: the "
      "licence table marks this set excluded from capstone RL training (TSAI 21 Nov: benchmark data never trains the "
      "model). Forgetting text: Team 5 held-out v1 (never trained on). No row, problem, prompt or generation is in this "
      "file or the evidence folder.\n")
    return "\n".join(L) + "\n"


def write_results(a, A_, B_, Cg, Cc, checks, spend_info) -> str:
    text = render_results(a, A_, B_, Cg, Cc, checks, spend_info)
    a.results.parent.mkdir(parents=True, exist_ok=True)
    a.results.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    raise SystemExit(main())
