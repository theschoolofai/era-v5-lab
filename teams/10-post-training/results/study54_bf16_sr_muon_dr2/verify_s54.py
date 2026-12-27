"""Verify Study 54 aggregate JSONs using only Python 3.9+ standard libraries."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ARMS = {
    "Base_DR2": (1234, None, None),
    "SFT_FP32Master_4e3": (1234, 4e-3, "fp32_master"),
    "SFT_BF16_RTN_4e3": (1234, 4e-3, "bf16_rtn"),
    "SFT_BF16_SR_4e3": (1234, 4e-3, "bf16_sr"),
    "LowLR_FP32Master_2e4": (1234, 2e-4, "fp32_master"),
    "LowLR_BF16_RTN_2e4": (1234, 2e-4, "bf16_rtn"),
    "LowLR_BF16_SR_2e4": (1234, 2e-4, "bf16_sr"),
    "LowLR_BF16_RTN_2e4_s4242": (4242, 2e-4, "bf16_rtn"),
    "LowLR_BF16_SR_2e4_s4242": (4242, 2e-4, "bf16_sr"),
}
ORACLE_GATE = {"eval_nll": 5.18, "eval_nll_tolerance": 0.030,
               "max_slice": 0.064, "max_slice_tolerance": 0.015}
DIAGNOSTICS = (1, 2, 10, 30, 61, 120, 180, 243)
SLICES = set("as bn code en gu hi kn math ml mr or pa sci ta te".split())
CHECKPOINT_SHA256 = "010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1"
ROUTER_SHA256 = "5c4704b2d2f31dc76e1a04b098fc056d14a9743924630489e1409357d027e17d"
INPUT_NAMES = {"checkpoint", "train", "dev", "heldout", "heldout_sources", "forgetting", "decoder", "closure_prompts"}
METRICS = ("eval_nll", "delta_bpb_all", "max_slice", "slices_gt_005", "code", "te",
           "cl45", "rep45", "peak_vram_mb", "delta_w_fro")
TELEMETRY = ("mean_delta_survival_ratio", "mean_frac_weights_moved",
             "mean_step_cos_vs_fp32", "optim_step_ms")
FORBIDDEN = re.compile(
    r"\b(?:NVIDIA|Tesla|GeForce|Quadro|AMD|Instinct|H100|H200|A100|A10G|A10|L40S|"
    r"L4|T4|V100|P100|B100|B200|GB200|GH200|MI300X|MI250X|RTX\s*\d+)\b"
    r"|\b\d+\s*(?:GB|GiB)\b|/(?:Users|home|content)/|s3://|https?://"
    r"|\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|__pycache__|\.pyc\b", re.I,
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def check_hygiene(value, path):
    if FORBIDDEN.search(value):
        raise ValueError(f"Hygiene violation in {path}")


def check_manifest(out):
    manifest = out / "SHA256SUMS.txt"
    require(manifest.is_file() and not manifest.is_symlink(), "missing manifest")
    allowed = {"run.json", *(f"arms/{name}.json" for name in ARMS)}
    seen = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(name in allowed and name not in seen and valid_digest(digest), "invalid manifest entry")
        target = out / name
        require(target.is_file() and not target.is_symlink() and not target.parent.is_symlink(),
                f"invalid report path {name}")
        require(sha256(target) == digest, f"SHA-256 mismatch for {name}")
        seen.add(name)
    visiting = list(out.rglob("*"))
    require(all(not p.is_symlink() for p in visiting), "symlink in output")
    found = {p.relative_to(out).as_posix() for p in visiting}
    require(found == seen | {"SHA256SUMS.txt", "arms"}, "unexpected or unhashed output entry")
    require("run.json" in seen and (out / "arms").is_dir(), "run metadata missing")
    return seen


def finite_num(value):
    return type(value) in (int, float) and math.isfinite(value)


def gate_oracle(row):
    return all(abs(row[key] - ORACLE_GATE[key]) <= ORACLE_GATE[f"{key}_tolerance"]
               for key in ("eval_nll", "max_slice"))


def verify_arm(name, report, signature, hardware):
    seed, lr, mode = ARMS[name]
    require(report["status"] == "COMPLETE", f"{name} incomplete")
    require(report["signature"] == signature and report["hardware"] == hardware, f"{name} run identity")
    require((report["name"], report["seed"], report["muon_lr"], report["rounding_mode"])
            == (name, seed, lr, mode), f"{name} identity")
    for key in ("frozen_sha256", "router_checksum", "router_bias_checksum"):
        record = report[key]
        require(record.get("pass") is True and valid_digest(record["before"])
                and record["after"] == record["before"], f"{name} {key} failed")
    require(report["router_checksum"]["before"] == ROUTER_SHA256, f"{name} unexpected router")
    row = report["checkpoints"][-1]
    require(all(finite_num(row[k]) for k in METRICS), f"{name} metrics missing or nonfinite")
    slices = row["delta_bpb_by_slice"]
    require(set(slices) == SLICES and all(map(finite_num, slices.values())), f"{name} slice coverage")
    require(row["max_slice"] == max(slices.values()) and row["code"] == slices["code"]
            and row["te"] == slices["te"] and row["slices_gt_005"] == sum(d > 0.05 for d in slices.values()),
            f"{name} inconsistent slice metrics")
    require(row["distinct_prompt_clusters"] == 45 and 0 <= row["cl45"] <= 45
            and 0 <= row["rep45"] <= 1 and row["peak_vram_mb"] >= 0
            and row["delta_w_fro"] >= 0, f"{name} metric range")
    require(row["step"] == report["optimizer_steps"] == (243 if mode else 0), f"{name} step count")
    if mode:
        require(row["compass_applied_steps"] == 183 and row["target_blocks"] == [5, 7]
                and row["anchor_steps"] == 243, f"{name} recipe coverage")
        require(all(finite_num(row[k]) for k in TELEMETRY), f"{name} optimizer telemetry")
        require([d["step"] for d in row["diagnostic_steps"]] == list(DIAGNOSTICS), f"{name} diagnostic coverage")
        dtype = "torch.float32" if mode == "fp32_master" else "torch.bfloat16"
        for item in (row, *row["diagnostic_steps"]):
            require(all(item[k] == dtype for k in ("param_dtype", "grad_dtype", "buf_dtype")),
                    f"{name} stored dtype mismatch")
        for diag in row["diagnostic_steps"]:
            require(all(finite_num(diag[k]) for k in (
                "delta_survival_ratio", "frac_weights_moved", "step_cos_vs_fp32", "update_fro",
                "intended_update_fro", "optim_step_ms")), f"{name} nonfinite step telemetry")
            require(0 <= diag["frac_weights_moved"] <= 1 and abs(diag["step_cos_vs_fp32"]) <= 1.000001
                    and diag["intended_update_fro"] > 0 and diag["optim_step_ms"] > 0,
                    f"{name} invalid step telemetry")
        for key in ("delta_survival_ratio", "frac_weights_moved", "step_cos_vs_fp32"):
            expected = sum(d[key] for d in row["diagnostic_steps"]) / len(DIAGNOSTICS)
            require(math.isclose(row[f"mean_{key}"], expected), f"{name} inconsistent mean")
    return row


def verify(out, *, partial=False):
    files = check_manifest(out)
    payloads = {}
    for name in files:
        raw = (out / name).read_text(encoding="utf-8")
        check_hygiene(raw, name)
        payloads[name] = json.loads(raw)
    run = payloads["run.json"]
    require(run["study"] == 54 and run["hardware"] in {"CPU", "one cloud GPU"}, "run label")
    require(run["status"] in ({"DONE", "STOPPED", "ERROR", "RUNNING"} if partial else {"DONE"}), "study incomplete")
    signature = run["signature"]
    require(valid_digest(signature), "missing run signature")
    require(set(run["input_sha256"]) == INPUT_NAMES and all(map(valid_digest, run["input_sha256"].values()))
            and run["input_sha256"]["checkpoint"] == CHECKPOINT_SHA256, "input identity")
    reports = {name: payloads[f"arms/{name}.json"] for name in ARMS if f"arms/{name}.json" in files}
    completed = [name for name, report in reports.items() if report["status"] == "COMPLETE"]
    require(completed == run["completed_arms"], "arm inventory mismatch")
    if not partial:
        require(completed == list(ARMS), f"expected all nine arms, got {completed}")
    rows = {name: verify_arm(name, reports[name], signature, run["hardware"]) for name in completed}
    if not partial:
        require(gate_oracle(rows["SFT_FP32Master_4e3"]), "oracle outside tolerance")
        require(len({reports[n]["frozen_sha256"]["before"] for n in completed}) == 1
                and len({reports[n]["router_bias_checksum"]["before"] for n in completed}) == 1,
                "arms disagree on frozen starting weights")
    return run, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", nargs="?", type=Path, default=Path(__file__).resolve().parent / "out")
    run, rows = verify(parser.parse_args().out)
    print(f"STUDY54_VERIFY_PASS arms={len(rows)}/9 sha256={len(rows)+1} hardware={run['hardware']!r}")
    columns = (*METRICS[:-1], *TELEMETRY, METRICS[-1])
    print("| Arm | " + " | ".join(columns) + " |")
    print("| --- |" + " ---: |" * len(columns))
    for name, row in rows.items():
        print(f"| {name} | " + " | ".join(f"{row[k]:.6g}" if k in row else "-" for k in columns) + " |")


if __name__ == "__main__":
    main()
