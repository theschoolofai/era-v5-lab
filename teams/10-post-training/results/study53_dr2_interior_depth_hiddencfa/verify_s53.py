"""Independent verification & hardware-hygiene audit for Study 53 aggregate outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

EXPECTED_SLICES = frozenset({
    "as", "bn", "code", "en", "gu", "hi", "kn", "math", "ml", "mr", "or", "pa", "sci", "ta", "te",
})
EXPECTED_BLOCKS = tuple(f"block_{i}" for i in range(8))
ALLOWED_HARDWARE = frozenset({"one cloud GPU", "CPU"})

FORBIDDEN_HW_RE = re.compile(
    r"(?:"
    r"\b(?:NVIDIA|Tesla|GeForce|Quadro|AMD|Instinct|H100|H200|A100|A10G|A10|L40S|L4|T4|V100|P100|B100|B200|GB200|GH200|MI300X|MI250X)\b"
    r"|\bRTX\s*\d+\b"
    r"|\b(?:12|16|24|32|40|48|64|80|96|141|192)\s*(?:GB|GiB)\b"
    r")",
    re.IGNORECASE,
)


def find_forbidden_hardware_strings(payload: Any) -> list[str]:
    """Return sorted unique forbidden GPU brand/VRAM substrings found anywhere in JSON/text."""
    text = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True)
    return sorted({m.group(0) for m in FORBIDDEN_HW_RE.finditer(text)})


def check_hardware_hygiene(payload: Any, *, label: str = "payload") -> None:
    hits = find_forbidden_hardware_strings(payload)
    if hits:
        raise AssertionError(f"Hardware hygiene violation in {label}: forbidden tokens {hits}")
    if isinstance(payload, dict) and "hardware" in payload:
        hw = payload["hardware"]
        if hw not in ALLOWED_HARDWARE:
            raise AssertionError(f"Hardware hygiene violation in {label}: hardware={hw!r} not in {sorted(ALLOWED_HARDWARE)}")


def _load_select_fn():
    try:
        from study_s53 import BEST_INT_ARM_NAME, TRAINED_ARM_NAMES, select_best_interior_arm
        return BEST_INT_ARM_NAME, TRAINED_ARM_NAMES, select_best_interior_arm
    except ImportError:
        pass
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from study_s53 import BEST_INT_ARM_NAME, TRAINED_ARM_NAMES, select_best_interior_arm
        return BEST_INT_ARM_NAME, TRAINED_ARM_NAMES, select_best_interior_arm
    except ImportError:
        best_int = "HCFA_BestInt_s4242"
        trained = (
            "HCFA_FinalL8_lam10_s1234",
            "HCFA_IntL6_lam10_s1234",
            "HCFA_IntL5_lam10_s1234",
            "HCFA_MultiL6L8_lam10_s1234",
            "HCFA_FinalL8_lam10_s4242",
            best_int,
        )
        candidates = ("HCFA_IntL6_lam10_s1234", "HCFA_IntL5_lam10_s1234", "HCFA_MultiL6L8_lam10_s1234")

        def _fallback_select(arms: dict[str, Any]) -> dict[str, Any]:
            finite = []
            for cname in candidates:
                cps = (arms.get(cname) or {}).get("checkpoints") or []
                if not cps:
                    continue
                row = cps[-1]
                if not all(row.get(k) is not None and math.isfinite(float(row[k])) for k in ("eval_nll", "closed", "max_slice")):
                    continue
                cl45 = float(row.get("cluster_mean_closure", 0.0))
                finite.append((cname, row, cl45))
            qual = [it for it in finite if it[2] >= 0.75]
            pool = qual if qual else finite
            if not pool:
                return {"selected_best_int_source": None}
            cname, _, _ = min(pool, key=lambda x: (float(x[1]["max_slice"]), float(x[1]["eval_nll"]), x[0]))
            return {"selected_best_int_source": cname}

        return best_int, trained, _fallback_select


def verify(out_dir: Path, *, allow_stopped: bool = False) -> None:
    best_int_name, trained_names, select_best_interior_arm = _load_select_fn()
    manifest_path = out_dir / "SHA256SUMS.txt"
    if not manifest_path.is_file():
        raise AssertionError(f"Missing {manifest_path}")
    manifest_lines = [l.strip() for l in manifest_path.read_text().splitlines() if l.strip()]
    expected_files = {"Base.json", "summary.json", *(f"{n}.json" for n in trained_names)}
    seen_files: set[str] = set()
    for line in manifest_lines:
        digest, name = line.split(None, 1)
        seen_files.add(name)
        fpath = out_dir / name
        if not fpath.is_file():
            raise AssertionError(f"Checksummed file missing: {fpath}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != digest:
            raise AssertionError(f"SHA-256 mismatch on {name}: {actual} != {digest}")
    if not allow_stopped and seen_files != expected_files:
        raise AssertionError(f"Manifest file set mismatch: got {sorted(seen_files)} vs expected {sorted(expected_files)}")

    summary = json.loads((out_dir / "summary.json").read_text())
    check_hardware_hygiene(summary, label="summary.json")
    allowed_statuses = ("DONE", "STOPPED") if allow_stopped else ("DONE",)
    if summary.get("status") not in allowed_statuses:
        raise AssertionError(f"Unexpected summary status: {summary.get('status')}")

    arms = summary.get("arms", {})
    if "Base" not in arms:
        raise AssertionError("Missing Base arm in summary.json")

    for name in trained_names:
        arm_path = out_dir / f"{name}.json"
        if allow_stopped and not arm_path.is_file():
            continue
        report = json.loads(arm_path.read_text())
        check_hardware_hygiene(report, label=arm_path.name)
        if report.get("status") != "COMPLETE":
            raise AssertionError(f"Arm {name} status={report.get('status')}")
        for chk in ("frozen_sha256", "router_checksum", "router_bias_checksum"):
            if not report.get(chk, {}).get("pass"):
                raise AssertionError(f"Arm {name} failed gate {chk}: {report.get(chk)}")
        cp = report["checkpoints"][-1]
        for req in ("eval_nll", "closed", "max_slice", "clusters_any_closed", "cluster_mean_closure", "cluster_rep_rate"):
            val = cp.get(req)
            if val is None or not math.isfinite(float(val)):
                raise AssertionError(f"Arm {name} missing/nonfinite {req}: {val}")
        if int(cp.get("compass_applied_steps", 0)) <= 0:
            raise AssertionError(f"Arm {name} compass_applied_steps must be > 0, got {cp.get('compass_applied_steps')}")
        slices = set((cp.get("delta_bpb_by_slice") or {}).keys())
        if slices != EXPECTED_SLICES:
            raise AssertionError(f"Arm {name} slice mismatch: {sorted(slices)}")
        drift = cp.get("layerwise_hidden_drift") or {}
        if tuple(sorted(drift.keys(), key=lambda k: int(k.split("_")[-1]))) != EXPECTED_BLOCKS:
            raise AssertionError(f"Arm {name} missing layerwise_hidden_drift blocks: {drift}")
        for bk in EXPECTED_BLOCKS:
            dv = drift[bk]
            if not math.isfinite(float(dv)) or float(dv) < 0.0:
                raise AssertionError(f"Arm {name} invalid drift {bk}={dv}")

    if not allow_stopped or best_int_name in arms:
        sel = select_best_interior_arm(arms)
        if sel["selected_best_int_source"] != summary.get("selected_best_int_source"):
            raise AssertionError(
                f"BestInt selector replay mismatch: {sel['selected_best_int_source']} != {summary.get('selected_best_int_source')}"
            )

    print(
        f"STUDY53_VERIFY_PASS files={len(seen_files)} hardware={summary.get('hardware')!r} "
        f"selected_best_int={summary.get('selected_best_int_source')}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", nargs="?", type=Path, default=Path(__file__).resolve().parent / "out")
    ap.add_argument("--allow-stopped", action="store_true")
    args = ap.parse_args()
    verify(args.out_dir, allow_stopped=args.allow_stopped)


if __name__ == "__main__":
    main()
