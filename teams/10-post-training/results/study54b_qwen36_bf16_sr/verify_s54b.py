"""SHA-256 manifest, schema, and hygiene verifier for Study 54 Phase B."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

HARDWARE = "one cloud GPU"
BASE_ARM = "Base_36B"
S2_ARMS = ("S2_FP32Master_1e4", "S2_BF16_RTN_1e4", "S2_BF16_SR_1e4")
S3_ARMS = ("S3_FP32Master_1e4", "S3_BF16_RTN_1e4", "S3_BF16_SR_1e4")
ARMS = (BASE_ARM, *S2_ARMS, *S3_ARMS)
PUBLIC_JSON = frozenset({*(f"{a}.json" for a in ARMS), "paired.json", "run.json"})

FORBIDDEN_PAT = re.compile(
    r"generations\.jsonl|\.safetensors|\.pool\.jsonl|\bcc\.jsonl"
    r"|/[Uu]sers/|/[Hh]ome/"
    r"|\b(?:nvidia|amd|geforce|radeon|tesla|mbpp|rtx|h200|h100|a100|a6000|l40s|b200|b300|a10|l4|t4)\b"
    r"|\b(?:modal|lightning|colab|runpod)\b"
    r"|\b(?:80\s*GB|141\s*GB|24\s*GB|40\s*GB|48\s*GB)\b"
    r"|\u2014|\u2013",
    re.I,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hygiene_json(text: str) -> None:
    hit = FORBIDDEN_PAT.search(text)
    if hit:
        raise ValueError(f"Hygiene violation in artifact text: {hit.group(0)!r}")


def check_arm(name: str, arm: dict) -> None:
    if arm.get("arm") != name:
        raise ValueError(f"Arm name mismatch: expected {name}, got {arm.get('arm')}")
    if arm.get("hardware") != HARDWARE:
        raise ValueError(f"Unexpected hardware label: {arm.get('hardware')!r}")
    for key in ("fingerprint", "seed", "pref_eval", "echo", "kl_drift_nats", "seconds"):
        if key not in arm:
            raise ValueError(f"{name}: missing key {key}")
    if name in (BASE_ARM, *S3_ARMS):
        if "code_eval" not in arm:
            raise ValueError(f"{name}: missing code_eval")
    if name != BASE_ARM:
        ps = arm.get("precision_summary")
        if not isinstance(ps, dict):
            raise ValueError(f"{name}: missing precision_summary")
        if not ps["frozen_routed_digest"]["pass"] or not ps["frozen_shared_digest"]["pass"]:
            raise ValueError(f"{name}: frozen digest check failed")
        if name.startswith("S3_") and arm.get("route_flips", 0) != 0:
            raise ValueError(f"{name}: nonzero route_flips={arm.get('route_flips')}")
        if "BF16_RTN" in name or "BF16_SR" in name:
            if ps["master_bytes_allocated"] != 0:
                raise ValueError(f"{name}: zero-master arm allocated {ps['master_bytes_allocated']} bytes")


def verify(out_dir: Path, *, allow_partial: bool = False) -> dict:
    out_dir = Path(out_dir)
    manifest_path = out_dir / "SHA256SUMS.txt"
    if not manifest_path.is_file():
        raise ValueError("missing SHA256SUMS.txt")
    lines = [l.strip() for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    recorded = {}
    for line in lines:
        digest, fname = line.split(None, 1)
        fname = fname.strip()
        if fname not in PUBLIC_JSON:
            raise ValueError(f"Unexpected manifest entry: {fname}")
        target = out_dir / fname
        if not target.is_file():
            raise ValueError(f"Missing manifest file: {fname}")
        actual = sha256_file(target)
        if actual != digest:
            raise ValueError(f"SHA-256 mismatch for {fname}: {actual} != {digest}")
        text = target.read_text(encoding="utf-8")
        check_hygiene_json(text)
        recorded[fname] = json.loads(text)

    if "run.json" not in recorded:
        raise ValueError("missing run.json in manifest")
    run_meta = recorded["run.json"]
    if run_meta.get("hardware") != HARDWARE:
        raise ValueError(f"Bad run.json hardware: {run_meta.get('hardware')!r}")

    fp = run_meta["fingerprint"]
    arms_done = []
    for name in ARMS:
        fname = f"{name}.json"
        if fname in recorded:
            arm = recorded[fname]
            check_arm(name, arm)
            if arm["fingerprint"] != fp:
                raise ValueError(f"Fingerprint mismatch in {fname}")
            arms_done.append(name)
        elif not allow_partial:
            raise ValueError(f"Incomplete study: missing {fname}")

    if not allow_partial and "paired.json" not in recorded:
        raise ValueError("missing paired.json for complete study")
    return {"arms": arms_done, "sha256_count": len(recorded), "run": run_meta, "recorded": recorded}


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    allow_partial = "--partial" in args
    paths = [a for a in args if a != "--partial"]
    out_dir = Path(paths[0]) if paths else Path(__file__).resolve().parent / "out"
    res = verify(out_dir, allow_partial=allow_partial)
    print(
        f"STUDY54B_VERIFY_PASS arms={len(res['arms'])}/{len(ARMS)} "
        f"sha256={res['sha256_count']} hardware={HARDWARE!r}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
