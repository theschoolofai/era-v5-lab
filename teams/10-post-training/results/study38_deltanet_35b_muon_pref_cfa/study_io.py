"""Pinned inputs and the public aggregate report contract for Study 15."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

PINS = {
    "rl-code-v1-train.pool.jsonl": "cd1aa76ef1216f6fc6fdcf63fc0b69c98fa6a5d58a510f28be9050fecbedcce1",
    "rl-code-v1-heldout.pool.jsonl": "935857bb0246172aa0439445dd54ef9bbbe282ad2b5ea87ddd100429c9e31ae5",
    "cc.jsonl": "91ee99512f0411aea2de4ca5eaf10b87b2d8f785ca73747bf8deb45dd6ea9be0",
}
ARCHIVE_PIN = "514f931f233ed08c5cf80cc69bdffa0c51d0685a0a343c90ca571df6c965f2f8"
ARCHIVE_MEMBERS = {name: f"pool/pool/{name}" for name in PINS if name != "cc.jsonl"}
ARCHIVE_MEMBERS["cc.jsonl"] = "pool/out/v1/cc.jsonl"
ARMS = {
    "S15_BF16_Dyn": ("BF16", "Dynamic"),
    "S15_BF16_R3": ("BF16", "R3-idx"),
    "S15_W8_All": ("W8-All", "Dynamic"),
    "S15_W8_NoGate_R3": ("W8-NoGate", "R3-idx"),
    "S15_W8_NoGate_NoShared_R3": ("W8-NoGate-NoShared", "R3-idx"),
}
REPORTS = frozenset(f"{arm}.json" for arm in ("Base", *ARMS, "calibration", "progress", "results", "run"))
PRIVATE_CONTENT = re.compile(r"generations\.jsonl|\.safetensors|\.pool\.jsonl|\bcc\.jsonl|\b(?:nvidia|amd|geforce|radeon|tesla|mbpp|rtx|h200|h100|a100|a6000|l40s|b200|b300|a10|l4|t4)\b", re.I)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verify(root):
    for name, pin in PINS.items():
        if digest(root / name) != pin:
            raise ValueError(f"invalid input checksum for {name}")
    train, heldout, tasks = (rows(root / name) for name in PINS)
    sets = [{row["id"] for row in split} for split in (train, heldout, tasks)]
    if [len(split) for split in sets] != [3251, 255, 3723] or any(
        len(ids) != len(split) for ids, split in zip(sets, (train, heldout, tasks))
    ):
        raise ValueError("wrong split size or duplicate task ids")
    if sets[0] & sets[1] or (sets[0] | sets[1]) - sets[2]:
        raise ValueError("invalid pool separation or verifier coverage")
    if any("mbpp" in str(row.get(key, "")).casefold()
           for split in (train, heldout, tasks) for row in split
           for key in ("id", "source", "generator", "licence_table_set")):
        raise ValueError("excluded benchmark source")
    if any(row["kind"] != "stdio" or not row["tests"] for row in tasks):
        raise ValueError("missing executable verifier tests")
    return train, heldout


def stage(archive, dest):
    if digest(archive) != ARCHIVE_PIN:
        raise ValueError("archive checksum mismatch")
    dest.mkdir(mode=0o700)
    with tarfile.open(archive) as bundle:
        for name, member in ARCHIVE_MEMBERS.items():
            if not bundle.getmember(member).isfile():
                raise ValueError("expected a regular archive member")
            path = dest / name
            with bundle.extractfile(member) as source, path.open("xb") as target:
                shutil.copyfileobj(source, target)
            path.chmod(0o600)
    verify(dest)
    print("INPUTS_OK train=3251 heldout_source=255 verifier=3723 overlap=0 excluded_source_rows=0")


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()


def write_report(root, name, value, *, reports=REPORTS):
    content = json_bytes(value)
    if name not in reports or PRIVATE_CONTENT.search(content.decode()):
        raise ValueError("aggregate report allowlist or content check failed")
    root.mkdir(exist_ok=True, parents=True)
    pending = root / (name + ".tmp")
    pending.write_bytes(content)
    pending.replace(root / name)


def public_files(root, *, reports=REPORTS):
    return [p for p in sorted(root.iterdir()) if p.name in reports and p.is_file()
            and not p.is_symlink() and p.stat().st_nlink == 1]


def validate_harvest(root, *, reports=REPORTS):
    files = public_files(root, reports=reports)
    if len(files) != len(list(root.iterdir())):
        raise ValueError("unexpected file in harvested reports")
    for path in files:
        data = path.read_text()
        if PRIVATE_CONTENT.search(data):
            raise ValueError("private or hardware metadata in harvested reports")
        json.loads(data)
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.archive, args.destination)
