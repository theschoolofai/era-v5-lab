"""Atomic Study 55 outputs and immutable experiment identifiers."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ARMS = {
    "A0_GRPO_MuonSR": "grpo",
    "A1_G2RPO_ZeroEmb": "zero_emb",
    "A2_G2RPO_MatchedRandomCtrl": "matched_random",
    "A3_G2RPO_MiniLM": "minilm",
}
FILES = {"run.json", "preflight.json", "base.json", *(f"{arm}.json" for arm in ARMS)}


def now():
    return datetime.now(timezone.utc).astimezone().isoformat()


def atomic(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def dump(path, value):
    atomic(path, json.dumps(value, allow_nan=False, indent=2) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(out):
    entries = [f"{sha(out / name)}  {name}\n" for name in sorted(FILES) if (out / name).is_file()]
    atomic(out / "SHA256SUMS.txt", "".join(entries))


def read(out, name):
    return json.loads((out / name).read_text(encoding="utf-8"))


def check_hashes(out):
    entries = {}
    for line in (out / "SHA256SUMS.txt").read_text().splitlines():
        expected, sep, name = line.partition("  ")
        if not sep or not re.fullmatch(r"[0-9a-f]{64}", expected) or name not in FILES or name in entries:
            raise ValueError(f"Invalid manifest entry {name!r}")
        entries[name] = expected
    present = {path.name for path in out.glob("*.json")}
    if not entries or entries.keys() != present:
        raise ValueError("Manifest coverage differs from JSON artifacts")
    for name, expected in entries.items():
        if sha(out / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
    return entries


def source_signature(paths):
    return hashlib.sha256("".join(sha(Path(path)) for path in paths).encode()).hexdigest()
