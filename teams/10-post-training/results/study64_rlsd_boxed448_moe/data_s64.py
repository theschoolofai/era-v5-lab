"""Pinned MATH source verification, splits, reference pairing and reward functions."""

import base64
import gzip
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / ".ops/s64_data_bundle.json.gz"
MODEL_ID = "allenai/OLMoE-1B-7B-0125-Instruct"
MODEL_REV = "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e"
REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
PIN = "c7e1a1d434bf0aa38e056ff54c453bab95ad7abd8a9391021e92366b4f0e8bc5"
TASKS = "9a8e0fb42e8d21a7b7a2f6614618d4f822aebc469c0e3b5931d83f2aacf70eb6"
REQUEST = (
    "\n"
    + r"Use brief steps. Put your final signed integer answer inside a single \boxed{}."
)
ASSISTANT_PREFIX = "<|assistant|>\n"
SUFFIX = "\n" + ASSISTANT_PREFIX
LABEL = "\nPartial work:\n"
INTEGER = re.compile(r"[+-]?[0-9]+")
MARKER = re.compile(
    r"(?<!\\)\\boxed\{[ \t]*([+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+))[ \t]*\}"
    r"[ \t]*(?:\${1,2}|\\\)|\\\])?[ \t]*[.!]?\Z"
)
BOX = re.compile(r"\\boxed\{([+-]?[0-9]+)\}(?:[\s$.,!]|\\[\])])*\Z")
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+")


def numeric_tokens(text):
    normalized = unicodedata.normalize("NFKC", text)
    return {
        Decimal(m)
        for view in (normalized, normalized.replace(",", ""))
        for m in NUMBER.findall(view)
    }


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def sources(portable=False):
    bundled = BUNDLE.exists() and not portable
    if bundled:
        with gzip.open(BUNDLE, "rt") as f:
            blobs = {
                k: base64.b64decode(v, validate=True) for k, v in json.load(f).items()
            }
    else:
        math_dir = os.environ.get("STUDY64_MATH_DIR")
        if not math_dir:
            raise FileNotFoundError(
                "Set STUDY64_MATH_DIR to a directory containing math_pin.json and out/math_tasks.jsonl"
            )
        root = Path(math_dir)
        blobs = {
            "math_pin.json": (root / "math_pin.json").read_bytes(),
            "math_tasks.jsonl": (root / "out/math_tasks.jsonl").read_bytes(),
        }
    if (
        digest(blobs["math_pin.json"]) != PIN
        or digest(blobs["math_tasks.jsonl"]) != TASKS
    ):
        raise ValueError("MATH source digest mismatch")
    pin = json.loads(blobs["math_pin.json"])
    assert pin["revision"] == REV and len(pin["files"]) == 7
    if bundled and set(blobs) != set(pin["files"]) | {
        "math_pin.json",
        "math_tasks.jsonl",
    }:
        raise ValueError("unexpected bundle members")
    for name, info in pin["files"].items():
        if name not in blobs:
            blobs[name] = Path(
                hf_hub_download(
                    pin["dataset"],
                    name,
                    revision=REV,
                    repo_type="dataset",
                    local_files_only=True,
                )
            ).read_bytes()
        if digest(blobs[name]) != info["lfs_sha256"]:
            raise ValueError("parquet digest mismatch")
    if portable:
        BUNDLE.parent.mkdir(exist_ok=True)
        packed = json.dumps({k: base64.b64encode(v).decode() for k, v in blobs.items()})
        tmp = BUNDLE.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(packed.encode(), mtime=0))
        tmp.replace(BUNDLE)
    return blobs


def tokenizer():
    try:
        return AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REV, local_files_only=True
        )
    except OSError:
        pass
    return AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)


def score(text, gold, ended_eos):
    # Generation strips only terminal EOS and post-EOS padding.
    text = text.strip()
    line = text.splitlines()[-1] if text else ""
    strict = (
        ended_eos
        and text.count(r"\boxed") == 1
        and "####" not in text
        and MARKER.search(line)
    )
    # Preserve the final numeric token as a whole. Never recover the tail
    # of a decimal, malformed grouping, fraction, exponent or identifier.
    final = re.search(
        r"(?<![\w.,+\-])([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+))(?![\w]|[.,]\d)[^\d]*\Z",
        line,
    )
    if final and re.search(
        r"(?:/|\\(?:d|t)?frac\s*\{[^{}]*\}\s*\{)\s*$", line[: final.start()]
    ):
        final = None
    return (
        int(bool(strict and int(strict[1].replace(",", "")) == gold)),
        int(bool(strict)),
        int(bool(final and int(final[1].replace(",", "")) == gold)),
    )


@dataclass(frozen=True)
class Item:
    id: str
    gold: int
    prompt: tuple
    own: tuple = ()
    swapped: tuple = ()


def build(tok):
    blobs = sources()
    rows = list(map(json.loads, blobs["math_tasks.jsonl"].splitlines()))
    assert len(rows) == 7498
    eligible = []
    for row in rows:
        if row["level"] in ("Level 1", "Level 2") and INTEGER.fullmatch(
            row["answer"].strip()
        ):
            key = " ".join(
                unicodedata.normalize("NFKC", row["problem"]).casefold().split()
            )
            eligible.append((key, row))
    counts = Counter(k for k, r in eligible)
    unique = [
        (k, r)
        for k, r in sorted(eligible, key=lambda x: digest(("61|" + x[0]).encode()))
        if counts[k] == 1
    ]
    assert len(unique) == 1340 and len({r["id"] for _, r in unique}) == 1340
    order62 = sorted(unique[384:], key=lambda x: digest(("62|" + x[0]).encode()))
    excluded = {r["id"] for _, r in unique[320:384] + order62[384:448]}
    assert len(excluded) == 128
    order63 = sorted(
        ((k, r) for k, r in unique if r["id"] not in excluded),
        key=lambda x: digest(("63|" + x[0]).encode()),
    )
    excluded.update(r["id"] for _, r in order63[384:448])
    assert len(excluded) == 192
    # Pinned from the union of the three archived pilot manifests.
    if digest("\n".join(sorted(excluded)).encode()) != (
        "a2e45dfd9883465b832e95b4ceab1c185ad05d8306e3affc9f00d31f7ac7eaf1"
    ):
        raise ValueError("historical pilot IDs changed")
    remaining = [(k, r) for k, r in unique if r["id"] not in excluded]
    ordered = [
        r for _, r in sorted(remaining, key=lambda x: digest(("64|" + x[0]).encode()))
    ]
    assert len(ordered) == 1148 and excluded.isdisjoint(r["id"] for r in ordered)
    encode = lambda s: tuple(tok.encode(s, add_special_tokens=False))
    label = encode(LABEL)
    suffix = encode(SUFFIX)

    def item(row, refs=()):
        text = row["problem"] + REQUEST
        chat = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt = encode(chat)
        if prompt[-len(suffix) :] != suffix:
            raise ValueError("unexpected pinned chat suffix")
        scorers = [prompt[: -len(suffix)] + label + ref + suffix for ref in refs]
        assert max(map(len, [prompt, *scorers])) + 448 <= 4096
        return Item(row["id"], int(row["answer"]), prompt, *scorers)

    candidates = ordered[448:]
    wanted = {(r["subject"], r["problem"]) for r in candidates}
    lookup = defaultdict(list)
    for path, blob in blobs.items():
        if path.endswith(".parquet"):
            for r in pq.read_table(
                pa.BufferReader(blob), columns=["problem", "solution"]
            ).to_pylist():
                key = (path.split("/")[0], r["problem"])
                if key in wanted:
                    lookup[key].append(r["solution"])
    pool = []
    for r in candidates:
        solutions = lookup[r["subject"], r["problem"]]
        if len(solutions) != 1:
            raise ValueError("missing or ambiguous human solution")
        full = solutions[0]
        match = BOX.search(full)
        gold = int(r["answer"])
        if (
            not match
            or full.count(r"\boxed") != 1
            or "####" in full
            or int(match[1]) != gold
        ):
            continue
        body = full[: match.start()].strip()
        nums = numeric_tokens(body)
        body_ids = encode(body)
        if 12 <= len(body_ids) <= 128 and abs(gold) not in nums:
            pool.append((r, gold, nums, body_ids))

    def greedy():
        used = set()
        for i, (r, g, nums, body) in enumerate(pool):
            if i in used:
                continue
            for j in range(i + 1, len(pool)):
                rr, gg, nn, bb = pool[j]
                if j in used or len(body) != len(bb) or g == gg:
                    continue
                if abs(g) in nn or abs(gg) in nums:
                    continue
                used.update((i, j))
                yield (r, body), (rr, bb)
                break

    eligible_pairs = list(greedy())
    if (len(candidates), len(wanted), len(pool), len(eligible_pairs)) != (
        700,
        700,
        244,
        81,
    ):
        raise ValueError("Study 64 join, body or pairing count drift")
    pairs = [
        (item(r, (body, bb)), item(rr, (bb, body)))
        for (r, body), (rr, bb) in eligible_pairs[:48]
    ]
    if len(pairs) != 48 or len({r.id for pair in pairs for r in pair}) != 96:
        raise ValueError("insufficient matched train candidates")
    pilot = list(map(item, ordered[384:448]))
    manifest = {
        "template_sha256": digest((tok.chat_template + REQUEST + LABEL).encode()),
        "task_sha256": TASKS,
        "eligible_pairs": len(eligible_pairs),
        "remaining": len(ordered),
        "joins": len(wanted),
        "eligible_bodies": len(pool),
        "chat_template_sha256": digest(tok.chat_template.encode()),
        "assistant_prefix_sha256": digest(ASSISTANT_PREFIX.encode()),
        "suffix_sha256": digest(SUFFIX.encode()),
        "sealed_ids": [r["id"] for r in ordered[:384]],
        "pilot_ids": [r.id for r in pilot],
        "pairs": [[a.id, b.id] for a, b in pairs],
    }
    return pairs, pilot, lambda: list(map(item, ordered[:384])), manifest
