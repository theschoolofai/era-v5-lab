"""Pinned reference-free Study 69 split and strict stopping prefixes."""

import argparse
import base64
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ID = "allenai/OLMoE-1B-7B-0125-Instruct"
MODEL_REV = "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e"
REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
PIN = "c7e1a1d434bf0aa38e056ff54c453bab95ad7abd8a9391021e92366b4f0e8bc5"
TASKS = "9a8e0fb42e8d21a7b7a2f6614618d4f822aebc469c0e3b5931d83f2aacf70eb6"
REQUEST = "\n" + r"Use brief steps. Put your final signed integer answer inside a single \boxed{}."
ASSISTANT_PREFIX = "<|assistant|>\n"
SUFFIX = "\n" + ASSISTANT_PREFIX
INTEGER = re.compile(r"[+-]?[0-9]+")
MARKER = re.compile(
    r"(?<!\\)\\boxed\{[ \t]*([+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+))[ \t]*\}"
    r"[ \t]*(?:\${1,2}|\\\)|\\\])?[ \t]*[.!]?\Z"
)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def score(text, gold, ended_eos):
    # Generation strips only terminal EOS and post-EOS padding.
    text = text.strip()
    line = text.splitlines()[-1] if text else ""
    strict = ended_eos and text.count(r"\boxed") == 1 and "####" not in text and MARKER.search(line)
    # Preserve the final numeric token as a whole. Never recover the tail
    # of a decimal, malformed grouping, fraction, exponent or identifier.
    final = re.search(
        r"(?<![\w.,+\-])([+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+))(?![\w]|[.,]\d)[^\d]*\Z",
        line,
    )
    if final and re.search(r"(?:/|\\(?:d|t)?frac\s*\{[^{}]*\}\s*\{)\s*$", line[: final.start()]):
        final = None
    return (
        int(bool(strict and int(strict[1].replace(",", "")) == gold)),
        int(bool(strict)),
        int(bool(final and int(final[1].replace(",", "")) == gold)),
    )


INNER_BOX = re.compile(r"\\boxed\{[ \t]*([+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+))[ \t]*\}\Z")
TAIL_PREFIX_OK = re.compile(r"^[ \t]*(?:\${1,2}|\\(?:\)|\])?)?[ \t]*[.!]?[ \t]*\Z")


def is_absorbing_strict(text: str, gold: int) -> bool:
    """True iff NO future string extension `text + ext` can ever yield score_strict(..., gold, True) == 1."""
    if "####" in text:
        return True
    cnt = text.count(r"\boxed")
    if cnt == 0:
        return False
    if cnt >= 2:
        return True
    b0 = text.find(r"\boxed")
    if b0 > 0 and text[b0 - 1] == "\\":
        return True
    if len(text) >= b0 + 7 and text[b0 + 6] != "{":
        return True
    if len(text) < b0 + 7:
        return False
    close = text.find("}", b0 + 7)
    if close < 0:
        return False
    match = INNER_BOX.match(text[b0 : close + 1])
    if not match or int(match[1].replace(",", "")) != gold:
        return True
    # score strips ALL trailing whitespace. A dangling byte can also
    # become whitespace on the next decode. On doubt keep the path.
    tail = text[close + 1 :].rstrip()
    return not TAIL_PREFIX_OK.fullmatch(tail) and not tail.endswith("\ufffd")


def prefixes(tok, ids, gold):
    """Yield (number of content tokens before EOS, exact prefix)."""

    def decode(n):
        return tok.decode(ids[:n], skip_special_tokens=False)

    def marked(text):
        return r"\boxed" in text or "####" in text

    if not marked(decode(len(ids))):
        return
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if marked(decode(mid)):
            hi = mid
        else:
            lo = mid + 1
    for j in range(lo, len(ids) + 1):
        yield j, decode(j)


def first_wrong_box_prefix(tok, ids, gold):
    """Zero-based EOS position, or None. ids contains reached content only."""
    for j, text in prefixes(tok, ids, gold):
        strict, formatted, _ = score(text, gold, True)
        if formatted and not strict:
            return j
        if "####" in text or text.count(r"\boxed") > 1:
            break
    return None


def prefix_rewards(tok, ids, gold):
    """ids includes the final decision. Keep the token entering a dead state."""
    r = [0] * len(ids)
    for j, text in prefixes(tok, ids[:-1], gold):
        r[j] = score(text, gold, True)[0]
        if is_absorbing_strict(text, gold):
            if r[j]:
                raise ValueError("false absorption")
            return r, j
    return r, len(ids)


def outcome(tok, ids, gold):
    eos = tok.eos_token_id
    stop = ids.index(eos) if eos in ids else len(ids)
    ended = stop < len(ids)
    content = ids[:stop]
    strict, fmt, last = score(tok.decode(content, skip_special_tokens=False), gold, ended)
    # At cap no EOS decision was made after the H-th content token.
    w = first_wrong_box_prefix(tok, content if ended else content[:-1], gold)
    return [
        strict,
        fmt,
        last,
        int(not ended),
        stop + int(ended),
        int(w is not None),
        int(ended and stop == w),
        fmt - strict,
    ]


BUNDLE = HERE.parent / "study64_rlsd_boxed448_moe" / ".ops" / "s64_data_bundle.json.gz"
# Historical train IDs represented by zero-based positions in pinned S64 order.
# This avoids reading human solutions or repeating historical eligibility filters.
# fmt: off
TRAIN64 = (
    448, 465, 450, 860, 458, 756, 460, 752, 461, 662, 467, 751,
    472, 952, 475, 631, 477, 658, 478, 753, 485, 732, 488, 527,
    489, 654, 494, 574, 496, 523, 498, 878, 510, 1072, 514, 723,
    517, 572, 531, 571, 533, 659, 535, 780, 539, 736, 559, 580,
    576, 844, 578, 673, 591, 596, 594, 887, 595, 674, 597, 602,
    605, 1079, 620, 655, 633, 818, 637, 653, 642, 702, 646, 863,
    648, 872, 660, 667, 675, 1129, 678, 739, 680, 838, 681, 805,
    682, 704, 684, 1037, 692, 1057, 708, 777, 711, 776, 716, 1099,
)
# fmt: on
# fmt: off
TRAIN65 = (
    908, 954, 868, 1032, 1113, 1001, 849, 918, 1134, 1025, 906, 1086,
    473, 685, 971, 910, 793, 507, 982, 1060, 802, 962, 713, 940,
    824, 1043, 837, 890, 804, 893, 932, 1107, 1006, 585, 1069, 913,
    881, 1020, 905, 820, 891, 1141, 519, 1090, 781, 791, 1085, 821,
    862, 965, 1034, 552, 787, 476, 1140, 452, 748, 988, 766, 959,
    1075, 925, 1040, 1103, 536, 1015, 792, 1127, 721, 1021, 1011, 979,
    858, 1012, 941, 986, 1030, 829, 1105, 1122, 922, 1009, 1102, 896,
    1010, 738, 869, 1146, 689, 968, 1126, 949, 778, 938, 714, 481,
)
# fmt: on
EXCLUDED = "8685dc27722a1c9ac808095d6c9a061311643eedb4d5cd69f3aae603ee4d4905"
FRESH = "c729ca5eb5320ad0653e344b8da889024ecf18bd4b063ac1ef9512b5c14e2348"
SEALED = "641663b76e3139722b38c03c6610a880f3bc50472107c2eb9ef99c3111df628f"
TRAIN = "cc98d870276554773b8f0f36f64c61db16c219c0d1f3b5f766fa388490dfb9f6"
TEMPLATE = "fe689ffbd6a4e2d0532d7480696b065b10e0e1eff3f9b9fc4bea415761e4bf4a"


def check(ids, n, sha):
    if len(ids) != n or len(set(ids)) != n or digest("\n".join(ids).encode()) != sha:
        raise ValueError("split overlap or digest drift")


def audited(bundle=BUNDLE):
    with gzip.open(bundle, "rt") as f:
        files = json.load(f)

    def take(name, sha):
        blob = base64.b64decode(files.pop(name), validate=True)
        if digest(blob) != sha:
            raise ValueError("bad source hash")
        return blob

    pin = json.loads(take("math_pin.json", PIN))
    rows = list(map(json.loads, take("math_tasks.jsonl", TASKS).splitlines()))
    if (
        pin["revision"] != REV
        or len(rows) != 7498
        or len(pin["files"]) != 7
        or files.keys() != pin["files"].keys()
    ):
        raise ValueError("source drift")
    for name, meta in pin["files"].items():
        take(name, meta["lfs_sha256"])
    candidates = {}
    keys = {}
    for row in rows:
        p = row["provenance"]
        if (
            p["dataset"],
            p["revision"],
            p["split"],
            p["file_sha256"],
            p["licence"],
            row["licence"],
            row["kind"],
        ) != (
            "EleutherAI/hendrycks_math",
            REV,
            "train",
            pin["files"][p["file"]]["lfs_sha256"],
            "MIT",
            "MIT",
            "math",
        ):
            raise ValueError("provenance drift")
        if row["level"] in ("Level 1", "Level 2") and INTEGER.fullmatch(row["answer"].strip()):
            i = row["id"]
            keys[i] = " ".join(unicodedata.normalize("NFKC", row["problem"]).casefold().split())
            candidates[i] = (digest(i.encode()), row["problem"], int(row["answer"]))
    counts = Counter(keys.values())

    def order(tag, ids):
        return sorted(ids, key=lambda i: digest(f"{tag}|{keys[i]}".encode()))

    u = order(61, [i for i, k in keys.items() if counts[k] == 1])
    if len(u) != 1340:
        raise ValueError("eligibility drift")
    old = set(u[320:384] + order(62, u[384:])[384:448])
    old.update(order(63, set(u) - old)[384:448])
    check(sorted(old), 192, "a2e45dfd9883465b832e95b4ceab1c185ad05d8306e3affc9f00d31f7ac7eaf1")
    o = order(64, set(u) - old)
    a, b = ([o[j] for j in indices] for indices in (TRAIN64, TRAIN65))
    check(o[:384], 384, "74505e2a027d280fffac639498f705af438974b9f815ef2932d5dd2b7379fbab")
    check(o[384:448], 64, "11331809154bfed283cfd9d88753a18ecae882dd9c6887fe5662298e0b179780")
    check(a, 96, "f0ab7beae04ea4caf7052fb9c23304bc5c9a2d9f1f1dfcbb3beb64d76cee6dbf")
    check(b, 96, "230a5eb364c9b8ec124787e8b917a46b60cc5c182a89b5f06122f687e02a6010")
    rest = order("65|holdout", set(o[448:]) - set(a + b))
    check(b + rest, 604, "19249eda2a03873d9529b1db35eceae7caf2b5b47a3fb77cf13eee98780d6d3b")
    check(rest[384:448], 64, "3afa077eb5f166bc55c6ab327c11f0827955eaf2a640f7d46f67718dedfe6863")
    old.update(o[:448] + a + b + rest[384:448])
    check(sorted(old), 896, EXCLUDED)
    ids = order(69, set(u) - old)
    check(ids, 444, FRESH)
    check(ids[:348], 348, SEALED)
    check(ids[348:], 96, TRAIN)
    return {
        part: [candidates[i] for i in group]
        for part, group in (("train", ids[348:]), ("sealed", ids[:348]))
    }


def packed(rows):
    return json.dumps(rows, separators=(",", ":")).encode()


DATA = {
    "train": "78140ae834a45a581bd79e0d89711b94aaf7b74162186b7189178452f25eda8a",
    "sealed": "699929b1753d181e31717c183282c9900a462f3e6925b34567769b6c93478db8",
}
EVAL_IDS = "7444bd8a01800e00856070ad04e5bd7c4f0c40957512dc5e5cf0334762543df8"


def stage(directory, bundle=BUNDLE):
    directory.mkdir(parents=True, exist_ok=True)
    for part, rows in audited(bundle).items():
        data = packed(rows)
        if digest(data) != DATA[part]:
            raise ValueError("staging drift")
        (directory / f"{part}.json.gz").write_bytes(gzip.compress(data, mtime=0))


def tokenizer(offline=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, local_files_only=offline)
    if digest(tok.chat_template.encode()) != TEMPLATE or (tok.eos_token_id, tok.pad_token_id) != (
        50279,
        50280,
    ):
        raise ValueError("tokenizer drift")
    return tok


@dataclass(frozen=True)
class Item:
    id: str
    prompt: tuple
    gold: int


def checked_bytes(directory, part):
    raw = gzip.decompress((directory / f"{part}.json.gz").read_bytes())
    if digest(raw) != DATA[part]:
        raise ValueError("bad data hash")
    return raw


def load(tok, part, directory):
    raw = checked_bytes(directory, part)
    suffix = tuple(tok.encode(SUFFIX, add_special_tokens=False))
    items = []
    for key, problem, gold in json.loads(raw):
        text = tok.apply_chat_template(
            [{"role": "user", "content": problem + REQUEST}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt = tuple(tok.encode(text, add_special_tokens=False))
        if prompt[-len(suffix) :] != suffix or len(prompt) + 448 > 4096:
            raise ValueError("prompt drift")
        items.append(Item(key, prompt, gold))
    return items


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--data-dir", type=Path, default=HERE / ".ops")
    args = parser.parse_args()
    stage(args.data_dir, args.bundle)
    print("STUDY69_DATA_PASS", DATA)
