"""`post_shard.check_document` and the copy in `write_shard` have fast paths (a C-speed first check of ids and mask, set operations for the special
ids, `chain.from_iterable` for the token copy). They must give exactly the verdict of the element-by-element code they replace. The reference
below is that code, copied unchanged from `sft/post_shard.py` at `3e62f576` (the head of #2237, which holds #2101's code); if the rules change on
purpose, update the copy with them, or these tests fail on purpose. Every test runs both on the same document and compares. Pure Python + numpy."""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import post_shard as ps  # noqa: E402

VOCAB, EOS = 131_072, 130_822
MARKERS = [129_994, 130_816, 130_823, 130_824, 130_773, 130_825, 130_774, 130_826, EOS]
ALLOWED, SPECIALS = set(MARKERS[:8]), set(MARKERS)
ROLES = ("sft", "rl_prompt", "dpo_chosen", "dpo_rejected")


def _reference_check_document(doc: dict, role: str, vocab_size: int, allowed_special: set[int], special_ids: set[int], eos_id: int) -> str | None:
    """None when the document can be written, else the reason it is left out."""
    ids, mask = doc.get("input_ids"), doc.get("loss_mask")
    if not isinstance(ids, (list, tuple)) or not isinstance(mask, (list, tuple)) or len(ids) != len(mask) or len(ids) == 0:
        return "bad_record"
    if any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < vocab_size for x in ids):
        return "id_out_of_range"
    if any(m not in (0, 1) or isinstance(m, bool) for m in mask):
        return "bad_record"
    body = ids[:-1] if ids[-1] == eos_id else ids
    if any(x in special_ids and x not in allowed_special for x in body):
        return "disallowed_special_id"
    if any(x == eos_id for x in body):
        return "eos_inside"
    targets = sum(mask[1:])                         # the writer clears bit 0 (nothing precedes the first token), so a target at token 0 is not one
    if role == "sft" and targets == 0:
        return "zero_targets"                       # the SFT readers refuse such a record
    if role in ("dpo_chosen", "dpo_rejected") and targets == 0:
        return "zero_targets"
    if role == "rl_prompt" and sum(mask) != 0:
        return "prompt_has_targets"                 # nothing of a prompt is trained
    return None


class MyInt(int):
    pass


def make(rng: random.Random, n: int | None = None, trained: bool = True, end_with_eos: bool = False) -> dict:
    n = n if n is not None else rng.randint(2, 40)
    ids = [129_994, 5000] + [rng.randrange(1000, 120_000) for _ in range(n)] + [EOS if end_with_eos else 130_816]
    mask = [0, 0] + ([1] * (n + 1) if trained else [0] * (n + 1))
    return {"id": f"d/{rng.randrange(10**9)}", "input_ids": ids, "loss_mask": mask, "set": "s", "effort": "high", "content_sha256": "c" * 64}


def same(doc: dict, role: str = "sft", vocab: int = VOCAB, allowed=ALLOWED, specials=SPECIALS, eos: int = EOS):
    a = _reference_check_document(doc, role, vocab, allowed, specials, eos)
    b = ps.check_document(doc, role, vocab, allowed, specials, eos)
    assert a == b, (a, b, role)
    return a


def test_valid_documents_get_none_in_every_role_and_both_ends():
    rng = random.Random(1)
    for _ in range(200):
        same(make(rng, end_with_eos=rng.random() < 0.5), "sft")
        same(make(rng, trained=False), "rl_prompt")
        same(make(rng), "dpo_chosen")
        same(make(rng), "dpo_rejected")
    assert same(make(rng), "sft") is None and same(make(rng, trained=False), "rl_prompt") is None


def test_every_reason_is_reached_and_gets_the_same_answer():
    rng = random.Random(2)
    seen = set()
    def add(doc, role="sft", **kw):
        seen.add(same(doc, role, **kw))
    add({})
    add({"input_ids": [1], "loss_mask": [0, 0]})
    add({"input_ids": [], "loss_mask": []})
    add({"input_ids": (1, 2), "loss_mask": (0, 1)})
    add({"input_ids": "ab", "loss_mask": "01"})
    d = make(rng)
    d["input_ids"][3] = VOCAB
    add(d)                                    # id_out_of_range
    d = make(rng)
    d["loss_mask"][3] = 2
    add(d)                                        # bad_record (mask value)
    d = make(rng)
    d["input_ids"][3] = 130_773
    add(d)                                  # a special id that is allowed
    d = make(rng)
    d["input_ids"][3] = EOS
    add(d)                                      # the EOS is not an allowed special id here: disallowed_special_id
    add(d, allowed=ALLOWED | {EOS})                                                      # allowed, but inside the body: eos_inside
    d = make(rng)
    d["input_ids"][3] = 130_826
    add(d)                                  # a special id that is not allowed
    d = make(rng, trained=False)
    add(d, "sft")                                          # zero_targets
    d = make(rng, trained=False)
    add(d, "dpo_chosen")
    add(make(rng), "rl_prompt")                                                          # prompt_has_targets
    assert {"bad_record", "id_out_of_range", "disallowed_special_id", "eos_inside", "zero_targets", "prompt_has_targets", None} <= seen, seen


def test_every_kind_of_bad_id_and_mask_value_gets_the_same_answer_at_every_position():
    rng = random.Random(3)
    for value in (True, False, "7", 7.0, None, -1, VOCAB, 10**12, [1], -(10**12), 2.5):
        for where in ("first", "middle", "last"):
            d = make(rng)
            i = {"first": 0, "middle": len(d["input_ids"]) // 2, "last": len(d["input_ids"]) - 1}[where]
            d["input_ids"][i] = value
            same(d)
    for value in (2, -1, True, False, None, "1", 1.0, 0.0, [0], 0.5):
        for where in (0, 1, 5, -1):
            d = make(rng)
            d["loss_mask"][where] = value
            same(d)
            same(d, "rl_prompt")


def test_int_subclasses_floats_and_tuples_get_the_same_answer_as_before():
    rng = random.Random(4)
    d = make(rng)
    d["input_ids"][4] = MyInt(d["input_ids"][4])
    assert same(d) is None       # not exactly int: the fast path declines, the loop accepts
    d = make(rng)
    d["loss_mask"][4] = MyInt(1)
    assert same(d) is None
    d = make(rng)
    d["loss_mask"][4] = 1.0
    assert same(d) is None                              # the old code accepts a float 1.0
    d = make(rng)
    d["input_ids"] = tuple(d["input_ids"])
    d["loss_mask"] = tuple(d["loss_mask"])
    assert same(d) is None
    d = make(rng)
    d["input_ids"] = np.array(d["input_ids"])
    same(d)                           # arrays are refused as before
    d = make(rng)
    d["loss_mask"] = np.array(d["loss_mask"])
    same(d)


def test_the_special_id_and_eos_rules_get_the_same_answer_for_every_placement():
    rng = random.Random(5)
    for special in MARKERS:
        for where in ("first", "middle", "before_last", "last"):
            d = make(rng, 30)
            i = {"first": 0, "middle": 15, "before_last": len(d["input_ids"]) - 2, "last": len(d["input_ids"]) - 1}[where]
            d["input_ids"][i] = special
            same(d)
            same(d, specials=SPECIALS | {1234}, allowed=ALLOWED | {special})
    one = {"id": "x", "input_ids": [EOS], "loss_mask": [1]}
    assert same(one) == "zero_targets"                                                         # a document of only the EOS
    same({"id": "x", "input_ids": [5], "loss_mask": [1]})
    same({"id": "x", "input_ids": [EOS, EOS], "loss_mask": [0, 1]})


def test_a_few_thousand_random_corruptions_never_split_the_two():
    rng = random.Random(6)
    counts: dict = {}
    for _ in range(4000):
        d = make(rng, rng.choice([1, 2, 6, 30]), trained=rng.random() < 0.8, end_with_eos=rng.random() < 0.4)
        for _ in range(rng.randint(0, 3)):
            kind = rng.randrange(5)
            n = len(d["input_ids"])
            if kind == 0 and n:
                d["input_ids"][rng.randrange(n)] = rng.choice([-1, VOCAB, True, "a", None, 2.5, MyInt(9), rng.choice(MARKERS), EOS, rng.randrange(120_000)])
            elif kind == 1 and n:
                d["loss_mask"][rng.randrange(len(d["loss_mask"]))] = rng.choice([0, 1, 2, -1, True, None, "0", 1.0, MyInt(1)])
            elif kind == 2:
                d["input_ids"].insert(rng.randrange(n + 1), rng.randrange(120_000))
            elif kind == 3 and d["loss_mask"]:
                del d["loss_mask"][rng.randrange(len(d["loss_mask"]))]
            elif kind == 4:
                d["loss_mask"] = [0] * len(d["loss_mask"])
        if rng.random() < 0.15:                                                         # tuples are accepted as before
            d["input_ids"], d["loss_mask"] = tuple(d["input_ids"]), tuple(d["loss_mask"])
        role = rng.choice(ROLES)
        r = same(d, role)
        counts[r] = counts.get(r, 0) + 1
    assert counts.get(None, 0) > 100 and sum(v for k, v in counts.items() if k) > 100, counts      # the sample holds passes and refusals


def test_write_shard_copies_tokens_and_mask_exactly_as_the_nested_generators_did(tmp_path):
    rng = random.Random(7)
    docs = [make(rng, rng.randint(1, 60), end_with_eos=rng.random() < 0.5) for _ in range(300)]
    docs[7]["loss_mask"][3] = 1.0                                                              # a float 1.0 is accepted, and copied as 1
    ps.write_shard(tmp_path, "s0", docs, role="sft", tokenizer_sha256="ab" * 32, vocab_size=VOCAB, eos_id=EOS,
                   allowed_special_ids=sorted(ALLOWED), special_ids=sorted(SPECIALS), max_tokens=1 << 26)
    kept_ids, kept_mask = [], []
    for d in docs:
        ids, mask = list(d["input_ids"]), list(d["loss_mask"])
        if ids[-1] != EOS:
            ids.append(EOS)
            mask.append(0)
        mask[0] = 0
        kept_ids.append(ids)
        kept_mask.append(mask)
    want_tokens = np.fromiter((x for k in kept_ids for x in k), dtype="<u4", count=sum(map(len, kept_ids)))      # the code the writer used before
    want_mask = np.fromiter((m for k in kept_mask for m in k), dtype=np.uint8, count=sum(map(len, kept_mask)))
    got = (tmp_path / "s0.bin").read_bytes()[1024:]
    assert got == want_tokens.tobytes()
    shard = ps.open_shard(tmp_path, "s0")
    got_mask = np.concatenate([shard.doc(i)[1] for i in range(len(shard))])
    assert got_mask.tolist() == want_mask.tolist()


if __name__ == "__main__":      # python sft/test_post_shard_fast.py [documents]: check_document (reference and fast) and write_shard, on synthetic documents.
    # The input is fixed by the document count and the seed below. To compare with the code before this PR, copy this file into sft/ of a checkout of
    # the PR's base (the head of #2333) and run it there: it calls only check_document and write_shard, which exist at both commits.
    import shutil
    import tempfile
    import platform
    import subprocess
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    SEED = 5
    gen = random.Random(SEED)
    docs = [make(gen, max(40, int(gen.lognormvariate(0, 0.6) * 800))) for _ in range(count)]
    tokens = sum(len(d["input_ids"]) for d in docs)
    try:    # the checkout this run measures, so a number can be tied to a commit
        commit = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "not a git checkout"
    print(f"commit {commit}; python {platform.python_version()}, numpy {np.__version__}; seed {SEED}")
    print(f"{count} documents, {tokens:,} tokens")
    for label, fn in (("check_document reference", _reference_check_document), ("check_document fast     ", ps.check_document)):
        t = time.perf_counter()
        bad = [fn(d, "sft", VOCAB, ALLOWED, SPECIALS, EOS) for d in docs]
        took = time.perf_counter() - t
        assert not any(bad)
        print(f"{label}: {took:6.2f} s  {tokens / took / 1e6:6.2f}M tokens/s")
    for _ in range(3):
        out = Path(tempfile.mkdtemp())
        t = time.perf_counter()
        ps.write_shard(out, "s0", docs, role="sft", tokenizer_sha256="ab" * 32, vocab_size=VOCAB, eos_id=EOS, allowed_special_ids=sorted(ALLOWED),
                       special_ids=sorted(SPECIALS), max_tokens=1 << 26)
        took = time.perf_counter() - t
        shutil.rmtree(out)
        print(f"write_shard (with its own re-read check): {took:6.2f} s  {tokens / took / 1e6:6.2f}M tokens/s")
