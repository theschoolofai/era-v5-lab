"""`native_codec.validate_record` has fast paths for the per-token checks (`_ints_in_range`, a mask comparison, a slice for the expected mask).
They must give exactly the verdict and the words of the element-by-element code they replace. The reference below is that code, copied
unchanged from `sft/native_codec.py` at lab main `1b4d9084` (before the fast paths; if the codec rule is changed on purpose, update the copy
with it, or these tests fail on purpose); every test runs both on the same record and compares: the same record passes both, or both raise
ValueError with the same message. Pure Python, no torch."""
from __future__ import annotations

import copy
import random
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_codec as nc  # noqa: E402

M = {"<|im_start|>": 129994, "<|im_end|>": 130816, "<|think|>": 130823, "<|/think|>": 130824, "<|tool_call|>": 130773, "<|/tool_call|>": 130825,
     "<|tool_result|>": 130774, "<|/tool_result|>": 130826, "<|endoftext|>": 130822}
CODEC = {"dictionary_sha256": "d1" * 32, "encoder_sha256": "e2" * 32, "vocab_size": 131_072, "markers": M, "contract": nc.CONTRACT}
PIN = {"dictionary_sha256": CODEC["dictionary_sha256"], "encoder_sha256": CODEC["encoder_sha256"]}
S, E = M["<|im_start|>"], M["<|im_end|>"]


def _reference_validate_record(rec: dict, expect_codec: dict | None = None) -> None:
    """Refuse a record that is not exactly what the codec writes (PT-010). Checks, without re-tokenising: the schema, the codec provenance
    (against expect_codec when a consumer pins one), integer ids inside the VALID vocabulary, turn boundaries that start with the pinned
    <|im_start|> and end with <|im_end|>, a trained turn that is an assistant turn with a source turn, a loss mask that equals exactly
    'body of every trained turn' (no header, no marker that opens a turn, no user, system or tool text), the source-turn list, and the
    content hash. Raises ValueError with the first problem."""
    for key in ("schema", "id", "input_ids", "loss_mask", "turns", "provenance"):
        if key not in rec:
            raise ValueError(f"record has no {key}")
    if rec["schema"] != nc.SCHEMA:
        raise ValueError(f"unknown record schema {rec['schema']!r}")
    codec = rec["provenance"].get("codec") if isinstance(rec["provenance"], dict) else None
    if not isinstance(codec, dict):
        raise ValueError("record has no codec provenance")
    if expect_codec is not None:
        if not expect_codec:
            raise ValueError("expect_codec is empty: pin the dictionary and encoder digests the consuming run uses")
        for k, v in expect_codec.items():
            if codec.get(k) != v:
                raise ValueError(f"record codec {k} is {codec.get(k)!r}, this run expects {v!r}")
    vocab, markers = codec.get("vocab_size"), codec.get("markers")
    if not nc._is_int(vocab) or vocab <= 0:
        raise ValueError(f"record codec vocab_size is {vocab!r}")
    if not isinstance(markers, dict) or not all(nc._is_int(markers.get(m)) for m in ("<|im_start|>", "<|im_end|>")):
        raise ValueError("record codec has no markers for <|im_start|> and <|im_end|>")
    if codec.get("contract") != nc.CONTRACT:
        raise ValueError(f"record codec contract is {codec.get('contract')!r}, expected {nc.CONTRACT!r}")
    ids, mask = rec["input_ids"], rec["loss_mask"]
    n = len(ids)
    if len(mask) != n:
        raise ValueError(f"input_ids and loss_mask differ in length ({n} vs {len(mask)})")
    for i, x in enumerate(ids):
        if not nc._is_int(x) or not 0 <= x < vocab:
            raise ValueError(f"input_ids[{i}] is {x!r}: not an integer inside the vocabulary [0, {vocab})")
    start_id, end_id = markers["<|im_start|>"], markers["<|im_end|>"]
    expected = [0] * n
    prev_end = 0
    for t in rec["turns"]:
        if not (nc._is_int(t.get("start")) and nc._is_int(t.get("body")) and nc._is_int(t.get("end")) and prev_end <= t["start"] < t["body"] <= t["end"] <= n):
            raise ValueError(f"turn boundaries {t.get('start')}..{t.get('body')}..{t.get('end')} are not ordered inside the {n} ids")
        if ids[t["start"]] != start_id:
            raise ValueError(f"turn at {t['start']} does not start with <|im_start|>")
        if ids[t["end"] - 1] != end_id:
            raise ValueError(f"turn ending at {t['end']} does not end with <|im_end|>")
        prev_end = t["end"]
        if t["train"]:
            if t.get("role") != "assistant":
                raise ValueError(f"turn at {t['start']} is trained but its role is {t.get('role')!r}, not an assistant")
            if not nc._is_int(t.get("source_turn")):
                raise ValueError(f"trained turn at {t['start']} has no source turn")
            for i in range(t["body"], t["end"]):
                expected[i] = 1
    for i, m in enumerate(mask):
        if not nc._is_int(m) or m not in (0, 1):
            raise ValueError(f"loss_mask[{i}] is {m!r}")
        if m != expected[i]:
            raise ValueError(f"loss_mask[{i}] is 1 outside every trained assistant turn body (header, marker or context)" if m else
                             f"loss_mask[{i}] is 0 inside a trained assistant turn body")
    if "train_turns" in rec:
        derived = [t["source_turn"] for t in rec["turns"] if t["train"]]
        if None not in rec["train_turns"] and rec["train_turns"] != derived:
            raise ValueError(f"source turn identity: train_turns {rec['train_turns']} but the turn table trains source turns {derived}")
    if rec.get("content_sha256") != nc.content_hash(rec):
        raise ValueError("content_sha256 is missing or does not match the ids, mask and turns")


def make(rng: random.Random, n_turns: int = 3, mean: int = 40, with_train_turns: bool = True) -> dict:
    ids, mask, turns = [], [], []
    for k in range(n_turns):
        role = ("system", "user", "assistant")[k % 3]
        start, body_len = len(ids), rng.randint(2, mean)
        ids += [S, 5000 + k] + [rng.randrange(1000, 120000) for _ in range(body_len)] + [E]
        trained = role == "assistant"
        mask += [0] * (len(ids) - start)
        if trained:
            for j in range(start + 2, len(ids)):
                mask[j] = 1
        turns.append({"role": role, "source_turn": None if k == 0 else k - 1, "train": trained, "start": start, "body": start + 2, "end": len(ids)})
    rec = {"schema": nc.SCHEMA, "id": f"r/{rng.randrange(10**9)}", "set": "r", "effort": "high", "input_ids": ids, "loss_mask": mask, "turns": turns,
           "provenance": {"codec": copy.deepcopy(CODEC)}}
    if with_train_turns:
        rec["train_turns"] = [t["source_turn"] for t in turns if t["train"]]
    rec["content_sha256"] = nc.content_hash(rec)
    return rec


def verdict(fn, rec, **kw):
    try:
        fn(copy.deepcopy(rec), **kw)
    except ValueError as exc:
        return ("ValueError", str(exc))
    return ("ok", None)


def same(rec, **kw):
    a, b = verdict(_reference_validate_record, rec, **kw), verdict(nc.validate_record, rec, **kw)
    assert a == b, (a, b)
    return a


def reseal(rec):
    rec["content_sha256"] = nc.content_hash(rec)
    return rec


class MyInt(int):
    pass


def _timed(fn, records) -> float:
    t = time.perf_counter()
    for r in records:
        fn(r, expect_codec=PIN)
    return time.perf_counter() - t


def test_valid_records_pass_both_ways_and_with_every_shape_of_turn_table():
    rng = random.Random(1)
    for n_turns in (1, 2, 3, 6, 9):
        for mean in (2, 5, 40, 300):
            rec = make(rng, n_turns, mean)
            assert same(rec, expect_codec=PIN) == ("ok", None)
            assert same(make(rng, n_turns, mean, with_train_turns=False)) == ("ok", None)


def test_every_kind_of_bad_id_gets_the_same_verdict_and_the_same_words():
    rng = random.Random(2)
    for value in (True, False, "7", 7.0, None, -1, 131_072, 10**12, [1], -(10**12)):
        for position in ("first", "middle", "last"):
            rec = make(rng)
            i = {"first": 0, "middle": len(rec["input_ids"]) // 2, "last": len(rec["input_ids"]) - 1}[position]
            rec["input_ids"][i] = value
            got = same(reseal(rec))
            assert got[0] == "ValueError" and "input_ids[" in got[1], (value, got)


def test_an_int_subclass_that_is_not_a_bool_is_accepted_by_both():
    rng = random.Random(3)
    rec = make(rng)
    rec["input_ids"][4] = MyInt(rec["input_ids"][4])                                  # not exactly `int`: the fast path declines, the loop accepts
    assert same(reseal(rec)) == ("ok", None)
    rec = make(rng)
    rec["loss_mask"][0] = MyInt(0)
    assert same(reseal(rec)) == ("ok", None)


def test_numpy_or_tuple_input_gets_the_same_verdict_and_words_as_before():
    np = pytest.importorskip("numpy")
    rng = random.Random(10)
    for wrap in (tuple, np.array):
        rec = make(rng)
        rec["input_ids"] = wrap(rec["input_ids"])                                      # numpy ints are not `int`: the old code refuses the first one, with its words
        same(rec)
        rec = make(rng)
        rec["loss_mask"] = wrap(rec["loss_mask"])
        same(rec)
    one = make(rng, 1, 2)
    one["input_ids"], one["loss_mask"] = np.array(one["input_ids"][:1]), np.array([0])
    same(one)


def test_every_kind_of_bad_mask_gets_the_same_verdict_and_the_same_words():
    rng = random.Random(4)
    for value in (2, -1, True, False, None, "1", 1.0, 0.0, [0]):
        for position in (0, 1, 2, "inside", "last"):
            rec = make(rng)
            i = len(rec["loss_mask"]) - 1 if position == "last" else (len(rec["loss_mask"]) // 2 + 3 if position == "inside" else position)
            rec["loss_mask"][i] = value
            same(reseal(rec))
    flipped = make(rng)
    flipped["loss_mask"] = [1 - m for m in flipped["loss_mask"]]                      # every element a valid 0/1, none where the turn table says
    assert same(reseal(flipped))[0] == "ValueError"
    ones = make(rng)
    j = next(i for i, m in enumerate(ones["loss_mask"]) if m == 1)
    ones["loss_mask"][j] = 0                                                           # a zero inside a trained body
    assert same(reseal(ones))[0] == "ValueError"
    outside = make(rng)
    outside["loss_mask"][0] = 1                                                        # a one on a marker
    assert same(reseal(outside))[0] == "ValueError"


def test_lengths_empty_records_and_turn_table_errors_get_the_same_verdict():
    rng = random.Random(5)
    short = make(rng)
    short["loss_mask"] = short["loss_mask"][:-1]
    same(reseal(short))
    empty = make(rng)
    empty.update(input_ids=[], loss_mask=[], turns=[], train_turns=[])
    assert same(reseal(empty)) == ("ok", None)                                         # nothing to check: both accept, as before
    for field, value in (("start", 3), ("body", 1), ("end", 10**6), ("start", -1), ("body", True), ("end", None), ("train", False), ("role", "user")):
        rec = make(rng)
        rec["turns"][2][field] = value
        same(reseal(rec))
    overlap = make(rng)
    overlap["turns"][1]["start"] = overlap["turns"][0]["start"]
    same(reseal(overlap))
    notrain = make(rng)
    notrain["turns"][0]["train"] = True                                                # a trained system turn
    same(reseal(notrain))
    swapped = make(rng)
    swapped["train_turns"] = [99]
    same(reseal(swapped))
    stale = make(rng)
    stale["input_ids"][5] = 7777                                                       # content hash no longer matches
    assert same(stale)[0] == "ValueError"


def test_missing_keys_schema_codec_and_pins_get_the_same_verdict():
    rng = random.Random(6)
    for key in ("schema", "id", "input_ids", "loss_mask", "turns", "provenance"):
        rec = make(rng)
        del rec[key]
        same(rec)
    rec = make(rng)
    rec["schema"] = "x"
    same(rec)
    rec = make(rng)
    rec["provenance"]["codec"]["contract"] = "other"
    same(rec)
    rec = make(rng)
    rec["provenance"]["codec"]["vocab_size"] = 0
    same(rec)
    rec = make(rng)
    same(rec, expect_codec={"dictionary_sha256": "0" * 64})
    same(rec, expect_codec={})


def test_a_few_thousand_random_corruptions_never_split_the_two():
    rng = random.Random(7)
    verdicts = {"ok": 0, "ValueError": 0}
    for _ in range(3000):
        rec = make(rng, rng.randint(1, 5), rng.choice([2, 6, 30]))
        for _ in range(rng.randint(1, 3)):
            kind = rng.randrange(6)
            n = len(rec["input_ids"])
            i = rng.randrange(max(n, 1))
            if kind == 0 and rec["input_ids"]:
                rec["input_ids"][rng.randrange(len(rec["input_ids"]))] = rng.choice([-1, 131_072, True, "a", None, 2.5, MyInt(9), rng.randrange(120000)])
            elif kind == 1 and rec["loss_mask"]:
                rec["loss_mask"][rng.randrange(len(rec["loss_mask"]))] = rng.choice([0, 1, 2, -1, True, None, "0", 1.0, MyInt(1)])
            elif kind == 2:
                rec["input_ids"].insert(i, rng.randrange(120000))
            elif kind == 3 and rec["loss_mask"]:
                del rec["loss_mask"][rng.randrange(len(rec["loss_mask"]))]
            elif kind == 4 and rec["turns"]:
                t = rng.choice(rec["turns"])
                t[rng.choice(["start", "body", "end"])] = rng.choice([0, 1, n, n + 1, -1, 2.0, True])
            else:
                rec["train_turns"] = rng.choice([[], [0], [None], [1, 1]])
        if rng.random() < 0.85:
            try:
                reseal(rec)
            except (TypeError, ValueError):
                pass
        verdicts[same(rec, expect_codec=PIN)[0]] += 1
    assert verdicts["ok"] > 100 and verdicts["ValueError"] > 100, verdicts            # the sample holds both outcomes, so the comparison means something


def test_the_fast_path_is_faster_on_a_long_record_and_not_slower_on_a_bad_one():
    rng = random.Random(8)
    rec = make(rng, 3, 200_000)                                                        # about 400,000 tokens
    nc.validate_record(rec, expect_codec=PIN)
    best = {}
    for name, fn in (("reference", _reference_validate_record), ("fast", nc.validate_record)):
        times = []
        for _ in range(3):
            t = time.perf_counter()
            fn(rec, expect_codec=PIN)
            times.append(time.perf_counter() - t)
        best[name] = min(times)
    assert best["fast"] < best["reference"], best                                      # a wide margin in practice (about 3x); the test asks only for "faster"


def _whole_cut(count: int, top: int) -> None:
    """The whole `post_shard_cut.cut_records` on the same records, with the reference and then the fast `validate_record` (the cut imports
    `native_codec` itself, so setting the module's function is what it calls). Needs `sft/post_shard_cut.py` (PR #2231)."""
    import gzip
    import json
    import tempfile
    import shutil
    try:
        import post_shard_cut as cut
    except ImportError:
        print("whole cut: sft/post_shard_cut.py is not in this tree (PR #2231), so only the check was timed")
        return
    gen = random.Random(11)
    tmp = Path(tempfile.mkdtemp())
    try:
        src = tmp / "records.jsonl.gz"
        with gzip.open(src, "wt", encoding="utf-8", compresslevel=1) as h:
            for _ in range(count):
                h.write(json.dumps(make(gen, 3, top)) + "\n")
        fast = nc.validate_record
        for label, fn in (("reference", _reference_validate_record), ("fast     ", fast), ("reference", _reference_validate_record), ("fast     ", fast)):
            nc.validate_record = fn
            t = time.perf_counter()
            rel = cut.cut_records([str(src)], str(tmp / f"out-{label.strip()}-{time.monotonic_ns()}"), tokenizer_sha256="ab" * 32,
                                  dictionary_sha256=PIN["dictionary_sha256"], encoder_sha256=PIN["encoder_sha256"])
            took = time.perf_counter() - t
            print(f"whole cut, {label}: {took:6.2f} s  {rel['tokens'] / took / 1e6:6.2f}M tokens/s  ({rel['documents']} documents, {len(rel['left_out'])} left out)")
        nc.validate_record = fast
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":      # python sft/test_native_codec_fast.py [records] [turn body tokens, upper bound]: the check alone, then the whole cut
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 530
    gen = random.Random(9)
    records = [make(gen, 3, top) for _ in range(count)]
    tokens = sum(len(r["input_ids"]) for r in records)
    print(f"{count} records, {tokens:,} tokens")
    for label, fn in (("reference", _reference_validate_record), ("fast     ", nc.validate_record)):
        took = min(timeit for timeit in (_timed(fn, records) for _ in range(2)))
        print(f"{label}: {took:6.2f} s  {tokens / took / 1e6:6.2f}M tokens/s")
    del records
    _whole_cut(count, top)
