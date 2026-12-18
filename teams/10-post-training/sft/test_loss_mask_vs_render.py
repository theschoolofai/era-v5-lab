"""B4: the stored loss mask agrees with render.py, by an oracle that does not use the converter's own span code.

convert.train_spans picks the trained characters and the codec turns them into a token mask. This test derives the expected mask
again from the two things render.py fixes: the order and roles of the turns (read back from the rendered text), and the marker ids
in the stored ids. Expected rule: a turn is trained only if it is an assistant turn whose source message is not train=False; its
trained tokens are the ones after the "assistant\\n" header up to and including <|im_end|>. Every other token is 0: the effort
system turn, system, user and tool turns, <|im_start|>, headers, the newline after <|im_end|>, and <|endoftext|>.

The stub encoder always runs. With V5_DICT_DIR and V5_ENCODER set, the same cases run on the real final dictionary, and the
header length is also checked by decoding the stored ids.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "chat-format"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


convert = _load("g10_convert_b4", HERE / "convert.py")
native = _load("g10_native_codec_b4", HERE / "native_codec.py")
import render  # noqa: E402
from splice_encode import LIVE_MARKERS  # noqa: E402

MK = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}


def _ctx_encode(texts):
    out = []
    for t in texts:
        ids, i = [], 0
        while i < len(t):
            if t[i] == "\n" and i + 1 < len(t):
                ids.append(100 + ord(t[i + 1]) % 90)
                i += 2
            else:
                ids.append(5 + ord(t[i]) % 90)
                i += 1
        out.append(np.array(ids, dtype=np.uint32))
    return out


def _stub():
    return native.NativeCodec.from_encoder(_ctx_encode, MK, provenance={"dictionary_sha256": "stub", "encoder_sha256": "stub"}, vocab_size=2048)


def _real():
    d, enc = os.environ.get("V5_DICT_DIR"), os.environ.get("V5_ENCODER")
    if not d or not enc or not os.path.isdir(d) or not os.path.exists(enc):
        pytest.skip("real encoder/dictionary not available (set V5_DICT_DIR and V5_ENCODER)")
    try:
        return native.NativeCodec.from_dirs(d, enc)
    except ImportError as exc:
        pytest.skip(f"tokenize_stage not importable: {exc}")


CODECS = [pytest.param(_stub, id="stub"), pytest.param(_real, id="real-dictionary")]

TOOL_CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Pune"}}}

CASES = {
    "one_exchange": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}],
    "system_prompt": [{"role": "system", "content": "Be short."}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
    "two_turns_first_excluded": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "EARLIER", "train": False},
                                 {"role": "user", "content": "q2"}, {"role": "assistant", "content": "TARGET"}],
    "reasoning_then_answer": [{"role": "user", "content": "Solve 3*7"}, {"role": "assistant", "reasoning": "3 times 7 is 21.", "content": "21"}],
    "tool_round_trip": [{"role": "user", "content": "Weather in Pune?"},
                        {"role": "assistant", "content": "", "tool_calls": [TOOL_CALL]},
                        {"role": "tool", "tool_call_id": "call_1", "content": "31 C, clear"},
                        {"role": "assistant", "content": "It is 31 C and clear."}],
    "hindi": [{"role": "user", "content": "नमस्ते, 2+2 क्या है?"}, {"role": "assistant", "content": "उत्तर 4 है।"}],
    "telugu": [{"role": "user", "content": "హలో, 3+3 ఎంత?"}, {"role": "assistant", "content": "సమాధానం 6."}],
    "newline_edges": [{"role": "user", "content": "a\n\nb\n"}, {"role": "assistant", "content": "\nline1\nline2\n"}],
}


def build(codec, msgs):
    effort, text, spans = convert.finish_row(msgs, [codec.count(s) for s in convert.prepare_row(msgs)])
    return effort, text, native.build_record("t/0", "t", codec, text, spans, msgs, effort)


def oracle(codec, text, ids, msgs):
    """Expected mask from render's turn order and the marker ids. No use of convert.train_spans."""
    im_start, im_end = codec.markers["<|im_start|>"], codec.markers["<|im_end|>"]
    roles = re.findall(re.escape("<|im_start|>") + r"([a-z]+)\n", text)       # render fixes: every turn opens with <|im_start|>role\n
    starts = [i for i, x in enumerate(ids) if x == im_start]
    assert len(starts) == len(roles), "turn count in ids differs from turns in the rendered text"
    flags = iter(m.get("train", True) for m in msgs if m["role"] == "assistant")
    expected = [0] * len(ids)
    for k, (role, s) in enumerate(zip(roles, starts)):
        e = next(i for i in range(s + 1, len(ids)) if ids[i] == im_end)
        h = len(codec.splicer.encode(role + "\n"))
        if codec.splicer.decode_rows is not None:      # real dictionary: the header tokens must decode to exactly "role\n"
            assert codec.splicer.decode(ids[s + 1 : s + 1 + h]) == role + "\n"
        trained = (role == "assistant") and next(flags)
        if trained:
            for i in range(s + 1 + h, e + 1):
                expected[i] = 1
    assert next(flags, None) is None, "more assistant messages than assistant turns"
    return expected


@pytest.mark.parametrize("make", CODECS)
@pytest.mark.parametrize("name", sorted(CASES))
def test_stored_mask_equals_the_render_oracle(make, name):
    codec = make()
    msgs = CASES[name]
    effort, text, rec = build(codec, msgs)
    ids = rec["input_ids"]
    assert ids == [int(x) for x in codec.splicer.encode(text)], "stored ids are not the splice encoder's ids of the rendered text"
    assert render.parse(text)["effort"] == effort
    assert rec["loss_mask"] == oracle(codec, text, ids, msgs)
    assert len(rec["loss_mask"]) == len(ids)


@pytest.mark.parametrize("make", CODECS)
def test_a_trained_turn_ends_on_im_end_and_nothing_after_it_is_trained(make):
    codec = make()
    _, text, rec = build(codec, CASES["two_turns_first_excluded"])
    ids, mask = rec["input_ids"], rec["loss_mask"]
    last_end = max(i for i, x in enumerate(ids) if x == codec.markers["<|im_end|>"])
    assert mask[last_end] == 1 and not any(mask[last_end + 1 :]), "the newline after <|im_end|> and <|endoftext|> must stay 0"
    assert ids[-1] == codec.markers["<|endoftext|>"] and mask[-1] == 0


@pytest.mark.parametrize("make", CODECS)
def test_think_and_tool_call_markers_inside_a_trained_turn_are_trained(make):
    codec = make()
    for name, marker in (("reasoning_then_answer", "<|think|>"), ("tool_round_trip", "<|tool_call|>")):
        _, text, rec = build(codec, CASES[name])
        pos = [i for i, x in enumerate(rec["input_ids"]) if x == codec.markers[marker]]
        assert pos and all(rec["loss_mask"][i] == 1 for i in pos), f"{marker} sits in an assistant body and must be trained"


@pytest.mark.parametrize("make", CODECS)
def test_tool_results_and_effort_turn_are_never_trained(make):
    codec = make()
    _, text, rec = build(codec, CASES["tool_round_trip"])
    ids, mask = rec["input_ids"], rec["loss_mask"]
    pos = [i for i, x in enumerate(ids) if x == codec.markers["<|tool_result|>"]]
    assert pos and all(mask[i] == 0 for i in pos)
    first_end = next(i for i, x in enumerate(ids) if x == codec.markers["<|im_end|>"])   # the effort system turn
    assert not any(mask[: first_end + 1])


@pytest.mark.parametrize("make", CODECS)
def test_a_row_whose_assistant_turns_are_all_excluded_is_refused_not_stored_with_an_empty_mask(make):
    codec = make()
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "train": False}]
    with pytest.raises(convert.Skip, match="no eligible target"):
        build(codec, msgs)
