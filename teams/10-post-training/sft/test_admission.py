"""PT-010: admission after final encoding. Every case below is an explicit, counted outcome; nothing is silently cut or kept."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g10_convert_adm", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)



@pytest.fixture
def tokenizer_path(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    tok = tokenizers.Tokenizer(tokenizers.models.BPE(unk_token=None))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(vocab_size=400, special_tokens=list(convert.T.values()),
                                             initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(["def add(a, b): return a + b", "Write add.", "word word word a short answer q ok"], trainer)
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    return str(path)


def rowmsgs(*pairs):
    return [{"role": r, "content": c} for r, c in pairs]


def admit(messages, **kw):
    """finish_row's checks on a transcript: (outcome, detail)."""
    try:
        convert.finish_row(messages, [1] * len(convert.prepare_row(messages)))
        return "ok"
    except convert.Skip as exc:
        return str(exc)


def test_user_only_input_is_refused_by_name():
    assert admit(rowmsgs(("user", "hello?"))) == "no assistant turn"


def test_selected_mask_empty_is_refused_by_name():
    msgs = rowmsgs(("user", "q"), ("assistant", "a"))
    msgs[1]["train"] = False
    assert admit(msgs) == "no eligible target"


def test_closed_reasoning_with_no_final_answer_is_refused():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "think": "long reasoning", "content": ""}]
    assert admit(msgs) == "reasoning without a final answer"
    msgs[1]["content"] = "   "
    assert admit(msgs) == "reasoning without a final answer"


def test_a_tool_call_turn_without_text_is_complete():
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}, "id": None}]}]
    assert admit(msgs) == "ok"


def test_a_complete_reasoning_answer_is_admitted():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "think": "why", "content": "because"}]
    assert admit(msgs) == "ok"


def test_an_excluded_turn_without_an_answer_does_not_block_a_selected_complete_one():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "think": "t", "content": "", "train": False},
            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "answer", "train": True}]
    assert admit(msgs) == "ok"


# ---- after final encoding: positive target tokens and the profile length (pure function)

@pytest.mark.parametrize("n_tokens,n_target,max_len,want", [
    (100, 10, 100, None),                                  # exact-length boundary is admitted
    (101, 10, 100, "overlength"),                          # one over is refused whole
    (5000, 4990, 4096, "overlength"),                      # huge plain answer
    (4200, 3, 4096, "overlength"),                         # long prompt, short answer
    (50, 0, 100, "no target tokens"),                      # empty after encoding
    (50, 5, None, None),                                   # no profile: no length gate (explicit)
])
def test_admit_encoded_outcomes(n_tokens, n_target, max_len, want):
    if want is None:
        assert convert.admit_encoded(n_tokens, n_target, max_len) is None
    else:
        with pytest.raises(convert.Skip, match=want):
            convert.admit_encoded(n_tokens, n_target, max_len)


def test_convert_counts_every_outcome_with_a_profile(tokenizer_path):
    ok = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a short answer"}]}
    user_only = {"messages": [{"role": "user", "content": "just a question"}]}
    reasoning_only = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "reasoning_content": "thinking"}]}
    huge = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "word " * 3000}]}
    long_prompt = {"messages": [{"role": "user", "content": "word " * 3000}, {"role": "assistant", "content": "ok"}]}
    rows = [ok, user_only, reasoning_only, huge, long_prompt]
    lines, manifest = convert.convert("sft-code-nemotron-cuda", rows, None, tokenizer_path, max_len=2048)
    sk = manifest["skipped"]
    assert manifest["rows"] == 1 and len(lines) == 1
    assert sk.get("no assistant turn") == 1
    assert sk.get("assistant turn is empty") == 1 or sk.get("reasoning without a final answer") == 1
    assert sk.get("overlength: more tokens than the profile") == 2
    assert manifest["max_len"] == 2048
    rec = json.loads(lines[0])
    assert sum(rec["loss_mask"]) > 0 and len(rec["input_ids"]) <= 2048
    # exact boundary: the admitted row's own length as the profile is admitted, one less refuses it
    n = len(rec["input_ids"])
    again, m2 = convert.convert("sft-code-nemotron-cuda", [ok], None, tokenizer_path, max_len=n)
    assert m2["rows"] == 1
    _, m3 = convert.convert("sft-code-nemotron-cuda", [ok], None, tokenizer_path, max_len=n - 1)
    assert m3["rows"] == 0 and m3["skipped"] == {"overlength: more tokens than the profile": 1}
