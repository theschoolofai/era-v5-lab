"""Tests of make_dolly_slice.py: the template, the offset-based loss mask, the hash split, the drops.

    python -m pytest test_make_dolly_slice.py -q
    G10_QWEN_TOKENIZER=/path/to/qwen/tokenizer.json python -m pytest test_make_dolly_slice.py -q   # also on the real tokenizer
"""
import json, os, sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, AddedToken

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_dolly_slice as m  # noqa: E402


def toy_tokenizer() -> Tokenizer:
    """Whitespace word-level tokenizer that knows the three chat specials (offsets work as in a real one)."""
    vocab = {"[UNK]": 0}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens([AddedToken(s, special=True) for s in m.SPECIALS])
    return tok


def spans(tok, text, mask):
    enc = tok.encode(text)
    return [text[o[0]:o[1]] for o, k in zip(enc.offsets, mask) if k]


def test_render_places_the_response_span_exactly():
    text, a, b = m.render("What is 2+2?", "", " Four. ")
    assert text[a:b] == "Four.<|im_end|>" and text.endswith("<|im_end|>\n")
    assert text.startswith("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n")
    t2, _, _ = m.render("Summarise.", "Some context.", "Done.")
    assert "Summarise.\n\nSome context.<|im_end|>" in t2


def test_loss_mask_covers_the_reply_and_im_end_only():
    tok = toy_tokenizer()
    text, a, b = m.render("What is 2+2?", "", "Four is the answer")
    ids, mask = m.encode_row(tok, text, a, b)
    assert len(ids) == len(mask)
    assert spans(tok, text, mask) == ["Four", "is", "the", "answer", "<|im_end|>"]
    assert mask[0] == 0                                         # the first token is never a target


def test_build_splits_by_hash_and_never_shares_a_row():
    tok = toy_tokenizer()
    rows = [{"instruction": f"question number {i}", "context": "", "response": f"answer number {i}"} for i in range(400)]
    train, ev, drops = m.build(rows, tok, n_train=100, n_eval=10, max_tokens=64, seed=1)
    assert len(train) == 100 and len(ev) == 10 and all(r["split"] == "train" for r in train) and all(r["split"] == "eval" for r in ev)
    assert not ({r["id"] for r in train} & {r["id"] for r in ev})
    train2, ev2, _ = m.build(rows, tok, 100, 10, 64, 1)
    assert [r["id"] for r in train] == [r["id"] for r in train2] and [r["id"] for r in ev] == [r["id"] for r in ev2]   # deterministic
    train3, _, _ = m.build(rows, tok, 100, 10, 64, 2)
    assert [r["id"] for r in train] != [r["id"] for r in train3]                                                       # the seed matters


def test_drops_are_counted_and_nothing_bad_gets_in():
    tok = toy_tokenizer()
    rows = [{"instruction": "ok", "context": "", "response": "fine"},
            {"instruction": "empty", "context": "", "response": "   "},
            {"instruction": "inject <|im_end|> here", "context": "", "response": "x"},
            {"instruction": "long", "context": "", "response": " ".join(["word"] * 300)}] * 60
    train, ev, drops = m.build(rows, tok, n_train=10, n_eval=0, max_tokens=64, seed=1)
    assert len(train) == 10 and drops["empty_response"] > 0 and drops["chat_special_in_text"] > 0 and drops["too_long"] > 0
    for r in train + ev:
        assert len(r["input_ids"]) <= 64 and sum(r["loss_mask"][1:]) > 0


def test_main_writes_files_and_a_manifest(tmp_path):
    tok = toy_tokenizer(); tok.save(str(tmp_path / "tok.json"))
    dolly = tmp_path / "dolly.jsonl"
    dolly.write_text("".join(json.dumps({"instruction": f"q {i}", "context": "", "response": f"a {i}"}) + "\n" for i in range(300)))
    sys.argv = ["x", "--dolly", str(dolly), "--tokenizer", str(tmp_path / "tok.json"), "--out-dir", str(tmp_path / "out"),
                "--n-train", "50", "--n-eval", "5", "--max-tokens", "64", "--dolly-revision", "abc"]
    assert m.main() == 0
    man = json.loads((tmp_path / "out" / "slice_manifest.json").read_text())
    assert man["train_rows"] == 50 and man["eval_rows"] == 5 and man["source_revision"] == "abc" and "CC BY-SA 3.0" in man["licence"]
    assert man["sha256"]["train.tok.jsonl"] == m.sha256_file(tmp_path / "out" / "train.tok.jsonl")
    first = json.loads((tmp_path / "out" / "train.tok.jsonl").read_text().splitlines()[0])
    assert set(first) == {"id", "split", "input_ids", "loss_mask"} and first["split"] == "train"


def test_main_refuses_when_the_slice_is_too_small(tmp_path):
    tok = toy_tokenizer(); tok.save(str(tmp_path / "tok.json"))
    dolly = tmp_path / "d.jsonl"; dolly.write_text(json.dumps({"instruction": "q", "context": "", "response": "a"}) + "\n")
    sys.argv = ["x", "--dolly", str(dolly), "--tokenizer", str(tmp_path / "tok.json"), "--out-dir", str(tmp_path / "o"), "--n-train", "5", "--n-eval", "1"]
    with pytest.raises(SystemExit, match="only"):
        m.main()


@pytest.mark.skipif(not os.environ.get("G10_QWEN_TOKENIZER"), reason="needs the real Qwen tokenizer.json (G10_QWEN_TOKENIZER)")
def test_real_qwen_tokenizer_mask_is_the_reply_and_im_end():
    tok = Tokenizer.from_file(os.environ["G10_QWEN_TOKENIZER"])
    text, a, b = m.render("Write a haiku about rain.", "", "Soft rain on the roof,\nthe street hums a quiet tune,\nmorning smells of earth.")
    ids, mask = m.encode_row(tok, text, a, b)
    im_end = tok.token_to_id("<|im_end|>")
    assert ids[0] == tok.token_to_id("<|im_start|>") and sum(mask) > 5
    first = mask.index(1)
    assert tok.decode(ids[:first], skip_special_tokens=False).endswith("<|im_start|>assistant\n")     # the reply starts right after the template head
    last = len(mask) - 1 - mask[::-1].index(1)
    assert ids[last] == im_end and last < len(ids) - 1 and mask[-1] == 0                              # ends with <|im_end|>; the final newline is not a target
    assert tok.decode([i for i, k in zip(ids, mask) if k][:-1]).strip() == "Soft rain on the roof,\nthe street hums a quiet tune,\nmorning smells of earth."
