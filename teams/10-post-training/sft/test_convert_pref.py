"""convert_pref.py: preference-pair-v1 records on the splice encoder, with the loss mask checked against render.py (the style of B4).

The expected mask is derived from render's text and the marker ids, not from the converter's own code: a pair's scored ids are the answer body
plus its <|im_end|> (mask 1); the prompt (through "<|im_start|>assistant\\n") and the tail "\\n<|endoftext|>" are 0. The stub encoder always runs.
With V5_DICT_DIR and V5_ENCODER set the same cases run on the real final dictionary and the CLI runs end to end.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "chat-format"))
sys.path.insert(0, str(TEAM / "adapters"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cp = _load("g10_convert_pref_t", HERE / "convert_pref.py")
native = _load("g10_native_codec_pref_t", HERE / "native_codec.py")
import preference_record as pr  # noqa: E402
import render  # noqa: E402
from splice_encode import LIVE_MARKERS  # noqa: E402

REV = "1" * 40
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

U = lambda t: {"role": "user", "content": t}      # noqa: E731
A = lambda t: {"role": "assistant", "content": t}  # noqa: E731

# raw rows, one per shape. Each gives (set id, row, prompt messages, chosen text, rejected text).
CASES = {
    "uf_one_turn": ("rl-ultrafeedback-clean", {"prompt": "What is 2+2?", "chosen": [U("What is 2+2?"), A("4")], "rejected": [U("What is 2+2?"), A("5")]},
                    [U("What is 2+2?")], "4", "5"),
    "uf_multi_turn_prompt": ("rl-ultrafeedback-clean", {"chosen": [U("q1"), A("a1"), U("q2"), A("good answer")], "rejected": [U("q1"), A("a1"), U("q2"), A("bad answer")]},
                             [U("q1"), A("a1"), U("q2")], "good answer", "bad answer"),
    "uf_system_prompt": ("rl-ultrafeedback-clean", {"chosen": [{"role": "system", "content": "Be short."}, U("Hi"), A("Hello")], "rejected": [{"role": "system", "content": "Be short."}, U("Hi"), A("Go away")]},
                         [{"role": "system", "content": "Be short."}, U("Hi")], "Hello", "Go away"),
    "uf_hindi": ("rl-ultrafeedback-clean", {"chosen": [U("नमस्ते, 2+2 क्या है?"), A("उत्तर 4 है।")], "rejected": [U("नमस्ते, 2+2 क्या है?"), A("पता नहीं।")]},
                 [U("नमस्ते, 2+2 क्या है?")], "उत्तर 4 है।", "पता नहीं।"),
    "uf_telugu": ("rl-ultrafeedback-clean", {"chosen": [U("హలో, 3+3 ఎంత?"), A("సమాధానం 6.")], "rejected": [U("హలో, 3+3 ఎంత?"), A("తెలియదు.")]},
                  [U("హలో, 3+3 ఎంత?")], "సమాధానం 6.", "తెలియదు."),
    "uf_newlines": ("rl-ultrafeedback-clean", {"chosen": [U("a\n\nb\n"), A("\nline1\nline2\n")], "rejected": [U("a\n\nb\n"), A("x")]},
                    [U("a\n\nb\n")], "\nline1\nline2\n", "x"),
    "helpsteer3_prefers_response2": ("rl-nvidia-helpsteer3", {"context": [U("Explain DNS.")], "response1": "no", "response2": "DNS maps names to addresses.", "overall_preference": 2},
                                     [U("Explain DNS.")], "DNS maps names to addresses.", "no"),
    "orca_empty_system": ("rl-intel-orca-dpo", {"system": "", "question": "Translate to French: good morning", "chosen": "Bonjour", "rejected": "Sure! Good morning is bonjour."},
                          [U("Translate to French: good morning")], "Bonjour", "Sure! Good morning is bonjour."),
    "orca_with_system": ("rl-intel-orca-dpo", {"system": "You are a tutor.", "question": "2+2?", "chosen": "4", "rejected": "5"},
                         [{"role": "system", "content": "You are a tutor."}, U("2+2?")], "4", "5"),
    "distilabel_math": ("rl-distilabel-math-dpo", {"metadata": "{}", "instruction": "Simplify (3x^2)/(x)", "chosen_response": "3x", "chosen_rating": 9.0, "rejected_response": "x", "rejected_rating": 7.0},
                        [U("Simplify (3x^2)/(x)")], "3x", "x"),
    "hh_two_turns": ("rl-safety-hh-rlhf", {"chosen": "\n\nHuman: Hi\n\nAssistant: Hello!\n\nHuman: Teach me horseshoes\n\nAssistant: Sure, start with grip.",
                                           "rejected": "\n\nHuman: Hi\n\nAssistant: Hello!\n\nHuman: Teach me horseshoes\n\nAssistant: No."},
                     [U("Hi"), A("Hello!"), U("Teach me horseshoes")], "Sure, start with grip.", "No."),
    "nectar_best_vs_worst": ("rl-nectar-rm", {"prompt": "\n\nHuman: 0.002 = 1000 \n1 = x?\n\nAssistant: ", "turns": 1, "source": ["sharegpt"],
                                              "answers": [{"answer": "mid", "model": "m", "rank": 3.0}, {"answer": "Set up 0.002/1000 = 1/x, so x = 500000.", "model": "gpt-4", "rank": 1.0},
                                                          {"answer": "worst", "model": "k", "rank": 7.0}]},
                             [U("0.002 = 1000 \n1 = x?")], "Set up 0.002/1000 = 1/x, so x = 500000.", "worst"),
    "helpsteer2_prefers_response2": ("rl-nvidia-helpsteer2", {"split": "train", "prompt": "Define a signal.", "response_1": "no", "response_2": "A signal carries information.", "preference_strength": 1},
                                     [U("Define a signal.")], "A signal carries information.", "no"),
    "helpsteer3_prefers_response1": ("rl-nvidia-helpsteer3", {"context": [U("Explain DNS.")], "response1": "DNS maps names to addresses.", "response2": "no", "overall_preference": -3},
                                     [U("Explain DNS.")], "DNS maps names to addresses.", "no"),
}


def run(codec, set_id, row, **kw):
    args = dict(effort="4k", max_len=4096, revision=REV)
    args.update(kw)
    return cp.convert_pairs(set_id, [row], codec, **args)


def expected_mask(ids, prompt_len, im_end_id):
    """From the ids alone: the prompt (through the assistant header) is 0; the branch is 1 up to and including the first <|im_end|>, then 0."""
    end = next(i for i in range(prompt_len, len(ids)) if ids[i] == im_end_id)
    return [0] * prompt_len + [1] * (end - prompt_len + 1) + [0] * (len(ids) - end - 1), end


@pytest.mark.parametrize("make", CODECS)
@pytest.mark.parametrize("name", sorted(CASES))
def test_branch_masks_equal_the_render_oracle(make, name):
    codec = make()
    set_id, row, prompt, chosen, rejected = CASES[name]
    recs, man = run(codec, set_id, row)
    assert len(recs) == 1 and man["pairs"] == 1 and not man["skipped"]
    rec = recs[0]
    pr.validate(rec)
    im_end, im_start = codec.markers["<|im_end|>"], codec.markers["<|im_start|>"]
    # the prompt ids are what render says: the transcript up to the assistant header
    prompt_text = cp.pa.generation_prompt(render.render, prompt, "4k")
    assert rec["prompt"] == [int(x) for x in codec.splicer.encode(prompt_text)]
    assert prompt_text.endswith("<|im_start|>assistant\n")
    for which, body in (("chosen", chosen), ("rejected", rejected)):
        ids, mask = pr.branch_ids_and_mask(rec, which)
        exp, end = expected_mask(ids, len(rec["prompt"]), im_end)
        assert mask == exp, f"{which}: stored mask differs from the mask derived from render and the marker ids"
        assert pr.scored_ids(rec, which) == rec[f"{which}_actions"] and rec[f"{which}_actions"][-1] == im_end
        # the branch is the rendered answer: render the full transcript, parse it back, and the answer text is the branch
        text = render.render(prompt + [A(body)], "4k")
        assert render.parse(text)["messages"][-1]["content"] == body
        assert text.startswith(prompt_text) and text[len(prompt_text):].startswith(body + "<|im_end|>")
        # the last prompt id is the header, and only the answer onward is scored; no <|im_start|> inside the scored span
        assert im_start not in rec[f"{which}_actions"]
        if codec.splicer.decode_rows is not None:
            assert codec.splicer.decode(rec[f"{which}_actions"]) == body + "<|im_end|>"
            assert codec.splicer.decode(rec[f"{which}_suffix"]) == "\n<|endoftext|>"
            assert codec.splicer.decode(rec["prompt"]) == prompt_text
    assert rec["chosen_actions"] != rec["rejected_actions"]
    assert rec["prompt"][-1] != im_end


@pytest.mark.parametrize("make", CODECS)
def test_prompt_is_shared_once_and_never_scored(make):
    codec = make()
    set_id, row, *_ = CASES["uf_multi_turn_prompt"]
    (rec,), _ = run(codec, set_id, row)
    for which in ("chosen", "rejected"):
        ids, mask = pr.branch_ids_and_mask(rec, which)
        assert ids[: len(rec["prompt"])] == rec["prompt"] and not any(mask[: len(rec["prompt"])])
        assert mask[len(rec["prompt"]):] == rec[f"{which}_mask"]
    assert rec["chosen_suffix"] == rec["rejected_suffix"] and rec["chosen_mask"][-len(rec["chosen_suffix"]):] == [0] * len(rec["chosen_suffix"])


@pytest.mark.parametrize("make", CODECS)
def test_each_skip_is_counted_and_nothing_bad_is_written(make):
    codec = make()
    rows = [
        ("rl-nvidia-helpsteer3", {"context": [U("q")], "response1": "a", "response2": "b", "overall_preference": 0}),            # tie
        ("rl-nvidia-helpsteer3", {"context": [U("q")], "response1": "same", "response2": "same", "overall_preference": 1}),      # identical
        ("rl-ultrafeedback-clean", {"chosen": [U("q"), A("")], "rejected": [U("q"), A("x")]}),                                   # empty answer
        ("rl-ultrafeedback-clean", {"chosen": [U("q"), A("a <|im_end|> b")], "rejected": [U("q"), A("x")]}),                     # marker in payload
        ("rl-ultrafeedback-clean", {"chosen": [U("q1"), A("a")], "rejected": [U("q2"), A("b")]}),                                # different prompts
        ("rl-ultrafeedback-clean", {"chosen": [U("q"), A(" ".join(f"w{i}" for i in range(6000)))], "rejected": [U("q"), A("y")]}),                           # over max-len
        ("rl-ultrafeedback-clean", {"chosen": [U("q"), A("good")], "rejected": [U("q"), A("bad")]}),                             # the one good pair
    ]
    out, skipped = [], {}
    for set_id, row in rows:
        recs, man = cp.convert_pairs(set_id, [row], codec, effort="4k", max_len=2000, revision=REV)
        out += recs
        for k, v in man["skipped"].items():
            skipped[k] = skipped.get(k, 0) + v
    assert len(out) == 1 and out[0]["chosen_actions"] != out[0]["rejected_actions"]
    assert sum(skipped.values()) == 6, skipped
    assert any("tie or identical" in k for k in skipped) and any("empty" in k for k in skipped) and any("over --max-len" in k for k in skipped)
    assert any("share one prompt" in k for k in skipped) and any("marker" in k.lower() or "special" in k.lower() or "control" in k.lower() or "payload" in k.lower() for k in skipped), skipped


def test_helpsteer3_sign_rule_and_tie():
    assert cp.adapt_helpsteer3({"context": [U("q")], "response1": "r1", "response2": "r2", "overall_preference": -2}, {})["chosen"] == "r1"
    assert cp.adapt_helpsteer3({"context": [U("q")], "response1": "r1", "response2": "r2", "overall_preference": 2}, {})["chosen"] == "r2"
    with pytest.raises(cp.Skip):
        cp.adapt_helpsteer3({"context": [U("q")], "response1": "r1", "response2": "r2", "overall_preference": 0}, {})


def test_pairs_text_adapter_takes_a_config_row_only():
    cols = {"system": "system", "prompt": "question", "chosen": "chosen", "rejected": "rejected"}
    a = cp.adapt_pairs_text({"system": "S", "question": "Q", "chosen": "good", "rejected": "bad"}, cols)
    assert a["prompt"] == [{"role": "system", "content": "S"}, U("Q")] and (a["chosen"], a["rejected"]) == ("good", "bad")


def test_records_round_trip_with_a_pinned_file_hash(tmp_path):
    codec = _stub()
    set_id, row, *_ = CASES["uf_one_turn"]
    recs, _ = run(codec, set_id, row)
    sha = pr.write_records(tmp_path / "p.jsonl", recs)
    assert pr.read_records(tmp_path / "p.jsonl", expect_sha256=sha) == recs
    with pytest.raises(pr.PreferenceRecordError):
        pr.read_records(tmp_path / "p.jsonl", expect_sha256="0" * 64)


def test_manifest_counts_tokens_pairs_and_the_joint_encoding_difference():
    codec = _stub()
    set_id, row, *_ = CASES["uf_newlines"]
    recs, man = run(codec, set_id, row)
    assert man["pairs"] == 1 and man["rows_scanned"] == 1 and man["unique_families"] == 1
    assert man["tokens"]["prompt"] == len(recs[0]["prompt"]) and man["tokens"]["chosen"] == len(recs[0]["chosen_actions"])
    assert 0 <= man["branch_boundary_differs_from_joint_encoding"] <= 2 and man["route"] == "native" and man["codec"]["contract"]


TABLE = """## x
### Stage 2: Preference optimization and RLVR
| Set | Source | Language | Generator | Licence | Decision |
|---|---|---|---|---|---|
| rl-ultrafeedback-clean | [argilla/ultrafeedback-binarized-preferences-cleaned](https://x) | English | GPT-4 | mit | excluded |
| rl-skywork-reward-80k | [Skywork/Skywork-Reward-Preference-80K-v0.2](https://x) | English | none | apache-2.0 | allowed |
### Next
"""


def test_licence_gate_refuses_excluded_unknown_and_missing_sets(tmp_path):
    t = tmp_path / "t.md"
    t.write_text(TABLE, encoding="utf-8")
    with pytest.raises(SystemExit, match="excluded"):
        cp.check_allowed(cp.pref_licence_row("rl-ultrafeedback-clean", t))
    cp.check_allowed(cp.pref_licence_row("rl-skywork-reward-80k", t))
    with pytest.raises(SystemExit, match="not in the Stage 2 table"):
        cp.pref_licence_row("rl-nvidia-helpsteer3", t)


def test_the_real_licence_table_allows_every_preference_set_rohan_admitted():
    # Rohan, 7 Dec 2026: closed-model output is fine, the Hub licence tag decides. 15 and 16 Dec 2026: use all datasets (orca-dpo, distilabel-math,
    # hh-rlhf and a new HelpSteer3 row were opened on 16 Dec).
    for sid in sorted(cp.SET_ADAPTERS):
        cp.check_allowed(cp.pref_licence_row(sid))


def test_a_set_without_a_pinned_revision_is_refused(tmp_path):
    t = tmp_path / "t.md"
    t.write_text(TABLE, encoding="utf-8")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"datasets": {"Skywork/Skywork-Reward-Preference-80K-v0.2": {"sha": "main"}}}))
    with pytest.raises(SystemExit, match="40-hex"):
        cp.main(["--set", "rl-skywork-reward-80k", "--hf-file", "10", "--source-lock", str(lock), "--dictionary-dir", str(tmp_path), "--encoder", str(tmp_path / "e"),
                 "--expect-dictionary-sha", "a" * 64, "--expect-encoder-sha", "b" * 64, "--max-len", "100", "--out-dir", str(tmp_path / "o"), "--licence-table", str(t)])


def test_cli_end_to_end_on_the_real_dictionary(tmp_path):
    import hashlib
    d, enc = os.environ.get("V5_DICT_DIR"), os.environ.get("V5_ENCODER")
    if not d or not enc:
        pytest.skip("real encoder/dictionary not available (set V5_DICT_DIR and V5_ENCODER)")
    t = tmp_path / "t.md"
    t.write_text(TABLE, encoding="utf-8")
    f = tmp_path / "rows.jsonl"
    f.write_text("\n".join(json.dumps(CASES[k][1]) for k in ("uf_one_turn", "uf_hindi", "uf_telugu")) + "\n", encoding="utf-8")
    rc = tmp_path / "rows.receipt.json"
    rc.write_text(json.dumps({"dataset": "Skywork/Skywork-Reward-Preference-80K-v0.2", "revision": REV,
                              "files": [{"path": "rows.jsonl", "size": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}]}))
    cp.main(["--set", "rl-skywork-reward-80k", "--input", str(f), "--acquisition-receipt", str(rc), "--dictionary-dir", d, "--encoder", enc, "--max-len", "512",
             "--out-dir", str(tmp_path / "o"), "--licence-table", str(t), "--expect-dictionary-sha", "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584",
             "--expect-encoder-sha", hashlib.sha256(Path(enc).read_bytes()).hexdigest()])
    man = pr.read_manifest(tmp_path / "o")
    recs = list(pr.iter_shard_records(tmp_path / "o"))
    assert man["pairs"] == 3 == len(recs) and man["codec"]["dictionary_sha256"].startswith("12940dda") and man["licence"]["decision"] == "allowed"


# ---------------------------------------------------------------- the config rows added 15 Dec (column names checked on the pinned files)
def test_every_set_row_names_an_adapter_a_hub_id_and_files():
    for set_id, (adapter, hub, lang, cols) in cp.SET_ADAPTERS.items():
        assert adapter in cp.ADAPTER_FNS and "/" in hub and lang and cols.get("files"), set_id


def test_hh_transcript_parser_splits_turns_and_refuses_other_shapes():
    assert cp.hh_turns("\n\nHuman: a\n\nAssistant: b") == [U("a"), A("b")]
    assert cp.hh_turns("\n\nHuman: a\n\nAssistant: ")[-1] == A("")
    with pytest.raises(cp.Skip):
        cp.hh_turns("no markers here")
    with pytest.raises(cp.Skip):
        cp.adapt_hh_transcript({"chosen": "\n\nHuman: a\n\nAssistant: x", "rejected": "\n\nHuman: DIFFERENT\n\nAssistant: y"}, {})


def test_nectar_rule_is_best_against_worst_and_skips_degenerate_rows():
    base = {"prompt": "\n\nHuman: q\n\nAssistant: ", "answers": [{"answer": "a", "rank": 2.0}, {"answer": "b", "rank": 1.0}, {"answer": "c", "rank": 5.0}]}
    a = cp.adapt_nectar(base, {})
    assert (a["chosen"], a["rejected"], a["prompt"]) == ("b", "c", [U("q")])
    for bad in ({**base, "answers": [{"answer": "a", "rank": 1.0}]}, {**base, "answers": [{"answer": "a", "rank": 1.0}, {"answer": "b", "rank": 1.0}]},
                {**base, "prompt": "\n\nHuman: q\n\nAssistant: x\n\nHuman: r\n\nAssistant: "}):
        try:
            cp.adapt_nectar(bad, {})
        except cp.Skip:
            continue
        assert bad["prompt"].endswith("Assistant: ")      # the last case is a valid two-turn prompt, not a skip
        assert cp.adapt_nectar(bad, {})["prompt"][-1] == U("r")


def test_helpsteer2_keeps_only_the_train_split_and_signs_the_preference():
    codec = _stub()
    rows = [{"split": "val", "prompt": "q", "response_1": "a", "response_2": "b", "preference_strength": 2},
            {"split": "train", "prompt": "q", "response_1": "a", "response_2": "b", "preference_strength": -2},
            {"split": "train", "prompt": "q", "response_1": "a", "response_2": "b", "preference_strength": 0}]
    recs, man = cp.convert_pairs("rl-nvidia-helpsteer2", rows, codec, effort="4k", max_len=512, revision=REV)
    assert len(recs) == 1 and man["skipped"] == {"not split=train": 1, "tie or identical responses": 1}
    assert cp.adapt_scored_pair(rows[1], cp.SET_ADAPTERS["rl-nvidia-helpsteer2"][3])["chosen"] == "a"      # negative selects response 1


def test_helpsteer3_code_domain_language_is_a_programming_language_not_a_natural_one():
    row = {"domain": "code", "language": "python", "context": [U("q")], "response1": "a", "response2": "b", "overall_preference": 2}
    assert cp.adapt_scored_pair(row, {})["language"] == "und; programming:python"
    assert cp.adapt_scored_pair({**row, "domain": "general", "language": "french"}, {})["language"] == "french"
    recs, _ = cp.convert_pairs("rl-nvidia-helpsteer3", [row], _stub(), effort="4k", max_len=512, revision=REV)
    assert recs[0]["provenance"]["language"] == "und; programming:python"


def test_local_jsonl_gz_is_read(tmp_path):
    import gzip
    f = tmp_path / "r.jsonl.gz"
    with gzip.open(f, "wt", encoding="utf-8") as g:
        g.write(json.dumps({"chosen": "\n\nHuman: a\n\nAssistant: x", "rejected": "\n\nHuman: a\n\nAssistant: y"}) + "\n")
    rows = list(cp.read_rows_any(f))
    recs, man = cp.convert_pairs("rl-safety-hh-rlhf", rows, _stub(), effort="4k", max_len=512, revision=REV)
    assert len(recs) == 1 and man["pairs"] == 1


def test_data_12_review_a_bad_source_row_is_skipped_and_counted_not_fatal(monkeypatch):
    import convert_pref as cp
    set_id = next(iter(cp.SET_ADAPTERS))
    adapter = cp.SET_ADAPTERS[set_id][0]
    for exc in (IndexError("list index out of range"), AttributeError("'str' object has no attribute 'get'"), ValueError("bad"), KeyError("k"), TypeError("t")):
        def boom(row, cols, _e=exc):
            raise _e
        monkeypatch.setitem(cp.ADAPTER_FNS, adapter, boom)
        st = cp.Stats()
        out = list(cp.iter_converted(set_id, [{"x": 1}, {"x": 2}], type("C", (), {"markers": {"<|im_end|>": 1}})(), effort="low", max_len=100, revision="a" * 40, stats=st))
        assert out == [] and st.scanned == 2 and sum(st.skipped.values()) == 2 and all(k.startswith("row shape:") for k in st.skipped)


def test_data_10_review_the_hub_run_identity_names_the_active_files_and_the_row_window():
    import inspect
    import convert_pref as cp
    src = inspect.getsource(cp.main)
    assert '"hf_file": a.hf_file' in src and "by_path.get(p" in src


# ---------------------------------------------------------------- production speed: prompt once, one batch per chunk, streamed output
class _CountingSplicer:
    """Delegates to the real splicer and records the texts convert_pref asks it to encode, by entry point."""

    def __init__(self, inner):
        self.inner, self.markers = inner, inner.markers
        self.encode_texts, self.batch_texts, self.batch_calls = [], [], 0

    def encode(self, text):
        self.encode_texts.append(text)
        return self.inner.encode(text)

    def encode_batch(self, texts):
        texts = list(texts)
        self.batch_calls += 1
        self.batch_texts.extend(texts)
        return self.inner.encode_batch(texts)


def test_the_shared_prompt_is_encoded_once_per_pair():
    codec = _stub()
    counting = _CountingSplicer(codec.splicer)
    codec.splicer = counting
    set_id, row, prompt, chosen, rejected = CASES["uf_multi_turn_prompt"]
    recs, _man = run(codec, set_id, copy.deepcopy(row))
    assert len(recs) == 1
    prompt_text = cp.pa.generation_prompt(render.render, prompt, "4k")
    full_c = render.render(prompt + [A(chosen)], "4k")
    full_r = render.render(prompt + [A(rejected)], "4k")
    # prompt, chosen branch, chosen joint, rejected branch, rejected joint: the prompt text appears exactly once
    assert counting.encode_texts == []
    assert counting.batch_calls == 1
    assert counting.batch_texts == [prompt_text, full_c[len(prompt_text):], full_c, full_r[len(prompt_text):], full_r]
    assert counting.batch_texts.count(prompt_text) == 1


def test_a_limit_reached_inside_a_chunk_stops_exactly_at_the_limit(tmp_path, monkeypatch):
    rows = [{"chosen": [U(f"q{i}"), A(f"good {i}")], "rejected": [U(f"q{i}"), A(f"bad {i}")]} for i in range(6)]
    monkeypatch.setattr(cp, "CHUNK_ROWS", 2)
    recs, man = cp.convert_pairs("rl-ultrafeedback-clean", copy.deepcopy(rows), _stub(), effort="4k", max_len=512, revision=REV, limit=3)
    assert len(recs) == man["pairs"] == 3 and man["rows_scanned"] == 3
    assert [r["pair_id"] for r in recs] == [f"rl-ultrafeedback-clean/{i}" for i in range(3)]
    monkeypatch.setattr(cp, "CHUNK_ROWS", 32)
    recs32, man32 = cp.convert_pairs("rl-ultrafeedback-clean", copy.deepcopy(rows), _stub(), effort="4k", max_len=512, revision=REV, limit=3)
    assert man32["rows_scanned"] == 3 and recs32 == recs
    sha_a = pr.write_records(tmp_path / "a.jsonl", recs)
    sha_b = pr.write_records(tmp_path / "b.jsonl", recs32)
    assert sha_a == sha_b == hashlib.sha256((tmp_path / "a.jsonl").read_bytes()).hexdigest()


def test_convert_pairs_batches_five_texts_per_pair_and_respects_limit(tmp_path, monkeypatch):
    codec = _stub()
    batch_sizes = []
    single_calls = []
    orig_encode_batch = codec.splicer.encode_batch

    def fake_encode(text):
        single_calls.append(text)
        return orig_encode_batch([text])[0]

    def fake_encode_batch(texts):
        batch_sizes.append(len(texts))
        return orig_encode_batch(texts)

    monkeypatch.setattr(codec.splicer, "encode", fake_encode)
    monkeypatch.setattr(codec.splicer, "encode_batch", fake_encode_batch)

    rows = [
        {"chosen": [U(f"Question {i}?"), A(f"Better answer {i}.")],
         "rejected": [U(f"Question {i}?"), A(f"Worse answer {i}.")]}
        for i in range(40)
    ]

    recs, man = cp.convert_pairs("rl-ultrafeedback-clean", rows, codec, effort="4k", max_len=512, revision=REV)
    assert len(recs) == 40 and man["pairs"] == 40
    assert single_calls == []
    assert batch_sizes == [32 * 5, 8 * 5]

    # Check --limit respects chunking boundary accurately even when some rows skip on max_len
    mixed = [
        {"chosen": [U("short"), A("x" * 2000)], "rejected": [U("short"), A("y")]},  # skips over max_len=256
        *rows[:5],
    ]
    recs_lim, man_lim = cp.convert_pairs("rl-ultrafeedback-clean", mixed, codec, effort="4k", max_len=256, revision=REV, limit=3)
    assert len(recs_lim) == 3 and man_lim["pairs"] == 3
    assert man_lim["skipped"].get("over --max-len 256") == 1


def test_encoder_error_on_one_row_skips_only_that_row_and_keeps_resuming(tmp_path, monkeypatch):
    codec = _stub()
    orig_encode_batch = codec.splicer.encode_batch

    def strict_utf8_encode_batch(texts):
        for t in texts:
            t.encode("utf-8")  # raises UnicodeEncodeError (a ValueError) on lone surrogates
        return orig_encode_batch(texts)

    monkeypatch.setattr(codec.splicer, "encode_batch", strict_utf8_encode_batch)
    monkeypatch.setattr(cp, "CHUNK_ROWS", 4)

    rows = [
        {"chosen": [U(f"Question {i}?"), A(f"Better answer {i}.")],
         "rejected": [U(f"Question {i}?"), A(f"Worse answer {i}.")]}
        for i in range(10)
    ]
    rows[5]["chosen"][1]["content"] = "bad surrogate \ud800 here"

    recs, man = cp.convert_pairs("rl-ultrafeedback-clean", copy.deepcopy(rows), codec, effort="4k", max_len=512, revision=REV)
    assert len(recs) == 9 and man["pairs"] == 9 and man["rows_scanned"] == 10
    assert [r["pair_id"] for r in recs] == [f"rl-ultrafeedback-clean/{i}" for i in range(10) if i != 5]
    skip_keys = [k for k in man["skipped"] if k.startswith("row shape: UnicodeEncodeError")]
    assert len(skip_keys) == 1 and man["skipped"][skip_keys[0]] == 1

    # Sharded route with a mid-chunk crash and resume must skip the same row and match clean bytes
    clean_dir = tmp_path / "clean"
    m_clean = cp.convert_to_shards("rl-ultrafeedback-clean", lambda: iter(copy.deepcopy(rows)), codec, clean_dir,
                                   effort="4k", max_len=512, revision=REV, max_pairs=3)
    assert m_clean["pairs"] == 9 and m_clean["rows_scanned"] == 10
    assert m_clean["skipped"] == man["skipped"]

    resumed_dir = tmp_path / "resumed"
    class _Crash(RuntimeError):
        pass

    def crashing_rows():
        for idx, r in enumerate(copy.deepcopy(rows)):
            if idx == 6:
                raise _Crash("stop inside chunk containing bad row")
            yield r

    with pytest.raises(_Crash):
        cp.convert_to_shards("rl-ultrafeedback-clean", crashing_rows, codec, resumed_dir,
                             effort="4k", max_len=512, revision=REV, max_pairs=3)
    m_resumed = cp.convert_to_shards("rl-ultrafeedback-clean", lambda: iter(copy.deepcopy(rows)), codec, resumed_dir,
                                     effort="4k", max_len=512, revision=REV, max_pairs=3)
    assert m_resumed == m_clean
    for s in m_clean["shards"]:
        assert (resumed_dir / s["name"]).read_bytes() == (clean_dir / s["name"]).read_bytes()
