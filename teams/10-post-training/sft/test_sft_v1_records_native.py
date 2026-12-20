"""sft_v1_records.py on the native route (AUDIT-V2 residual of PT-001): the route is resolved once per command and never falls back;
the convert command is native or legacy, never mixed; the native row checker holds the rules of the legacy one on valid sft-record-v1
records. The stub codec stands in for the encoder; the real-encoder run is test_real_encoder_run (V5_DICT_DIR, V5_ENCODER)."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "chat-format"))
import convert as g10  # noqa: E402
g10.REVISIONS.update({g10.licence_row(s)["source"]: "1" * 40 for s in g10.ADAPTERS})
import native_route as nr  # noqa: E402
import sft_v1_records as rec  # noqa: E402
from ocr2_fixtures import tiny_native_block  # noqa: E402
from splice_encode import LIVE_MARKERS  # noqa: E402

MK = {m: 1000 + i for i, m in enumerate(LIVE_MARKERS)}
SET = "sft-code-commitpackft"
TOOL_MSGS = [{"role": "user", "content": "weather in Pune?"},
             {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Pune"}}}]},
             {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
             {"role": "assistant", "content": "It is sunny."}]


def stub_codec():
    def enc(texts):
        return [np.array([ord(c) for c in t], dtype=np.uint32) for t in texts]       # ASCII texts only: invertible
    return g10._native().NativeCodec.from_encoder(enc, MK, provenance={"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64},
                                                  vocab_size=2048, decode_rows=lambda ids: bytes(int(i) for i in ids))


def args(**kw):
    base = dict(tokenizer=None, tokenizer_label="p1536", allow_other_tokenizer=True, dictionary_dir=None, encoder=None,
                expect_dictionary_sha=None, expect_encoder_sha=None)
    base.update(kw)
    return argparse.Namespace(**base)


def native_args(tmp_path, **kw):
    b = tiny_native_block(tmp_path)
    return args(dictionary_dir=b["dictionary_dir"], encoder=b["encoder"], expect_dictionary_sha=b["dictionary_sha256"],
                expect_encoder_sha=b["encoder_sha256"], **kw), b


def test_a_command_has_exactly_one_route_and_nothing_falls_back(tmp_path):
    a, b = native_args(tmp_path)
    assert rec.resolve_route(a).kind == "native"
    with pytest.raises(SystemExit, match="not both"):
        rec.resolve_route(args(tokenizer="t.json", dictionary_dir="d", encoder="e", expect_dictionary_sha="a" * 64, expect_encoder_sha="b" * 64))
    with pytest.raises(SystemExit, match="give a route"):
        rec.resolve_route(args())
    with pytest.raises(SystemExit, match="--encoder.*--expect-dictionary-sha|--expect-dictionary-sha.*--encoder"):
        rec.resolve_route(args(dictionary_dir="d", expect_encoder_sha="b" * 64))
    Path(b["encoder"]).unlink()
    with pytest.raises(SystemExit, match="encoder .* not found"):
        rec.resolve_route(a)


def test_a_changed_encoder_or_table_is_refused(tmp_path):
    a, b = native_args(tmp_path)
    Path(b["encoder"]).write_bytes(b"other")
    with pytest.raises(SystemExit, match="not the pinned encoder"):
        rec.resolve_route(a)
    a, b = native_args(tmp_path / "t")
    (Path(b["dictionary_dir"]) / "tables" / "inv.u32").write_bytes(b"\x02\x00\x00\x00" * 16)
    with pytest.raises(SystemExit, match="not the pinned dictionary"):
        rec.resolve_route(a)


def test_the_convert_command_is_native_or_legacy_never_mixed_and_always_declares_the_length_gate(tmp_path, monkeypatch):
    a, b = native_args(tmp_path)
    seen = []
    monkeypatch.setattr(rec.subprocess, "run", lambda cmd, **kw: seen.append([str(x) for x in cmd]) or (_ for _ in ()).throw(SystemExit("stop")))
    a.set, a.rows, a.revisions_json, a.file_spec, a.max_hub_gb = SET, 5, None, None, 1.0
    a.route = rec.resolve_route(a)
    with pytest.raises(SystemExit, match="stop"):
        rec.run_convert(a, tmp_path / "o.jsonl", tmp_path / "p.json")
    cmd = seen[-1]
    assert "--dictionary-dir" in cmd and "--encoder" in cmd and "--expect-dictionary-sha" in cmd and "--tokenizer" not in cmd
    assert "--no-length-gate" in cmd                        # without it convert.py refuses: a profile length or its opt-out is required
    (tmp_path / "t.json").write_text("{}")
    legacy = args(tokenizer=str(tmp_path / "t.json"), set=SET, rows=5, revisions_json=None, file_spec=None, max_hub_gb=1.0)
    legacy.route = rec.LegacyRoute(legacy)
    with pytest.raises(SystemExit, match="stop"):
        rec.run_convert(legacy, tmp_path / "o.jsonl", tmp_path / "p.json")
    cmd = seen[-1]
    assert "--tokenizer" in cmd and "--dictionary-dir" not in cmd and "--no-length-gate" in cmd


def write_part(path, msgs_rows, codec, monkeypatch=None):
    rows = [{"commit": f"c{i}", "instruction": f"Write add{i}.", "response": f"def add{i}(a, b):\n    return a + b\n"} for i in range(msgs_rows)]
    lines, _ = g10.convert(SET, rows, None, None, codec=codec, max_len=400, no_heldout_registry=True)
    Path(path).write_text("".join(lines), encoding="utf-8")
    return [json.loads(x) for x in lines]


def check(path, codec):
    block = {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}
    return rec.merge_parts([rec.check_part_native(Path(path), codec, block)])


def test_native_check_passes_valid_records_and_counts_what_the_legacy_check_counts(tmp_path):
    codec = stub_codec()
    rows = write_part(tmp_path / "p.jsonl", 6, codec)
    res = check(tmp_path / "p.jsonl", codec)
    assert res["checks_ok"] and res["rows"] == 6 and res["tokens"] == sum(len(r["input_ids"]) for r in rows)
    assert res["shifted_supervised_targets"] == sum(sum(r["loss_mask"][1:]) for r in rows)
    gz = tmp_path / "p.jsonl.gz"
    gz.write_bytes(gzip.compress((tmp_path / "p.jsonl").read_bytes()))
    assert check(gz, codec)["tokens"] == res["tokens"]                    # a gz part checks like the plain file


@pytest.mark.parametrize("name,edit,fail", [
    ("swapped valid id", lambda r: r["input_ids"].__setitem__(12, 17 if r["input_ids"][12] != 17 else 18), "invalid_record"),
    ("record without schema", lambda r: r.pop("schema"), "not_a_native_record"),
    ("trained eos", lambda r: r["loss_mask"].__setitem__(-1, 1), "invalid_record"),
    ("duplicate id", None, "duplicate_id"),
])
def test_native_check_catches_each_tamper(tmp_path, name, edit, fail):
    codec = stub_codec()
    rows = write_part(tmp_path / "p.jsonl", 2, codec)
    if edit is None:
        rows[1]["id"] = rows[0]["id"]
    else:
        edit(rows[0])
    (tmp_path / "p.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    res = check(tmp_path / "p.jsonl", codec)
    assert not res["checks_ok"] and fail in res["checks_failed"]


def test_native_check_reads_tool_blocks_from_segment_edges(tmp_path, monkeypatch):
    codec = stub_codec()
    adapter, *tail = g10.ADAPTERS[SET]
    monkeypatch.setitem(g10.ADAPTERS, SET, (lambda row: [dict(m) for m in TOOL_MSGS], *tail))
    rows = write_part(tmp_path / "p.jsonl", 1, codec)
    res = check(tmp_path / "p.jsonl", codec)
    assert res["checks_ok"], res["checks_failed"]
    assert res["info"] == {} and res["checks_failed"] == {}
    # the tool result is context: a record that trains inside it is not a valid record at all (validate_record), so it fails the check
    r = rows[0]
    turn = next(t for t in r["turns"] if t["role"] == "tool")
    r["loss_mask"][turn["body"] + 1] = 1
    (tmp_path / "q.jsonl").write_text(json.dumps(r) + "\n", encoding="utf-8")
    bad = check(tmp_path / "q.jsonl", codec)
    assert not bad["checks_ok"] and "invalid_record" in bad["checks_failed"]


def test_finalize_and_check_parts_stay_legacy_and_say_so():
    ap_help = Path(rec.__file__).read_text(encoding="utf-8")
    assert "LEGACY route only: check the finished parts" in ap_help and "LEGACY route only: finish a conversion" in ap_help


def test_real_encoder_run(tmp_path, monkeypatch):
    d, enc = os.environ.get("V5_DICT_DIR"), os.environ.get("V5_ENCODER")
    if not d or not enc or not os.path.exists(enc):
        pytest.skip("real encoder/dictionary not available (set V5_DICT_DIR and V5_ENCODER)")
    import subprocess
    root = tmp_path / "hub" / "databricks" / "databricks-dolly-15k"
    root.mkdir(parents=True)
    (root / "databricks-dolly-15k.jsonl").write_text("".join(json.dumps(
        {"instruction": f"Name a city number {i}.", "context": "", "response": f"City {i} is नमस्ते nagar.", "category": "open_qa"}) + "\n" for i in range(30)),
        encoding="utf-8")
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"datasets": {"databricks/databricks-dolly-15k": {"sha": "1" * 40}}}))
    manifest = json.loads((Path(d) / "MANIFEST.json").read_text())
    pin = ["--dictionary-dir", d, "--encoder", enc, "--expect-dictionary-sha", manifest["dictionary_sha256"],
           "--expect-encoder-sha", hashlib.sha256(Path(enc).read_bytes()).hexdigest()]
    env = dict(os.environ, G10_LOCAL_ROOT=str(tmp_path / "hub"), PYTHONPATH=os.pathsep.join([os.environ.get("PYTHONPATH", ""), str(HERE.parents[1] / "01-data-a" / "pipeline")]))
    run = lambda *cmd: subprocess.run([sys.executable, str(HERE / "sft_v1_records.py"), *cmd], env=env, capture_output=True, text=True)
    out = run("run", "--set", "sft-dolly-15k", "--rows", "20", *pin, "--revisions-json", str(pins), "--out-dir", str(tmp_path / "o"), "--record-dir", str(tmp_path / "r"))
    assert out.returncode == 0, out.stderr[-600:] + out.stdout[-600:]
    record = json.loads((tmp_path / "r" / "sft-dolly-15k.record.json").read_text())
    assert record["route"] == "native" and record["dictionary_sha256"] == manifest["dictionary_sha256"]
    assert record["checks"]["checks_ok"] and record["deterministic_rerun"] and record["rows_out"] == 20
    jsonl = tmp_path / "o" / "sft-dolly-15k.first20.jsonl"
    nc = nr.native_codec_module()
    for line in jsonl.read_text().splitlines():
        nc.validate_record(json.loads(line), expect_codec={"dictionary_sha256": manifest["dictionary_sha256"]})
    full = run("full", "--set", "sft-dolly-15k", *pin, "--revisions-json", str(pins), "--out-dir", str(tmp_path / "f"), "--record-dir", str(tmp_path / "r"),
               "--rerun-rows", "10", "--budget-gb", "1", "--global-budget-gb", "2", "--max-hub-gb", "1")
    assert full.returncode == 0, full.stderr[-600:] + full.stdout[-600:]
    frec = json.loads((tmp_path / "r" / "sft-dolly-15k.full.record.json").read_text())
    assert frec["route"] == "native" and frec["checks"]["checks_ok"] and frec["deterministic_rerun"] is True
    chk = run("check", "--jsonl", str(jsonl), *pin)
    assert chk.returncode == 0, chk.stderr[-400:]


def test_the_joiner_counter_sees_a_dropped_zwnj_as_well_as_a_dropped_zwj():
    """Lab rule 2 names both joiners; the real Replace test below folds only ZWJ, so ZWNJ is pinned here (Team 10 review of #2221)."""
    assert rec._joiners_dropped("a\u200cb", "ab") and rec._joiners_dropped("a\u200db", "ab")
    assert rec._joiners_dropped("a\u200c\u200cb", "a\u200cb")                     # one of two dropped still counts
    assert not rec._joiners_dropped("a\u200cb", "a\u200cb") and not rec._joiners_dropped("ab", "ab")


def test_a_real_replace_rule_is_info_and_a_dropped_joiner_is_counted_apart(tmp_path, monkeypatch):
    """Review of #2142: the native check compares the decode with the dictionary's own normaliser. Here the normaliser is the real p1536
    one (Team 3's release tokenizer.json: NFC plus Replace rules, e.g. Malayalam na + virama + ZWJ -> chillu nn). The stub encoder applies
    it before encoding, as the real encoder does, so the ids decode to the folded text: that row is info, not a failure, and the folded
    ZWJ shows in its own counter. A decode that no normaliser explains still fails."""
    from tokenizers import Tokenizer
    real = HERE.parents[1] / "03-tokenizer" / "release" / "tokenizer.json"
    norm = Tokenizer.from_file(str(real)).normalizer
    if not hasattr(norm, "normalize_str"):
        pytest.skip("this tokenizers release has no normalize_str (tokenizers>=1.0)")
    zwj_word = "അവന്\u200d"                       # avan written with na + virama + ZWJ
    assert norm.normalize_str(zwj_word) == "അവൻ"         # the Replace rule folds it to the atomic chillu
    chars: dict[str, int] = {}
    inv: dict[int, str] = {}

    def enc(texts):
        out = []
        for t in texts:
            ids = []
            for c in norm.normalize_str(t):
                if c not in chars:
                    chars[c] = len(chars) + 1
                    inv[chars[c]] = c
                ids.append(chars[c])
            out.append(np.array(ids, dtype=np.uint32))
        return out
    codec = g10._native().NativeCodec.from_encoder(enc, MK, provenance={"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64},
                                                   vocab_size=2048, decode_rows=lambda ids: "".join(inv[int(i)] for i in ids).encode("utf-8"))
    d = tmp_path / "dict"
    d.mkdir()
    (d / "tokenizer_p1536.json").write_bytes(real.read_bytes())
    block = {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64, "dictionary_dir": str(d)}
    adapter, *tail = g10.ADAPTERS[SET]
    monkeypatch.setitem(g10.ADAPTERS, SET, (lambda row: [{"role": "user", "content": "Say it."},
                                                         {"role": "assistant", "content": f"{zwj_word} {row['commit']}"}], *tail))
    write_part(tmp_path / "p.jsonl", 2, codec)
    rows = [json.loads(x) for x in (tmp_path / "p.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("\u200d" in r["text"] for r in rows)                      # rule 2: the record text keeps its ZWJ
    res = rec.merge_parts([rec.check_part_native(tmp_path / "p.jsonl", codec, block)])
    assert res["checks_ok"], res["checks_failed"]
    assert res["info"] == {"decode_equals_normalised_text_only": 2, rec.JOINER_DROP_INFO: 2}
    # a row whose ids decode to text the normaliser does not produce is still a failure
    chars["ൻ"], inv[chars["ൻ"]] = chars["ൻ"], "ൺ"
    bad = rec.merge_parts([rec.check_part_native(tmp_path / "p.jsonl", codec, block)])
    assert not bad["checks_ok"] and "decode_differs_from_text" in bad["checks_failed"]


# ---- POST-003: a source target mask that trains only some assistant turns is valid; the checker follows the turn table ----
SELECTIVE = [{"role": "user", "content": "weather in Pune?"},
             {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Pune"}}}], "train": False},
             {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
             {"role": "assistant", "content": "It is sunny.", "train": True}]


def _selective(tmp_path, monkeypatch, messages):
    codec = stub_codec()
    adapter, *tail = g10.ADAPTERS[SET]
    monkeypatch.setitem(g10.ADAPTERS, SET, (lambda row: [dict(m) for m in messages], *tail))
    return codec, write_part(tmp_path / "p.jsonl", 1, codec)


def test_a_mask_that_trains_only_the_last_assistant_turn_passes_the_full_check(tmp_path, monkeypatch):
    codec, rows = _selective(tmp_path, monkeypatch, SELECTIVE)
    assert len(rows[0]["train_spans"]) == 1 and [t["train"] for t in rows[0]["turns"] if t["role"] == "assistant"] == [False, True]
    res = check(tmp_path / "p.jsonl", codec)
    assert res["checks_ok"], res["checks_failed"]     # the review: this valid record was rejected as spans_not_one_per_assistant_turn


def test_the_all_assistant_target_record_still_passes(tmp_path, monkeypatch):
    msgs = [dict(m, train=True) if m["role"] == "assistant" else m for m in SELECTIVE]
    codec, rows = _selective(tmp_path, monkeypatch, msgs)
    assert len(rows[0]["train_spans"]) == 2
    assert check(tmp_path / "p.jsonl", codec)["checks_ok"]


def test_a_nonzero_loss_token_in_an_untrained_assistant_turn_fails(tmp_path, monkeypatch):
    codec, rows = _selective(tmp_path, monkeypatch, SELECTIVE)
    r = rows[0]
    first = next(t for t in r["turns"] if t["role"] == "assistant")      # the context-only turn (its tool call)
    assert first["train"] is False
    r["loss_mask"][first["body"] + 1] = 1
    (tmp_path / "q.jsonl").write_text(json.dumps(r) + "\n", encoding="utf-8")
    bad = check(tmp_path / "q.jsonl", codec)
    assert not bad["checks_ok"] and "invalid_record" in bad["checks_failed"]


def test_spans_that_are_not_the_trained_turns_fail(tmp_path, monkeypatch):
    codec, rows = _selective(tmp_path, monkeypatch, SELECTIVE)
    r = rows[0]
    every = rec._assistant_spans(r["text"])
    r["train_spans"] = [list(every[0])]                                    # trains the context-only turn instead of the source-trained one
    (tmp_path / "q.jsonl").write_text(json.dumps(r) + "\n", encoding="utf-8")
    bad = check(tmp_path / "q.jsonl", codec)
    assert not bad["checks_ok"]


def test_a_context_only_tool_call_is_not_counted_as_untrained_target(tmp_path, monkeypatch):
    codec, rows = _selective(tmp_path, monkeypatch, SELECTIVE)
    res = check(tmp_path / "p.jsonl", codec)
    assert res["checks_ok"] and res["info"] == {} and res["checks_failed"] == {}
