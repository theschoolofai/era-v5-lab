"""Tests of supertok_serve.ServeWorker, of tokenize_stage.UnitTokenizer and the pinned plain byte table running on it, and of Team 3's
CmdEncoder on the same worker. No real encoder is needed: a stand-in program speaks the `supertok_enc serve` protocol (one byte is one id; the
ids 0..255 are the bytes, 256 is the EOS). Each test names the failure it would catch.

    python -m pytest teams/01-data-a/pipeline/tests/test_supertok_serve.py
"""
import hashlib
import json
import os
import struct
import sys
import textwrap
import unicodedata
from pathlib import Path

import numpy as np
import pytest

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE))
import supertok_serve as ss  # noqa: E402
import tokenize_stage as ts  # noqa: E402

EOS, VOCAB = 256, 257

STAND_IN = '''
import json, os, struct, sys
args = sys.argv[1:]
eos = int(args[0]); check = "check" in args[1:]; field = "text"
mode = os.environ.get("STUB_MODE", "")
def reply(docs):
    out = []
    for text in docs:
        raw = text.encode("utf-8")
        import unicodedata
        nfc = unicodedata.normalize("NFC", text).encode("utf-8")
        ids = list(nfc) + ([eos] if eos >= 0 else [])
        flag = 0 if mode == "flag0" else 1
        if mode == "wrong_bytes" and text.startswith("x"):
            ids = [(ids[0] + 1) % 256] + ids[1:]
        n_nfc = len(nfc) + (1 if mode == "wrong_count" else 0)
        if mode == "big_id":
            ids = [VOCAB + 5]
        out.append((ids, n_nfc, len(raw), flag))
    magic = 0x53544B32 if check else 0x53544B31
    if mode == "bad_magic":
        magic = 0x12345678
    buf = struct.pack("<II", magic, len(out) + (1 if mode == "bad_count" else 0))
    for ids, n_nfc, n_raw, flag in out:
        buf += struct.pack("<IQQ", len(ids), n_nfc, n_raw) + (struct.pack("<I", flag) if check else b"")
    buf += b"".join(struct.pack("<%dI" % len(ids), *ids) for ids, *_ in out)
    if mode == "cut":
        buf = buf[:-3]
    sys.stdout.buffer.write(buf); sys.stdout.buffer.flush()
    if mode in ("cut", "die"):
        os._exit(7)
VOCAB = __VOCAB__
batch = []
for line in sys.stdin.buffer:
    line = line.strip()
    if not line:
        reply(batch); batch = []
        continue
    row = json.loads(line)
    batch.append(row.get(field, row.get("text", row.get("body", ""))))
if mode == "hang":
    import time; time.sleep(30)
'''.replace("__VOCAB__", str(VOCAB))


@pytest.fixture()
def stub(tmp_path):
    prog = tmp_path / "fake_serve.py"
    prog.write_text(STAND_IN)
    return prog


def args_for(stub, eos=EOS, *extra):
    return [sys.executable, str(stub), str(eos), *extra]


def worker(stub, tmp_path, eos=EOS, check=False, mode="", log=True):
    env = dict(os.environ, STUB_MODE=mode)
    old = os.environ.get("STUB_MODE")
    os.environ["STUB_MODE"] = mode
    try:
        return ss.ServeWorker(args_for(stub, eos, *(["check"] if check else [])), stderr=open(tmp_path / "err.log", "wb") if log else None,
                              check=check)
    finally:
        if old is None:
            os.environ.pop("STUB_MODE", None)
        else:
            os.environ["STUB_MODE"] = old


# ---- ServeWorker ---------------------------------------------------------------------------------------------------------------
def test_a_batch_comes_back_in_order_with_ids_counts_and_the_eos(stub, tmp_path):
    texts = ["ab", "", "café नमस्ते", "x" * 1000]
    with worker(stub, tmp_path) as w:
        got = w.request(texts, with_id=True, vocab_size=VOCAB)
        again = w.request(texts[:1])            # the same worker takes a second batch
    assert [r.ids.tolist() for r in got] == [list(unicodedata.normalize("NFC", t).encode()) + [EOS] for t in texts]
    assert [r.n_bytes_raw for r in got] == [len(t.encode()) for t in texts]
    assert [r.n_bytes_nfc for r in got] == [len(unicodedata.normalize("NFC", t).encode()) for t in texts]
    assert all(r.round_trip is None for r in got) and all(r.ids.dtype == np.uint32 for r in got)
    assert again[0].ids.tolist() == [97, 98, EOS]


def test_eos_minus_one_gives_ids_without_the_eos_and_check_adds_the_flag(stub, tmp_path):
    with worker(stub, tmp_path, eos=-1, check=True) as w:
        [r] = w.request(["ab"])
    assert r.ids.tolist() == [97, 98] and r.round_trip is True


def test_a_reply_of_the_wrong_kind_is_named(stub, tmp_path):
    for mode, text in (("bad_magic", "magic"), ("bad_count", "docs")):
        with worker(stub, tmp_path, mode=mode) as w, pytest.raises(ss.ServeError, match=text):
            w.request(["ab"])
    with worker(stub, tmp_path, check=True) as w:  # a worker told to check must answer with the flag: a plain reply is refused
        w.check = False                              # (the caller's view: it expects plain replies, the worker sends flags)
        with pytest.raises(ss.ServeError, match="magic"):
            w.request(["ab"])


def test_an_id_outside_the_vocabulary_stops_the_batch(stub, tmp_path):
    with worker(stub, tmp_path, mode="big_id") as w, pytest.raises(ss.ServeError, match="outside the vocabulary"):
        w.request(["ab"], vocab_size=VOCAB)


def test_a_worker_that_dies_in_a_batch_is_named_with_its_exit_status_and_log(stub, tmp_path):
    with worker(stub, tmp_path, mode="cut") as w:
        with pytest.raises(ss.ServeError, match=r"exit 7\) in the middle of a batch; its stderr is in .*err\.log"):
            w.request(["ab", "cd"])
    w = worker(stub, tmp_path)
    w.p.kill()
    w.p.wait()
    with pytest.raises(ss.ServeError, match="is gone"):
        w.request(["ab"])


def test_close_kills_a_worker_that_does_not_stop(stub, tmp_path):
    w = worker(stub, tmp_path, mode="hang")
    w.close(timeout=0.5)
    assert w.p.poll() is not None                     # killed, not left running


# ---- the plain byte table, pinned ----------------------------------------------------------------------------------------------
def make_dictionary(root, rows=None):
    """A stand-in package: MANIFEST.json (with its digest), tokenizer_p1536.json (not read by these tests), tables/, golden/."""
    root.mkdir()
    (root / "tables").mkdir()
    (root / "tokenizer_p1536.json").write_text("{}")
    manifest = {"dictionary_version": "stand-in", "vocab_size": VOCAB, "eos_token_id": EOS, "files": {}}
    manifest["dictionary_sha256"] = ts.manifest_digest(manifest)
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    return manifest["dictionary_sha256"]


def make_byte_table(folder, rows=None, flip=None):
    """rows: id -> bytes. Default: ids 0..255 are the single bytes, 256 (the EOS) is <|endoftext|>."""
    rows = rows or [bytes([i]) for i in range(256)] + [b"<|endoftext|>"]
    folder.mkdir(exist_ok=True)
    lengths = np.array([len(r) for r in rows], np.uint8)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype("<u4")
    data = b"".join(rows)
    (folder / "byte_table_lengths.u8").write_bytes(lengths.tobytes())
    (folder / "byte_table_bytes.bin").write_bytes(data)
    (folder / "byte_table_offsets.u32").write_bytes(offsets.tobytes())
    names = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")
    (folder / "byte_table.sha256").write_text(f"rows {len(rows)}\n" + "".join(f"{ts.sha256_file(folder / n)}  {n}\n" for n in names))
    return ts.sha256_file(folder / "byte_table.sha256")


def test_the_byte_table_must_match_its_pin_its_own_list_and_the_vocabulary(tmp_path):
    make_dictionary(tmp_path / "d")
    pin = make_byte_table(tmp_path / "bt")
    d = ts.Dictionary(tmp_path / "d", byte_table_dir=tmp_path / "bt", byte_table_sha256=pin)
    assert len(d.rows) == VOCAB and d.rows[97] == b"a"
    with pytest.raises(ts.DictionaryError, match="is not the pin"):                      # a table with a matching list of its own is not enough
        ts.Dictionary(tmp_path / "d", byte_table_dir=tmp_path / "bt", byte_table_sha256="0" * 64).rows
    with pytest.raises(ts.DictionaryError, match="together"):                            # a table without a pin, a pin without a table
        ts.Dictionary(tmp_path / "d", byte_table_dir=tmp_path / "bt")
    with pytest.raises(ts.DictionaryError, match="together"):
        ts.Dictionary(tmp_path / "d", byte_table_sha256=pin)
    (tmp_path / "bt" / "byte_table_bytes.bin").write_bytes(b"x" * 300)                    # a changed data file: the list catches it
    with pytest.raises(ts.DictionaryError, match="differs from byte_table.sha256"):
        ts.Dictionary(tmp_path / "d", byte_table_dir=tmp_path / "bt", byte_table_sha256=pin).rows
    short = make_byte_table(tmp_path / "bt2", rows=[bytes([i]) for i in range(256)])      # 256 rows, the vocabulary has 257
    with pytest.raises(ts.DictionaryError, match="256 rows, vocab_size is 257"):
        ts.Dictionary(tmp_path / "d", byte_table_dir=tmp_path / "bt2", byte_table_sha256=short).rows


# ---- UnitTokenizer on the shared worker; the three-way check -------------------------------------------------------------------
@pytest.fixture()
def run_tk(stub, tmp_path, monkeypatch):
    """A UnitTokenizer whose process is the stand-in: binary is a one-line wrapper script that skips the first four serve arguments."""
    make_dictionary(tmp_path / "d")
    pin = make_byte_table(tmp_path / "bt")
    wrapper = tmp_path / "supertok_enc"
    wrapper.write_text(f"#!/bin/sh\nshift 5\nexec {sys.executable} {stub} \"$@\"\n")   # serve unit TOKENIZER TABLES THREADS, then EOS [text check]
    wrapper.chmod(0o755)
    ts._NORM.clear()
    monkeypatch.setattr(ts, "normalize_p1536", lambda d, text: unicodedata.normalize("NFC", text))

    def make(mode="", rt_check=False, table=True, **kw):
        monkeypatch.setenv("STUB_MODE", mode)
        d = ts.Dictionary(tmp_path / "d", byte_table_dir=tmp_path / "bt" if table else None, byte_table_sha256=pin if table else None)
        return ts.UnitTokenizer(d, threads=1, binary=wrapper, log_path=str(tmp_path / "enc.log"), selfcheck=False, rt_check=rt_check, **kw)
    return make


def test_unit_tokenizer_runs_on_the_shared_worker_and_cuts_batches_by_size(run_tk):
    texts = ["ab", "cdé", "efg"]
    with run_tk(max_batch_bytes=4) as tk:                       # 4 bytes: every document goes in a batch of its own or with one other
        docs = tk.encode_batch(texts)
        assert isinstance(tk.worker, ss.ServeWorker) and tk.p is tk.worker.p
    assert [d.ids.tolist() for d in docs] == [list(t.encode()) + [EOS] for t in texts]
    assert all(d.rt_ok is None for d in docs)


def test_the_three_sources_agree_on_a_good_document(run_tk):
    for rt in (False, True):
        with run_tk(rt_check=rt) as tk:
            text = "café"
            [doc] = tk.encode_batch([text])
            assert tk.problems(doc.ids[:-1], text, doc) == []


def test_each_source_alone_is_enough_to_refuse_a_document(run_tk):
    """Deliberate breakages of the stand-in encoder: wrong ids for the right count (the table's bytes differ), a wrong byte count with the right
    ids, and a flag of 0 with everything else right."""
    text = "xyz"
    with run_tk(mode="wrong_bytes") as tk:
        [doc] = tk.encode_batch([text])
        assert tk.problems(doc.ids[:-1], text, doc) == ["bytes"]
    with run_tk(mode="wrong_count") as tk:
        [doc] = tk.encode_batch([text])
        assert tk.problems(doc.ids[:-1], text, doc) == ["count"]
    with run_tk(mode="flag0", rt_check=True) as tk:
        [doc] = tk.encode_batch([text])
        assert tk.problems(doc.ids[:-1], text, doc) == ["flag"]
    with run_tk(mode="flag0", rt_check=False) as tk:               # no check requested: the flag is not read
        [doc] = tk.encode_batch([text])
        assert tk.problems(doc.ids[:-1], text, doc) == []


def test_problems_needs_the_plain_byte_table(run_tk):
    with run_tk(table=False) as tk:
        [doc] = tk.encode_batch(["ab"])
        with pytest.raises(ts.DictionaryError, match="plain byte table"):
            tk.problems(doc.ids[:-1], "ab", doc)


def test_a_dying_encoder_is_a_runtime_error_naming_its_log(run_tk, tmp_path):
    with run_tk(mode="cut") as tk, pytest.raises(RuntimeError, match=r"in the middle of a batch; its stderr is in .*enc\.log"):
        tk.encode_batch(["ab"])
