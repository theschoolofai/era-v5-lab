"""Tests for audit/post_training_role.py and the --role flag of audit/check_shard.py and audit/check_dictionary_shard.py (#2088).

The shards are made here, from the layout of teams/10-post-training/docs/post_training_shard_spec_v1.md, not by Team 10's
writer: the auditor must hold a shard to the spec and not to the code that wrote it, and these tests must run on a checkout
that has no writer. Token ids only, no text. The tokenizer is G3's frozen p1536 (skipped if it is not in the checkout).

    python -m pytest teams/01-data-a/tests/audit/test_post_training_role.py -q
"""
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

TEAM = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ptr = _load("post_training_role", TEAM / "audit" / "post_training_role.py")
cs = _load("check_shard", TEAM / "audit" / "check_shard.py")
cds = _load("check_dictionary_shard", TEAM / "audit" / "check_dictionary_shard.py")
fx = _load("_check_shard_fixtures", Path(__file__).with_name("test_check_shard.py"))  # a pretraining shard for the refusal tests
dfx = _load("_check_dictionary_fixtures", Path(__file__).with_name("test_check_dictionary_shard.py"))  # write_dictionary

P1536 = TEAM.parent / "03-tokenizer" / "release" / "tokenizer.json"
pytestmark = pytest.mark.skipif(not P1536.is_file() or cs.sha(P1536) != cs.P1536_SHA256,
                                reason="G3's frozen p1536 tokenizer.json is not in this checkout")
_added = {t["content"]: t["id"] for t in json.loads(P1536.read_text(encoding="utf-8"))["added_tokens"]} if P1536.is_file() else {}
EOS, VOCAB = cs.EOS_ID, cs.VOCAB
S, E = _added.get("<|im_start|>"), _added.get("<|im_end|>")
THINK, TOOL = _added.get("<|think|>"), _added.get("<|tool_call|>")
BEGIN = _added.get("<|begin_of_text|>")  # a special id (130725) that is not a chat marker: never allowed inside a document
ALLOWED = sorted({_added[m] for m in ptr.CHAT_MARKERS} | {EOS}) if _added else []
SID = "sft-train-000000"
# Two documents: a chat turn each. mask: 1 = trained. The first token of a document is never trained (nothing precedes it).
SFT = [([S, 11, 12, E, 13, 14, E, EOS], [0, 0, 0, 0, 1, 1, 1, 1]), ([S, 21, E, 22, THINK, 23, E, EOS], [0, 0, 0, 1, 1, 1, 1, 1])]
PROMPTS = [([S, 11, 12, E, EOS], [0] * 5), ([S, 21, 22, E, EOS], [0] * 5)]
ODD = SFT + [([S, 11, E, 13, EOS], [0, 0, 0, 1, 1])]  # 21 tokens: the last mask byte has 3 bits in use and 5 of padding
DPO = [([S, 11, E, 13, 14, E, EOS], [0, 0, 0, 1, 1, 1, 1]), ([S, 11, E, 15, E, EOS], [0, 0, 0, 1, 1, 1])]


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def write_post_shard(d, docs=SFT, role="sft", sid=SID, pin=cs.P1536_SHA256, tok_sha=cs.P1536_SHA256, dict_sha=None, vocab=VOCAB,
                     split="train", allowed=None, n_trained=None, mask_magic=ptr.MASK_MAGIC, mask_count=None, mask_bound=None,
                     pad_bit=False, doc_role=None, **manifest):
    """A post-training shard as the spec lays it out: Team 1's .bin (header pin in slots 3-10), .idx.npy and .docs.parquet, plus
    the .mask (1,024-byte header whose slots 3-10 are the sha256 of the .bin's tokens, then one bit per token, token i at bit
    i % 8 of byte i // 8), and a manifest that names every file's hash. Keywords break exactly one thing; `manifest` overrides fields."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    ids = [x for doc, _ in docs for x in doc]
    bits = [b for _, mk in docs for b in mk]
    tc = len(ids)
    payload = np.asarray(ids, dtype="<u4").tobytes()
    head = np.zeros(256, dtype="<i4")
    head[:3] = (ptr.BIN_MAGIC, ptr.BIN_VERSION, tc)
    head[3:11] = np.frombuffer(bytes.fromhex(pin), dtype="<i4")
    bin_bytes = head.tobytes() + payload
    payload_sha = _sha(payload)
    mhead = np.zeros(256, dtype="<i4")
    mhead[:3] = (mask_magic, ptr.MASK_VERSION, tc if mask_count is None else mask_count)
    mhead[3:11] = np.frombuffer(bytes.fromhex(mask_bound or payload_sha), dtype="<i4")
    body = bytearray(np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little").tobytes())
    if pad_bit and tc % 8:
        body[-1] |= 0x80  # a bit past the last token
    mask_bytes = mhead.tobytes() + bytes(body)
    starts = np.zeros(len(docs) + 1, dtype=np.int64)
    np.cumsum([len(doc) for doc, _ in docs], out=starts[1:])
    trained = [int(sum(mk)) for _, mk in docs] if n_trained is None else n_trained
    (d / f"{sid}.bin").write_bytes(bin_bytes)
    (d / f"{sid}.mask").write_bytes(mask_bytes)
    np.save(d / f"{sid}.idx.npy", starts)
    pq.write_table(pa.table({"doc_id": [f"r{i}" for i in range(len(docs))], "n_tokens": [len(doc) for doc, _ in docs],
                             "record_id": [f"r{i}" for i in range(len(docs))], "set_id": ["s1"] * len(docs),
                             "n_trained": trained, "role": [doc_role or role] * len(docs), "pair_id": [None] * len(docs)}),
                   d / f"{sid}.docs.parquet")
    file_sha = lambda suffix: cs.sha(d / f"{sid}{suffix}")  # noqa: E731
    m = {"manifest_version": 1, "shard_id": sid, "role": role, "record_schema": "sft-record-v1", "schema_version": "shard-v1",
         "format": "brahmic_u32_v2+doc_index", "token_dtype": "uint32", "split": split, "documents": len(docs), "doc_count": len(docs),
         "token_count": tc, "trained_tokens": int(sum(bits)), "tokenizer_sha256": tok_sha, "dictionary_sha256": dict_sha,
         "vocab_size": vocab, "eos_id": EOS, "eos_token_id": EOS, "allowed_special_ids": ALLOWED if allowed is None else allowed,
         "payload_uri": f"{sid}.bin", "index_uri": f"{sid}.idx.npy", "payload_bytes": len(bin_bytes),
         "bin_payload_sha256": payload_sha, "bin_sha256": file_sha(".bin"), "payload_sha256": file_sha(".bin"),
         "mask_sha256": file_sha(".mask"), "idx_sha256": file_sha(".idx.npy"), "index_sha256": file_sha(".idx.npy"),
         "docs_sha256": file_sha(".docs.parquet")}
    if dict_sha is None:
        del m["dictionary_sha256"]
    m.update(manifest)
    (d / f"{sid}.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    return d


def role_rows(d, sid=SID, **kw):
    return ptr.run_checks(d, sid, P1536, eos_id=EOS, vocab_size=VOCAB, header_sha256=cs.P1536_SHA256, **kw)


def failing(rows):
    return {r["check"] for r in rows if r["status"] == ptr.FAIL}


def edit_manifest(d, sid=SID, **fields):
    m = json.loads((d / f"{sid}.json").read_text())
    m.update(fields)
    (d / f"{sid}.json").write_text(json.dumps(m))


# ---- the allow-list is derived from the tokenizer

def test_the_allow_list_is_the_eight_chat_markers_and_the_eos_resolved_from_the_tokenizer():
    got = ptr.derive_allowed(P1536, EOS)
    assert got == ALLOWED and len(got) == 9 and EOS in got
    assert len(ptr.CHAT_MARKERS) == 8 and BEGIN not in got  # a special id that is not a chat marker is not allowed
    assert {ptr.tokenizer_ids(P1536)[0][m] for m in ptr.CHAT_MARKERS} == set(got) - {EOS}


@pytest.mark.parametrize("change", ["marker missing", "marker not special"])
def test_a_tokenizer_that_lacks_a_marker_or_does_not_mark_it_special_gives_no_allow_list(tmp_path, change):
    data = json.loads(P1536.read_text(encoding="utf-8"))
    for t in data["added_tokens"]:
        if t["content"] == "<|think|>" and change == "marker missing":
            t["content"] = "<|renamed|>"
        elif t["content"] == "<|think|>":
            t["special"] = False
    odd = tmp_path / "tokenizer.json"
    odd.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="think"):
        ptr.derive_allowed(odd, EOS)


def test_a_different_tokenizer_file_is_not_the_one_the_manifest_names(tmp_path):
    data = json.loads(P1536.read_text(encoding="utf-8"))
    data["added_tokens"].append({"id": 999_999, "content": "<|extra|>", "special": True, "single_word": False, "lstrip": False,
                                 "rstrip": False, "normalized": False})
    other = tmp_path / "tokenizer.json"
    other.write_text(json.dumps(data), encoding="utf-8")
    rows = ptr.run_checks(write_post_shard(tmp_path / "s"), SID, other, eos_id=EOS, vocab_size=VOCAB, header_sha256=cs.P1536_SHA256)
    assert "tokenizer_sha256 = the tokenizer.json given" in failing(rows)


# ---- good shards pass, for every role

@pytest.mark.parametrize("docs,role", [(SFT, "sft"), (PROMPTS, "rl_prompt"), (DPO, "dpo_chosen"), (DPO, "dpo_rejected")])
def test_a_good_shard_passes_every_row_for_every_role(tmp_path, docs, role):
    rows = role_rows(write_post_shard(tmp_path, docs, role), frozen=cs.FROZEN_TOKENIZERS)
    assert failing(rows) == set() and all(r["status"] == ptr.PASS for r in rows) and len(rows) >= 45
    assert not [r for r in rows if r["observed"] == ptr.DIFFER]  # a row that passes must not say "differ"


def test_a_chat_marker_may_stand_inside_a_document_and_the_eos_only_at_its_end(tmp_path):
    docs = [([S, TOOL, 7, E, THINK, 8, E, EOS], [0, 0, 0, 0, 1, 1, 1, 1])]
    assert failing(role_rows(write_post_shard(tmp_path, docs))) == set()


# ---- the allow-list is checked, in both directions

def test_a_manifest_that_lists_one_more_allowed_id_is_refused(tmp_path):
    rows = role_rows(write_post_shard(tmp_path, allowed=sorted(ALLOWED + [BEGIN])))
    assert failing(rows) == {"allowed_special_ids = the chat markers and the EOS of the tokenizer"}


def test_a_manifest_that_lists_one_fewer_allowed_id_is_refused(tmp_path):
    assert failing(role_rows(write_post_shard(tmp_path, allowed=ALLOWED[1:]))) == {
        "allowed_special_ids = the chat markers and the EOS of the tokenizer"}


def test_a_special_id_that_is_not_a_chat_marker_inside_a_document_is_refused(tmp_path):
    docs = [([S, 11, BEGIN, 12, E, EOS], [0, 0, 0, 1, 1, 1])]
    assert failing(role_rows(write_post_shard(tmp_path, docs))) == {"no special id outside the allow-list inside a document"}


def test_a_special_id_at_the_end_in_place_of_the_eos_is_refused(tmp_path):
    docs = [([S, 11, 12, E, BEGIN], [0, 0, 0, 0, 1])]
    assert failing(role_rows(write_post_shard(tmp_path, docs))) == {"every document ends with EOS",
                                                                    "no special id outside the allow-list inside a document"}


def test_the_eos_inside_a_document_is_refused(tmp_path):
    docs = [([S, 11, EOS, 12, E, EOS], [0, 0, 0, 1, 1, 1])]
    assert failing(role_rows(write_post_shard(tmp_path, docs))) == {"the EOS occurs nowhere but at the end of a document"}


def test_a_document_that_does_not_end_with_the_eos_is_refused(tmp_path):
    docs = [([S, 11, 12, E, 13], [0, 0, 0, 0, 1])]
    assert failing(role_rows(write_post_shard(tmp_path, docs))) == {"every document ends with EOS"}


def test_an_id_outside_the_vocabulary_is_refused(tmp_path):
    docs = [([S, 11, VOCAB, E, EOS], [0, 0, 1, 1, 1])]
    assert failing(role_rows(write_post_shard(tmp_path, docs))) == {"every id < the vocab"}


# ---- the mask: its binding to the payload, its layout and the per-role rule

def test_a_mask_paired_with_other_tokens_is_refused(tmp_path):
    a, b = write_post_shard(tmp_path / "a"), write_post_shard(tmp_path / "b", [([S, 99, 98, E, 13, 14, E, EOS], SFT[0][1]), SFT[1]])
    shutil.copyfile(b / f"{SID}.mask", a / f"{SID}.mask")
    edit_manifest(a, mask_sha256=cs.sha(a / f"{SID}.mask"))  # the manifest agrees with the file, so only the binding can say no
    assert failing(role_rows(a)) == {"mask is bound to this .bin (header slots 3-10 = the sha256 of its tokens)"}


def test_a_mask_bound_to_a_sha_that_is_not_the_payloads_is_refused(tmp_path):
    rows = role_rows(write_post_shard(tmp_path, mask_bound="ab" * 32))
    assert failing(rows) == {"mask is bound to this .bin (header slots 3-10 = the sha256 of its tokens)"}


def test_a_changed_token_breaks_the_binding_and_the_hashes(tmp_path):
    d = write_post_shard(tmp_path)
    raw = bytearray((d / f"{SID}.bin").read_bytes())
    raw[ptr.HEADER_BYTES + 4] ^= 1  # one bit of the second token
    (d / f"{SID}.bin").write_bytes(bytes(raw))
    got = failing(role_rows(d))
    assert ".bin sha256 = bin_sha256 = payload_sha256" in got and "bin_payload_sha256 = the sha256 of the tokens" in got
    assert "mask is bound to this .bin (header slots 3-10 = the sha256 of its tokens)" in got


@pytest.mark.parametrize("knob,row", [({"mask_magic": 1}, "mask header magic"), ({"mask_count": 3}, "mask header token count"),
                                      ({"pad_bit": True}, "mask bits past the last token are zero")])
def test_the_mask_header_and_padding_are_checked(tmp_path, knob, row):
    assert failing(role_rows(write_post_shard(tmp_path, ODD, **knob))) == {row}


def test_a_mask_of_the_wrong_size_is_refused(tmp_path):
    d = write_post_shard(tmp_path)
    (d / f"{SID}.mask").write_bytes((d / f"{SID}.mask").read_bytes() + b"\0")
    assert "mask size = 1024 + ceil(token_count / 8)" in failing(role_rows(d))


def test_a_trained_first_token_is_refused(tmp_path):
    docs = [([S, 11, 12, E, EOS], [1, 0, 0, 1, 1]), SFT[1]]
    assert failing(role_rows(write_post_shard(tmp_path, docs))) == {"the first token of every document is untrained"}


def test_a_prompt_pool_that_trains_a_token_is_refused(tmp_path):
    docs = [PROMPTS[0], ([S, 21, 22, E, EOS], [0, 0, 0, 0, 1])]
    assert failing(role_rows(write_post_shard(tmp_path, docs, "rl_prompt"))) == {"a prompt pool trains nothing"}


@pytest.mark.parametrize("role", ["sft", "dpo_chosen", "dpo_rejected"])
def test_a_document_that_trains_nothing_is_refused_outside_a_prompt_pool(tmp_path, role):
    assert failing(role_rows(write_post_shard(tmp_path, PROMPTS, role))) == {"every document trains at least one token"}


def test_the_trained_counts_must_agree_with_the_mask(tmp_path):
    assert failing(role_rows(write_post_shard(tmp_path, n_trained=[4, 6]))) == {
        "docs.parquet n_trained = the mask's set bits per document"}
    assert failing(role_rows(write_post_shard(tmp_path / "t", trained_tokens=99))) == {"trained_tokens = the mask's set bits"}


# ---- the manifest, the header pin, the hashes and the sidecar

@pytest.mark.parametrize("fields,row", [
    ({"role": "pretrain"}, "role is sft, rl_prompt, dpo_chosen or dpo_rejected"),
    ({"split": "test"}, "split is train or validation"), ({"split": None}, "split is train or validation"),
    ({"eos_token_id": EOS + 1}, "eos_token_id"), ({"eos_id": EOS + 1}, "eos_id"), ({"vocab_size": VOCAB + 1}, "vocab_size"),
    ({"schema_version": "shard-v2"}, "schema_version"), ({"token_dtype": "int32"}, "token_dtype"),
    ({"tokenizer_sha256": "0" * 64}, "tokenizer_sha256 = the tokenizer.json given"),
    ({"mask_sha256": "0" * 64}, "mask sha256 = mask_sha256"), ({"docs_sha256": "0" * 64}, "docs_sha256 = the file's"),
    ({"idx_sha256": "0" * 64}, "index_sha256 = the file's"), ({"documents": 7}, "documents = doc_count"),
    ({"shard_id": "other-train-000000"}, "shard_id"), ({"payload_bytes": 1}, ".bin size = payload_bytes = 1024 + 4 x token_count"),
])
def test_each_manifest_field_the_checks_rely_on_is_held_to_the_files(tmp_path, fields, row):
    assert row in failing(role_rows(write_post_shard(tmp_path, **fields)))


@pytest.mark.parametrize("pin", ["0" * 64, cs.C3_SHA256, "ab" * 32], ids=["zeros", "a C3 pin", "another sha"])
def test_the_header_must_hold_the_pin_the_caller_names(tmp_path, pin):
    assert failing(role_rows(write_post_shard(tmp_path, pin=pin))) == {".bin header slots 3-10 = the pin (tokenizer or dictionary sha256)"}


def test_a_manifest_that_names_a_tokenizer_that_is_not_frozen_is_refused(tmp_path):
    odd = hashlib.sha256(b"x").hexdigest()
    got = failing(role_rows(write_post_shard(tmp_path, tok_sha=odd), frozen=cs.FROZEN_TOKENIZERS))
    assert "tokenizer_sha256 is a frozen tokenizer" in got


def test_a_role_in_docs_parquet_that_differs_from_the_manifest_is_refused(tmp_path):
    assert failing(role_rows(write_post_shard(tmp_path, doc_role="rl_prompt"))) == {"docs.parquet role = the manifest's in every row"}


DEPENDENTS = {".idx.npy": {"every document ends with EOS"},  # rows that cannot run without the missing file: NOT CHECKED, never a quiet pass
              ".bin": {"mask is bound to this .bin (header slots 3-10 = the sha256 of its tokens)"}}


@pytest.mark.parametrize("name,row", [(".mask", ".mask"), (".docs.parquet", ".docs.parquet"), (".idx.npy", "index"), (".bin", ".bin")])
def test_a_missing_file_is_a_fail_in_a_folder_audit_and_not_checked_in_a_partial_bundle(tmp_path, name, row):
    d = write_post_shard(tmp_path)
    (d / f"{SID}{name}").unlink()
    assert failing(role_rows(d, require_files=True)) == {row}
    partial = role_rows(d, require_files=False)
    assert failing(partial) == set()
    assert {r["check"] for r in partial if r["status"] == ptr.NOT_CHECKED} == {row} | DEPENDENTS.get(name, set())


@pytest.mark.parametrize("name,data,row", [
    (".bin", b"x" * 40, ".bin has its 1,024-byte header"), (".bin", b"", ".bin has its 1,024-byte header"),
    (".bin", b"x" * 1024, "tokens after the header = token_count"), (".mask", b"x" * 10, "mask size = 1024 + ceil(token_count / 8)"),
    (".mask", b"", "mask size = 1024 + ceil(token_count / 8)"), (".idx.npy", b"garbage", "index can be read"),
    (".docs.parquet", b"garbage", "docs.parquet can be read")])
def test_a_truncated_or_unreadable_file_is_a_fail_row_not_an_error(tmp_path, name, data, row):
    d = write_post_shard(tmp_path)
    (d / f"{SID}{name}").write_bytes(data)
    assert row in failing(role_rows(d))


def test_a_payload_that_is_not_whole_ids_is_a_fail_row_not_an_error(tmp_path):
    d = write_post_shard(tmp_path)
    (d / f"{SID}.bin").write_bytes((d / f"{SID}.bin").read_bytes() + b"abc")
    got = failing(role_rows(d))
    assert ".bin size = payload_bytes = 1024 + 4 x token_count" in got and "tokens after the header = token_count" in got


@pytest.mark.parametrize("fields", [{"index_uri": None}, {"payload_uri": 5}, {"index_uri": "../other.idx.npy"}, {"payload_uri": "other.bin"}])
def test_the_manifest_must_name_this_shards_own_files(tmp_path, fields):
    assert "index_uri and payload_uri name this shard's files" in failing(role_rows(write_post_shard(tmp_path, **fields)))


@pytest.mark.parametrize("fields", [{"token_count": "14"}, {"token_count": 0}, {"doc_count": None}, {"allowed_special_ids": ["a"]}, {"role": ["sft"]}])
def test_a_manifest_field_of_the_wrong_type_is_a_fail_row_not_an_error(tmp_path, fields):
    assert failing(role_rows(write_post_shard(tmp_path, **fields)))


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 1 << 22])
def test_results_do_not_depend_on_the_chunk_size(tmp_path, monkeypatch, chunk):
    d = write_post_shard(tmp_path, [([S, 11, BEGIN, 12, E, EOS], [0, 0, 0, 1, 1, 1])] + SFT)
    want = role_rows(d)
    monkeypatch.setattr(ptr, "CHUNK", chunk)
    assert role_rows(d) == want and failing(want) == {"no special id outside the allow-list inside a document"}


@pytest.mark.parametrize("chunk", [1, 2, 7, 64, 1 << 22])
def test_the_trained_count_per_document_does_not_depend_on_the_chunk_size(monkeypatch, chunk):
    rng = np.random.default_rng(1)
    lens = rng.integers(2, 40, 60)  # documents longer than a small chunk form a group of their own
    idx = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    bits = (rng.random(int(idx[-1])) < 0.4).astype(np.uint8)
    monkeypatch.setattr(ptr, "CHUNK", chunk)
    assert (ptr.trained_per_document(bits, idx) == np.add.reduceat(bits.astype(np.int64), idx[:-1])).all()


def test_a_wrong_trained_count_is_found_whatever_the_chunk_size(tmp_path, monkeypatch):
    d = write_post_shard(tmp_path, n_trained=[4, 6])
    for chunk in (1, 5, 1 << 22):
        monkeypatch.setattr(ptr, "CHUNK", chunk)
        assert failing(role_rows(d)) == {"docs.parquet n_trained = the mask's set bits per document"}


# ---- the flag: off by default, on with --role

def test_flag_off_a_post_training_manifest_is_refused_with_one_row_and_no_error(tmp_path):
    rows = cs.run_checks(write_post_shard(tmp_path), SID)  # check_shard.py raised a KeyError on this before the flag
    assert len(rows) == 1 and rows[0]["status"] == cs.FAIL and "no role" in rows[0]["expected"] and "--role" in rows[0]["observed"]


def test_flag_on_a_pretraining_manifest_is_refused(tmp_path):
    fx.write_shard(tmp_path)
    rows = cs.run_checks(tmp_path, fx.SID, role=True, tokenizer_json=P1536)
    assert len(rows) == 1 and rows[0]["status"] == cs.FAIL and rows[0]["check"] == "manifest has a role (--role)"


def test_flag_on_without_a_tokenizer_is_an_error_not_a_pass(tmp_path):
    with pytest.raises(ValueError, match="tokenizer_json"):
        cs.run_checks(write_post_shard(tmp_path), SID, role=True)


def test_flag_off_a_pretraining_shard_gets_the_rows_it_always_got(tmp_path):
    fx.write_shard(tmp_path)
    assert cs.run_checks(tmp_path, fx.SID) == cs.run_checks(tmp_path, fx.SID, role=False, tokenizer_json=P1536)
    assert not any("--role" in r["observed"] for r in cs.run_checks(tmp_path, fx.SID))


def test_check_shard_flag_on_passes_a_good_shard(tmp_path):
    rows = cs.run_checks(write_post_shard(tmp_path), SID, role=True, tokenizer_json=P1536, require_files=True)
    assert failing(rows) == set() and len(rows) >= 45


def test_check_shard_refuses_role_with_require_lineage(tmp_path, capsys):
    """Data A's re-review of #2359 at 05906536: `--role --require-lineage` silently skipped the lineage profile. The combination is refused, whatever else is given, and each flag alone is as before."""
    d = write_post_shard(tmp_path / "ok")
    with pytest.raises(SystemExit) as stop:
        cs.main([str(d), SID, "--role", "--require-lineage", "--specials-from", str(P1536)])
    assert stop.value.code == 2 and "--role cannot be combined with --require-lineage" in capsys.readouterr().err
    assert cs.main([str(d), SID, "--role", "--specials-from", str(P1536)]) == 0                    # control: --role alone
    assert cs.main([str(d), SID, "--require-lineage"]) == 1                                         # control: --require-lineage alone still runs the pretraining checks (this is not one)


def test_check_shard_command_line(tmp_path, capsys):
    d = write_post_shard(tmp_path / "ok")
    assert cs.main([str(d), SID, "--role", "--specials-from", str(P1536)]) == 0
    assert cs.main([str(d), "--role", "--specials-from", str(P1536)]) == 0  # the folder form, no run summary needed
    assert "map: not applicable with --role" in capsys.readouterr().out
    assert cs.main([str(d), SID]) == 1  # flag off: refused
    assert "post-training shard is checked with --role" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        cs.main([str(d), SID, "--role"])
    assert stop.value.code == 2 and "--specials-from" in capsys.readouterr().err
    bad = write_post_shard(tmp_path / "bad", allowed=ALLOWED[1:])
    assert cs.main([str(bad), SID, "--role", "--specials-from", str(P1536)]) == 1


# ---- check_dictionary_shard.py: a dictionary shard keeps its own pin and vocab

DICT_VOCAB, DICT_FRONT = 1_287_967, 500_000


@pytest.fixture
def dictionary(tmp_path):
    d = dfx.write_dictionary(tmp_path / "dictionary")
    return d, json.loads((d / "MANIFEST.json").read_text())["dictionary_sha256"]


def dict_docs():  # ids past p1536's vocabulary: only a dictionary shard may hold them
    return [([S, DICT_FRONT, DICT_VOCAB - 1, E, 13, 14, E, EOS], [0, 0, 0, 0, 1, 1, 1, 1]), SFT[1]]


def dict_rows(shard_dir, dictionary_folder, **kw):
    return cds.run_checks(shard_dir, SID, dictionary=cds.dictionary_from(dictionary_folder), role=True,
                          tokenizer_json=dictionary_folder / "tokenizer_p1536.json", require_files=True, **kw)


def test_a_good_dictionary_shard_passes_with_the_dictionarys_vocab_and_pin(tmp_path, dictionary):
    folder, pin = dictionary
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=pin, dict_sha=pin, vocab=DICT_VOCAB)
    rows = dict_rows(shard, folder)
    assert failing(rows) == set() and rows[0]["check"] == cds.ROLE_PIN and rows[0]["status"] == cds.PASS


def test_the_header_of_a_dictionary_shard_must_hold_the_dictionarys_sha_not_the_tokenizers(tmp_path, dictionary):
    folder, pin = dictionary
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=cs.P1536_SHA256, dict_sha=pin, vocab=DICT_VOCAB)
    assert failing(dict_rows(shard, folder)) == {".bin header slots 3-10 = the pin (tokenizer or dictionary sha256)"}


def test_a_dictionary_shard_with_another_dictionarys_sha_is_refused(tmp_path, dictionary):
    folder, pin = dictionary
    other = "cd" * 32
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=other, dict_sha=other, vocab=DICT_VOCAB)
    assert cds.ROLE_PIN in failing(dict_rows(shard, folder))


def test_an_id_past_the_dictionarys_vocab_is_refused(tmp_path, dictionary):
    folder, pin = dictionary
    docs = [([S, DICT_VOCAB, E, EOS], [0, 0, 1, 1])]
    shard = write_post_shard(tmp_path / "s", docs, pin=pin, dict_sha=pin, vocab=DICT_VOCAB)
    assert failing(dict_rows(shard, folder)) == {"every id < the vocab"}


def test_p1536_vocab_is_not_the_dictionarys(tmp_path, dictionary):
    folder, pin = dictionary
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=pin, dict_sha=pin, vocab=VOCAB)  # a manifest that says 131072 on a dictionary shard
    assert "vocab_size" in failing(dict_rows(shard, folder))


def other_tokenizer(tmp_path, moved):
    """An unrelated tokenizer.json: the p1536 file with the id of one chat marker moved to an id nobody uses."""
    data = json.loads(P1536.read_text(encoding="utf-8"))
    for t in data["added_tokens"]:
        if t["content"] == moved:
            t["id"] = 130_000
    f = tmp_path / "other_tokenizer.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    return f


def test_a_manifest_and_tokenizer_that_are_not_the_dictionarys_are_refused_on_the_frozen_path(tmp_path):
    other = other_tokenizer(tmp_path, "<|think|>")
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=cds.INDIC3_SHA256, dict_sha=cds.INDIC3_SHA256, vocab=1_287_967, tok_sha=ptr.sha(other))
    rows = cds.run_checks(shard, SID, role=True, tokenizer_json=other, require_files=True)  # no dictionary folder: the frozen indic3 entry
    assert {cds.TOKENIZER_ROW, cds.GIVEN_TOKENIZER_ROW} <= failing(rows)


def test_a_manifest_and_tokenizer_that_are_not_the_dictionarys_are_refused_with_a_dictionary_folder(tmp_path, dictionary):
    folder, pin = dictionary
    other = other_tokenizer(tmp_path, "<|think|>")
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=pin, dict_sha=pin, vocab=cds.dictionary_from(folder)["vocab_size"], tok_sha=ptr.sha(other))
    rows = cds.run_checks(shard, SID, dictionary=cds.dictionary_from(folder), role=True, tokenizer_json=other, require_files=True)
    assert {cds.TOKENIZER_ROW, cds.GIVEN_TOKENIZER_ROW} <= failing(rows)


def test_the_right_tokenizer_in_the_manifest_but_another_file_given_fails_only_the_given_file_row(tmp_path, dictionary):
    folder, pin = dictionary
    other = other_tokenizer(tmp_path, "<|think|>")
    good = dict_rows(write_post_shard(tmp_path / "ok", dict_docs(), pin=pin, dict_sha=pin, vocab=cds.dictionary_from(folder)["vocab_size"]), folder)
    assert failing(good) == set()
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=pin, dict_sha=pin, vocab=cds.dictionary_from(folder)["vocab_size"])
    rows = cds.run_checks(shard, SID, dictionary=cds.dictionary_from(folder), role=True, tokenizer_json=other, require_files=True)
    assert cds.GIVEN_TOKENIZER_ROW in failing(rows) and cds.TOKENIZER_ROW not in failing(rows)


def test_a_tokenizer_shard_through_the_dictionary_checker_gets_the_p1536_role_rows(tmp_path, dictionary):
    folder, _ = dictionary
    shard = write_post_shard(tmp_path / "s")
    rows = cds.run_checks(shard, SID, role=True, tokenizer_json=P1536, require_files=True)
    assert failing(rows) == set() and len(rows) >= 45
    assert cds.PIN_GIVEN in failing(dict_rows(shard, folder))  # given a dictionary it does not belong to


def test_dictionary_checker_flag_off_refuses_and_flag_on_refuses_a_pretraining_shard(tmp_path, dictionary):
    folder, pin = dictionary
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=pin, dict_sha=pin, vocab=DICT_VOCAB)
    rows = cds.run_checks(shard, SID)
    assert len(rows) == 1 and rows[0]["status"] == cds.FAIL and "--role" in rows[0]["observed"]
    (tmp_path / "pre").mkdir()
    fx.write_shard(tmp_path / "pre")
    rows = cds.run_checks(tmp_path / "pre", fx.SID, role=True, tokenizer_json=P1536)
    assert [r["check"] for r in rows] == ["manifest has a role (--role)"]


def test_dictionary_checker_refuses_role_with_require_lineage(tmp_path, dictionary, capsys):
    folder, pin = dictionary
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=pin, dict_sha=pin, vocab=DICT_VOCAB)
    with pytest.raises(SystemExit) as stop:
        cds.main([str(shard), SID, "--role", "--require-lineage", "--dictionary", str(folder)])
    assert stop.value.code == 2 and "--role cannot be combined with --require-lineage" in capsys.readouterr().err
    assert cds.main([str(shard), SID, "--role", "--dictionary", str(folder)]) == 0


def test_dictionary_checker_command_line(tmp_path, dictionary, capsys):
    folder, pin = dictionary
    shard = write_post_shard(tmp_path / "s", dict_docs(), pin=pin, dict_sha=pin, vocab=DICT_VOCAB)
    assert cds.main([str(shard), SID, "--role", "--dictionary", str(folder)]) == 0
    assert cds.main([str(shard), "--role", "--dictionary", str(folder)]) == 0
    assert "map: not applicable with --role" in capsys.readouterr().out
    assert cds.main([str(shard), SID, "--dictionary", str(folder)]) == 1
    with pytest.raises(SystemExit) as stop:
        cds.main([str(shard), SID, "--role"])
    assert stop.value.code == 2 and "--dictionary" in capsys.readouterr().err


# ---- the reserved keys decide, as the mixture loader decides (Team 1's note and Data A's review on #2359; #2391 reserves role, mask_uri and mask_sha256) ----

import itertools  # noqa: E402

RESERVED_VALUES = {"role": "sft", "mask_uri": "x.mask", "mask_sha256": "0" * 64}
COMBOS = [c for n in range(4) for c in itertools.combinations(ptr.POST_TRAINING_KEYS, n)]      # all eight: none, each alone, each pair, all three


def pretraining_shard_naming(d, combo):
    """A good pretraining shard whose manifest also names the reserved keys of `combo` (a hand-made manifest: the real writer always writes a role)."""
    d.mkdir(parents=True, exist_ok=True)
    fx.write_shard(d)
    path = d / f"{fx.SID}.json"
    m = json.loads(path.read_text())
    m.update({k: RESERVED_VALUES[k] for k in combo})
    path.write_text(json.dumps(m))
    return d


def test_the_reserved_keys_are_the_ones_the_mixture_loader_refuses():
    assert ptr.POST_TRAINING_KEYS == ("role", "mask_uri", "mask_sha256")          # teams/06-performance/dataio/mixture/shards.py POST_TRAINING_KEYS (#2379)
    for value in (None, [], "role", 3, [{"role": "sft"}]):
        assert ptr.reserved_keys(value) == [] and ptr.is_post_training(value) is False
    assert ptr.reserved_keys({"mask_sha256": "0" * 64, "role": None}) == ["role", "mask_sha256"]      # the loader's order; a key named with a null value is still named


@pytest.mark.parametrize("combo", COMBOS, ids=lambda c: "+".join(c) or "none")
@pytest.mark.parametrize("checker", ["check_shard", "check_dictionary_shard"])
def test_flag_off_a_manifest_naming_any_reserved_key_is_refused_by_name_and_one_naming_none_is_checked_as_before(tmp_path, checker, combo):
    mod = cs if checker == "check_shard" else cds
    clean = mod.run_checks(pretraining_shard_naming(tmp_path / "clean", ()), fx.SID)
    rows = mod.run_checks(pretraining_shard_naming(tmp_path / "keys", combo), fx.SID)
    if not combo:
        assert rows == clean and not any("--role" in r["observed"] for r in rows)
        return
    assert len(rows) == 1 and rows[0]["status"] == cs.FAIL and "--role" in rows[0]["observed"]
    named = rows[0]["observed"].split("named: ")[1].split(": a post-training")[0].split(", ")
    assert named == list(combo)                                                         # exactly the keys that are there, in the loader's order


@pytest.mark.parametrize("combo", [c for c in COMBOS if c and "role" not in c], ids=lambda c: "+".join(c))
@pytest.mark.parametrize("checker", ["check_shard", "check_dictionary_shard"])
def test_flag_on_a_manifest_naming_a_mask_and_no_role_is_post_training_and_fails_on_its_role_by_name(tmp_path, checker, combo):
    mod = cs if checker == "check_shard" else cds
    rows = mod.run_checks(pretraining_shard_naming(tmp_path, combo), fx.SID, role=True, tokenizer_json=P1536, require_files=True)
    assert not (len(rows) == 1 and rows[0]["check"] == "manifest has a role (--role)")        # it is not read as a pretraining manifest
    role_row = next(r for r in rows if r["check"] == "role is sft, rl_prompt, dpo_chosen or dpo_rejected")
    assert role_row["status"] == cs.FAIL and "no role" in role_row["observed"] and all(k in role_row["observed"] for k in combo)


def test_flag_on_a_manifest_naming_none_of_the_reserved_keys_is_refused_and_says_so(tmp_path):
    for mod in (cs, cds):
        rows = mod.run_checks(pretraining_shard_naming(tmp_path / mod.__name__, ()), fx.SID, role=True, tokenizer_json=P1536)
        assert len(rows) == 1 and rows[0]["check"] == "manifest has a role (--role)" and rows[0]["status"] == cs.FAIL
        assert "mask_uri" in rows[0]["observed"] and "mask_sha256" in rows[0]["observed"]


@pytest.mark.parametrize("checker", ["check_shard", "check_dictionary_shard"])
def test_flag_on_a_good_post_training_shard_still_needs_a_valid_role_and_passes_with_one(tmp_path, checker):
    mod = cs if checker == "check_shard" else cds
    good = mod.run_checks(write_post_shard(tmp_path / "ok"), SID, role=True, tokenizer_json=P1536, require_files=True)
    assert failing(good) == set()
    bad_dir = write_post_shard(tmp_path / "bad")
    m = json.loads((bad_dir / f"{SID}.json").read_text())
    m["role"] = "chat"                                                              # a role that is none of the four
    (bad_dir / f"{SID}.json").write_text(json.dumps(m))
    rows = mod.run_checks(bad_dir, SID, role=True, tokenizer_json=P1536, require_files=True)
    assert "role is sft, rl_prompt, dpo_chosen or dpo_rejected" in failing(rows)

