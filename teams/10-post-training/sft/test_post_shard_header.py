"""The `.bin` header of a post-training shard holds the pin Team 1's contract names (G10; post_shard.header_pin, write_shard, open_shard).

A shard whose manifest has `dictionary_sha256` carries that digest in header slots 3-10 (Team 1's dictionary shard contract, audit/check_dictionary_shard.py); a tokenizer shard,
with no dictionary, carries `tokenizer_sha256`. The writer stamps it and the reader refuses a shard that holds anything else, which covers the way a dictionary shard was stamped
before the contract (with the tokenizer digest) and every wrong pin. Where Team 1's checker can be loaded, the same shard is also run through its header row.

    python -m pytest sft/test_post_shard_header.py -q
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import post_shard as ps  # noqa: E402
import test_post_shard as base  # noqa: E402  (its documents and pins)

TOK, DICT, ENC = "ab" * 32, "cd" * 32, "ef" * 32
SID = "t-000000"


def write(tmp_path, **over):
    return base.write(tmp_path, [base.doc(0), base.doc(1), base.doc(2, 5, 9)], **over)


def header_hex(tmp_path, sid=SID):
    head = np.fromfile(tmp_path / f"{sid}.bin", dtype="<i4", count=256)
    return head[3:11].astype("<i4").tobytes().hex()


def restamp(tmp_path, sha_hex, sid=SID):
    """Put `sha_hex` (or zeros) into the `.bin` header and keep the manifest's file hash true, so only the header pin is wrong."""
    path = tmp_path / f"{sid}.bin"
    old = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = bytearray(path.read_bytes())
    raw[12:44] = bytes.fromhex(sha_hex) if sha_hex else bytes(32)
    path.write_bytes(bytes(raw))
    new = hashlib.sha256(bytes(raw)).hexdigest()
    mpath = tmp_path / f"{sid}.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest = {k: (new if v == old else v) for k, v in manifest.items()}          # every field that names the whole .bin (bin_sha256, and payload_sha256 where the shard-v1 fields exist)
    mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")


# ---- what the writer stamps

def test_a_dictionary_shard_carries_the_dictionary_digest_in_its_header(tmp_path):
    m = write(tmp_path)
    assert m["dictionary_sha256"] == DICT and m["tokenizer_sha256"] == TOK
    assert header_hex(tmp_path) == DICT and header_hex(tmp_path) != TOK


def test_a_tokenizer_shard_without_a_dictionary_carries_the_tokenizer_digest(tmp_path):
    m = write(tmp_path, dictionary_sha256=None)
    assert m["dictionary_sha256"] is None and header_hex(tmp_path) == TOK
    assert len(ps.open_shard(tmp_path, SID, expect_tokenizer_sha256=TOK)) == 3


def test_the_mask_header_still_holds_the_payload_digest_not_a_pin(tmp_path):
    m = write(tmp_path)
    head = np.frombuffer((tmp_path / f"{SID}.mask").read_bytes()[:ps.HEADER_BYTES], dtype="<i4")
    assert head[3:11].astype("<i4").tobytes().hex() == m["bin_payload_sha256"]


def test_header_pin_is_the_dictionary_when_there_is_one_and_the_tokenizer_otherwise():
    assert ps.header_pin(DICT, TOK) == DICT and ps.header_pin(None, TOK) == TOK and ps.header_pin("", TOK) == TOK


def test_the_shard_read_back_opens_under_both_pins(tmp_path):
    write(tmp_path)
    shard = ps.open_shard(tmp_path, SID, expect_tokenizer_sha256=TOK, expect_dictionary_sha256=DICT, expect_vocab_size=100)
    assert len(shard) == 3


# ---- what the reader refuses

def test_a_dictionary_shard_stamped_with_the_tokenizer_digest_is_refused_and_the_reason_says_so(tmp_path):
    write(tmp_path)
    restamp(tmp_path, TOK)                                              # the way a dictionary shard was written before the contract
    with pytest.raises(ps.ShardError, match=r"do not hold the manifest's dictionary_sha256 \(it holds the tokenizer_sha256"):
        ps.open_shard(tmp_path, SID)


@pytest.mark.parametrize("stamp", ["11" * 32, None, "cd" * 31 + "ce"])
def test_a_header_that_holds_another_digest_or_zeros_is_refused(tmp_path, stamp):
    write(tmp_path)
    restamp(tmp_path, stamp)
    with pytest.raises(ps.ShardError, match="do not hold the manifest's dictionary_sha256"):
        ps.open_shard(tmp_path, SID)


def test_a_tokenizer_shard_stamped_with_another_digest_is_refused(tmp_path):
    write(tmp_path, dictionary_sha256=None)
    restamp(tmp_path, DICT)
    with pytest.raises(ps.ShardError, match="do not hold the manifest's tokenizer_sha256"):
        ps.open_shard(tmp_path, SID)


@pytest.mark.parametrize("pins, why", [
    ({"expect_dictionary_sha256": "00" * 32}, "dictionary_sha256"),
    ({"expect_tokenizer_sha256": "00" * 32}, "tokenizer_sha256"),
    ({"expect_dictionary_sha256": TOK}, "dictionary_sha256"),               # the two digests are not interchangeable
    ({"expect_tokenizer_sha256": DICT}, "tokenizer_sha256"),
    ({"expect_vocab_size": 99}, "vocab_size"),
])
def test_a_mismatched_pin_of_the_consuming_run_is_refused(tmp_path, pins, why):
    write(tmp_path)
    with pytest.raises(ps.ShardError, match=why):
        ps.open_shard(tmp_path, SID, **pins)


def test_a_tokenizer_shard_is_refused_by_a_run_that_expects_a_dictionary(tmp_path):
    write(tmp_path, dictionary_sha256=None)
    with pytest.raises(ps.ShardError, match="dictionary_sha256"):
        ps.open_shard(tmp_path, SID, expect_dictionary_sha256=DICT)


def test_a_changed_header_is_still_caught_by_the_file_hash_first(tmp_path):
    write(tmp_path)
    path = tmp_path / f"{SID}.bin"
    raw = bytearray(path.read_bytes())
    raw[12] ^= 1
    path.write_bytes(bytes(raw))                                         # the manifest's bin_sha256 is not updated
    with pytest.raises(ps.ShardError, match="does not match the manifest"):
        ps.open_shard(tmp_path, SID)


def test_read_rows_and_list_shards_refuse_a_wrongly_stamped_shard_too(tmp_path):
    write(tmp_path)
    restamp(tmp_path, TOK)
    with pytest.raises(ps.ShardError, match="header"):
        list(ps.read_rows(tmp_path))


# ---- Team 1's own checker reads the same header row

def _team1_rows(tmp_path):
    path = HERE.parents[1] / "01-data-a" / "audit"
    if not (path / "check_dictionary_shard.py").is_file():
        pytest.skip("Team 1's audit folder is not in this checkout")
    sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("t1_check_dictionary_shard", path / "check_dictionary_shard.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as exc:                                           # pragma: no cover
        pytest.skip(f"Team 1's checker cannot be loaded here: {exc}")
    manifest = json.loads((tmp_path / f"{SID}.json").read_text(encoding="utf-8"))
    manifest = {**manifest, "payload_uri": f"{SID}.bin", "index_uri": f"{SID}.idx.npy"}
    rows, _ = mod.dictionary_rows(tmp_path, manifest, None, manifest.get("special_ids", []), False)
    return {r["check"]: r for r in rows["header"]}


def test_team_1s_header_row_passes_a_shard_written_by_this_module(tmp_path):
    write(tmp_path)
    row = _team1_rows(tmp_path)[".bin header slots 3-10 = dictionary_sha256"]
    assert row["status"] == "PASS", row


def test_team_1s_header_row_fails_the_old_stamp_and_says_it_is_the_tokenizer_digest(tmp_path):
    write(tmp_path)
    restamp(tmp_path, TOK)
    row = _team1_rows(tmp_path)[".bin header slots 3-10 = dictionary_sha256"]
    assert row["status"] == "FAIL" and "tokenizer_sha256" in row["observed"], row
