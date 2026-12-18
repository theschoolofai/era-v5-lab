"""roundtrip_shards.open_shard on synthetic shards in Data A's layout (no data): a p1536 shard opens, with the
tokenizer's sha256 or zeros (before R5) in header slots 3-10; a top-1M dictionary shard, whose manifest keeps p1536's
tokenizer_sha256 (Data A's shard_writer.py --dictionary), is refused before any document is read.
The report names the shards folder it read and the manifests' dataset_version.
Run: python -m pytest -q teams/03-tokenizer/harness/test_roundtrip_shards.py"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pyarrow")
pytest.importorskip("tokenizers")
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t03_roundtrip_shards", HERE / "roundtrip_shards.py")
rs = importlib.util.module_from_spec(_spec)
sys.modules["t03_roundtrip_shards"] = rs
_spec.loader.exec_module(rs)
P1536 = rs.P1536_SHA256
DICTIONARY = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"  # the top-1M dictionary's dictionary_sha256
ENCODER = "f88045b11fb765172cebb7c0cab4eb6e5d8eb6fd4eb9b3b952010834359b1b44"     # its encoder_sha256
DOCS = [[100, 200, 300], [400, 500]]


def write_shard(folder, docs, pin=None, **extra):
    """One shard: docs of ids, each ending in EOS; pin: the sha256 in header slots 3-10 (zeros when None)."""
    flat = [i for d in docs for i in d + [rs.EOS_ID]]
    head = np.zeros(rs.HEADER_BYTES // 4, dtype="<i4")
    head[:3] = (rs.MAGIC, rs.VERSION, len(flat))
    raw = bytearray(head.tobytes() + np.array(flat, dtype="<u4").tobytes())
    if pin:
        raw[12:44] = bytes.fromhex(pin)
    (folder / "t-000000.bin").write_bytes(bytes(raw))
    np.save(folder / "t-000000.idx.npy", np.cumsum([0] + [len(d) + 1 for d in docs]).astype(np.int64))
    m = {"schema_version": "shard-v1", "shard_id": "t-000000", "payload_uri": "t-000000.bin",
         "index_uri": "t-000000.idx.npy", "doc_count": len(docs), "token_count": len(flat), "payload_bytes": len(raw),
         "eos_token_id": rs.EOS_ID, "tokenizer_sha256": P1536, "payload_sha256": hashlib.sha256(raw).hexdigest(),
         "index_sha256": rs.sha256(folder / "t-000000.idx.npy"), **extra}
    path = folder / "t-000000.json"
    path.write_text(json.dumps(m))
    return path


@pytest.mark.parametrize("pin", [P1536, None], ids=["pinned", "before R5"])
def test_a_p1536_shard_opens(tmp_path, pin):
    s, why = rs.open_shard(write_shard(tmp_path, DOCS, pin), P1536, True)
    assert why is None and s["m"]["doc_count"] == 2


def test_a_dictionary_shard_is_refused(tmp_path):
    p = write_shard(tmp_path, [[100, 131_075, 900_000], [1_287_966, 7]], DICTIONARY, dictionary_sha256=DICTIONARY,
                    encoder_sha256=ENCODER)
    s, why = rs.open_shard(p, P1536, True)
    assert s is None and why.startswith("a dictionary shard (dictionary_sha256 12940ddad79d")


def test_a_header_pinned_to_another_sha256_is_refused(tmp_path):
    s, why = rs.open_shard(write_shard(tmp_path, DOCS, DICTIONARY), P1536, True)
    assert s is None and why.startswith("header slots 3-10 hold 12940ddad79d")


def test_the_report_names_the_folder_it_read(tmp_path):
    """The report's Shards row gives the folder and the manifests' dataset_version, not a fixed bundle name."""
    from tokenizers import Tokenizer, models
    tok_path = tmp_path / "tok" / "tokenizer.json"
    tok_path.parent.mkdir()
    Tokenizer(models.WordLevel({"a": 0, "[UNK]": 1}, unk_token="[UNK]")).save(str(tok_path))
    shards = tmp_path / "full-v2-shards"
    shards.mkdir()
    write_shard(shards, DOCS, tokenizer_sha256=rs.sha256(tok_path), dataset_version="full-v2")
    out = tmp_path / "report.md"
    rs.main([str(shards), "--tokenizer", str(tok_path), "--any-tokenizer", "--per-domain", "2", "--out", str(out)])
    row = next(line for line in out.read_text(encoding="utf-8").splitlines() if line.startswith("| Shards |"))
    assert row == f"| Shards | `{shards}`, `dataset_version: full-v2` |"
    assert json.loads(out.with_suffix(".json").read_text())["dataset_versions"] == ["full-v2"]
