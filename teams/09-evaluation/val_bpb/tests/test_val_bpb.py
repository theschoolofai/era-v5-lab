"""Tests for val_bpb.py (Team 9, Lab 5 task 2).

They need no tokenizer download and no GPU. A stand-in tokenizer cuts text greedily into the real p1536 byte-table
rows (teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz), so every token id is real and its bytes rebuild the
text exactly. The model is Team 5's own LanguageModel at a tiny size; DocumentWindows and evaluate run unchanged.

Run from the repo root:  python -m pytest -q teams/09-evaluation/val_bpb/tests
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import val_bpb  # noqa: E402

REPO = val_bpb.find_repo(None)
EOS = 130822
TEXTS = {
    "en-dclm": ["The monsoon reached Kerala early this year and farmers began sowing paddy.",
                "A short second document about rivers, rain and roads."],
    "code-python": ["def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n"],
    "ind-kn-sangraha-v": ["ಬೆಂಗಳೂರು ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಮತ್ತು ದೊಡ್ಡ ನಗರ. " * 6],  # long enough for several 16-token windows
}
TINY = {  # dry run 2's model config (manifest.json config.model), shrunk so the tests run in seconds on a CPU
    "activation": "swiglu", "position": "rope", "rope_theta": 10000.0, "rotary_fraction": 1.0, "norm_eps": 1e-05,
    "mtp_weight": 0.0, "moe": {"bias": False, "bias_gamma": 0.001, "num_experts": 4, "top_k": 2, "num_shared": 1,
                               "dispatch": "loop", "ffn_hidden": 32},
    "embedding": "ke1", "attn_impl": "eager", "mtp": False, "reversible": False, "ce_impl": "torch",
    "vocab_size": 131072, "block_size": 16, "n_layer": 2, "n_head": 2, "n_kv_head": 1, "n_embd": 32,
    "ke_max_pos": 32, "head_mode": "kas_v2",
}


class StandInArtifacts:
    """Greedy longest-match over the real byte table: real ids, exact bytes, no normalizer."""

    def __init__(self):
        import numpy as np

        with np.load(REPO / val_bpb.BYTE_TABLE, allow_pickle=False) as z:
            self.bytes, self.lengths = z["bytes"].copy(), z["lengths"].copy()
        self.tokenizer_sha = "stand-in"
        self.normalize_input = False
        self.bos_id, self.pad_id = 130820, 130821
        self.lookup = {}
        for i in range(130000):
            self.lookup.setdefault(self.bytes[i, : int(self.lengths[i])].tobytes(), i)
        self.maxlen = max(map(len, self.lookup))

    def encode(self, text):
        raw, ids, i = text.encode("utf-8"), [], 0
        while i < len(raw):
            for n in range(min(self.maxlen, len(raw) - i), 0, -1):
                t = self.lookup.get(raw[i : i + n])
                if t is not None:
                    ids.append(t)
                    i += n
                    break
        return ids


@pytest.fixture(scope="module")
def art():
    pytest.importorskip("torch")
    return StandInArtifacts()


def write_packs(root: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    for pack, texts in TEXTS.items():
        d = root / "Cap1-packs" / pack / "Heldout"
        d.mkdir(parents=True)
        pq.write_table(pa.table({"doc_id": [f"{pack}-{k}" for k in range(len(texts))], "text": texts}),
                       d / "part-00000.parquet")
    junk = root / "__MACOSX" / "Cap1-packs" / "en-dclm" / "Heldout"
    junk.mkdir(parents=True)
    (junk / "._part-00000.parquet").write_bytes(b"\x00\x05\x16\x07 mac metadata")


def write_shards(root: Path, art, raw_extra=0, n_bytes_extra=0):
    """Shard-v1 files of TEXTS, tokenized with the stand-in. raw_extra/n_bytes_extra fake a normalizer."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    root.mkdir(parents=True)
    for pack, texts in TEXTS.items():
        toks, idx, rows = [], [0], []
        for k, text in enumerate(texts):
            ids = art.encode(text) + [EOS]
            toks += ids
            idx.append(len(toks))
            n = len(text.encode("utf-8"))
            rows.append({"doc_id": f"{pack}-{k}", "input_part": "p", "input_row": k, "n_tokens": len(ids),
                         "n_chars": len(text), "n_bytes": n + n_bytes_extra, "n_raw_bytes": n + raw_extra,
                         "lang_label": "x"})
        sid = f"{pack}-validation-000000"
        head = np.zeros(256, dtype="<i4")
        head[:3] = [val_bpb.SHARD_MAGIC, val_bpb.SHARD_VERSION, len(toks)]
        (root / f"{sid}.bin").write_bytes(head.tobytes() + np.array(toks, dtype="<u4").tobytes())
        np.save(root / f"{sid}.idx.npy", np.array(idx, dtype=np.int64))
        pq.write_table(pa.Table.from_pylist(rows), root / f"{sid}.docs.parquet")
        m = {"shard_id": sid, "pack_id": pack, "split": "validation", "eos_token_id": EOS,
             "tokenizer_sha256": art.tokenizer_sha, "token_count": len(toks), "doc_count": len(texts)}
        for key, ext in (("payload", ".bin"), ("index", ".idx.npy"), ("sample_metadata", ".docs.parquet")):
            m[f"{key}_uri"] = sid + ext
            m[f"{key}_sha256"] = hashlib.sha256((root / (sid + ext)).read_bytes()).hexdigest()
        (root / f"{sid}.json").write_text(json.dumps(m), encoding="utf-8")


def run(tmp_path, art, monkeypatch, *args):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"config": {"model": TINY}}), encoding="utf-8")
    monkeypatch.setattr(val_bpb, "load_artifacts", lambda t5, a, m: art)
    out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
    val_bpb.main([*args, "--repo", str(REPO), "--model-config", str(config), "--tokenizer", "unused",
                  "--random-init", "--out", str(out)])
    return json.loads((out / "val_bpb.json").read_text(encoding="utf-8"))


def test_find_parts_reads_both_layouts_and_skips_mac_junk(tmp_path):
    write_packs(tmp_path)
    (tmp_path / "heldout" / "code-go").mkdir(parents=True)
    (tmp_path / "heldout" / "code-go" / "part-00000.parquet").write_bytes(b"")
    parts = val_bpb.find_parts(tmp_path)
    assert sorted(parts) == ["code-go", "code-python", "en-dclm", "ind-kn-sangraha-v"]
    assert all("__MACOSX" not in p.parts for ps in parts.values() for p in ps)


def test_pooled_lane_is_bits_over_bytes_with_pack_mean_beside():
    rows = [{"docs": 1, "utf8_bytes": 100, "scored_tokens": 20, "nll_nats": 100 * math.log(2), "bpb": 1.0},
            {"docs": 2, "utf8_bytes": 300, "scored_tokens": 60, "nll_nats": 900 * math.log(2), "bpb": 3.0}]
    lane = val_bpb.pooled(rows)
    assert lane["bpb_pooled"] == pytest.approx(1000 / 400)
    assert lane["bpb_pack_mean"] == pytest.approx(2.0)
    assert (lane["utf8_bytes"], lane["scored_tokens"], lane["docs"]) == (400, 80, 3)


def test_text_and_shard_paths_give_identical_bits(tmp_path, art, monkeypatch):
    write_packs(tmp_path / "text")
    write_shards(tmp_path / "shards", art)
    a = run(tmp_path, art, monkeypatch, "--packs", str(tmp_path / "text"))
    b = run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"))
    for x, y in zip(a["result"]["packs"], b["result"]["packs"]):
        assert x["pack"] == y["pack"]
        assert (x["docs"], x["utf8_bytes"], x["scored_tokens"]) == (y["docs"], y["utf8_bytes"], y["scored_tokens"])
        assert x["nll_nats"] == pytest.approx(y["nll_nats"], rel=1e-9)
    kn = next(r for r in a["result"]["packs"] if r["pack"] == "ind-kn-sangraha-v")
    assert kn["scored_tokens"] > TINY["block_size"]  # the long doc really spans several windows
    assert a["result"]["lanes"]["indic"]["packs"] == 1 and a["result"]["all"]["packs"] == 3


def test_shard_mode_divides_by_n_raw_bytes(tmp_path, art, monkeypatch):
    write_shards(tmp_path / "shards", art, raw_extra=7)  # stored text 7 bytes longer than the decoded tokens
    doc = run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"))
    for r in doc["result"]["packs"]:
        n_docs = len(TEXTS[r["pack"]])
        decoded = sum(len(t.encode("utf-8")) for t in TEXTS[r["pack"]])
        assert r["utf8_bytes"] == decoded + 7 * n_docs
        assert r["normalized_bytes"] == decoded
        assert r["bpb"] == pytest.approx(r["bits"] / r["utf8_bytes"])


def test_shard_mode_rejects_n_bytes_that_do_not_match_the_tokens(tmp_path, art, monkeypatch):
    write_shards(tmp_path / "shards", art, n_bytes_extra=1)
    with pytest.raises(ValueError, match="n_bytes"):
        run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"))
