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


PACK_LANES = val_bpb.lane_table(type("A", (), {"pack_table": REPO / val_bpb.PACK_TABLE})())
FROM_TABLE = object()


def write_shards(root: Path, art, raw_extra=0, n_bytes_extra=0, texts_by_pack=None, lane=FROM_TABLE,
                 split="validation", index=0):
    """Shard-v1 files of TEXTS, tokenized with the stand-in. raw_extra/n_bytes_extra fake a normalizer. lane: the
    pack table's lane by default; a string sets it; None writes a manifest without capability_lane."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    root.mkdir(parents=True, exist_ok=True)
    for pack, texts in (texts_by_pack or TEXTS).items():
        toks, idx, rows = [], [0], []
        for k, text in enumerate(texts):
            ids = art.encode(text) + [EOS]
            toks += ids
            idx.append(len(toks))
            n = len(text.encode("utf-8"))
            rows.append({"doc_id": f"{pack}-{k}", "input_part": "p", "input_row": k, "n_tokens": len(ids),
                         "n_chars": len(text), "n_bytes": n + n_bytes_extra, "n_raw_bytes": n + raw_extra,
                         "lang_label": "x"})
        sid = f"{pack}-{split}-{index:06d}"
        head = np.zeros(256, dtype="<i4")
        head[:3] = [val_bpb.SHARD_MAGIC, val_bpb.SHARD_VERSION, len(toks)]
        (root / f"{sid}.bin").write_bytes(head.tobytes() + np.array(toks, dtype="<u4").tobytes())
        np.save(root / f"{sid}.idx.npy", np.array(idx, dtype=np.int64))
        pq.write_table(pa.Table.from_pylist(rows), root / f"{sid}.docs.parquet")
        m = {"shard_id": sid, "pack_id": pack, "split": split, "eos_token_id": EOS,
             "tokenizer_sha256": art.tokenizer_sha, "token_count": len(toks), "doc_count": len(texts)}
        shard_lane = PACK_LANES.get(pack) if lane is FROM_TABLE else lane
        if shard_lane is not None:
            m["capability_lane"] = shard_lane
        for key, ext in (("payload", ".bin"), ("index", ".idx.npy"), ("sample_metadata", ".docs.parquet")):
            m[f"{key}_uri"] = sid + ext
            m[f"{key}_sha256"] = hashlib.sha256((root / (sid + ext)).read_bytes()).hexdigest()
        (root / f"{sid}.json").write_text(json.dumps(m), encoding="utf-8")


def run(tmp_path, art, monkeypatch, *args, weights=("--random-init",)):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"config": {"model": TINY}}), encoding="utf-8")
    monkeypatch.setattr(val_bpb, "load_artifacts", lambda t5, a, m: art)
    out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
    val_bpb.main([*args, "--repo", str(REPO), "--model-config", str(config), "--tokenizer", "unused",
                  *weights, "--out", str(out)])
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


def test_outputs_record_no_local_folder_names(tmp_path, art, monkeypatch):
    write_packs(tmp_path / "text")
    doc = run(tmp_path, art, monkeypatch, "--packs", str((tmp_path / "text").resolve()))
    text = json.dumps(doc) + (tmp_path / "out0" / "val_bpb.md").read_text(encoding="utf-8")
    assert str(tmp_path.resolve()) not in text and str(tmp_path) not in text
    h = doc["header"]
    assert h["byte_table"] == val_bpb.BYTE_TABLE  # inside the repo: repo-relative
    assert (h["input"], h["model_config"]) == ("text", "config.json")  # outside: the name only
    assert h["command"].startswith("val_bpb.py --packs text --repo ")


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


def test_text_mode_counts_documents_that_are_not_nfc(tmp_path, art, monkeypatch):
    texts = dict(TEXTS, **{"en-dclm": ["Plain ASCII text.", "Cafe\u0301 au lait"]})  # e + combining acute: not NFC
    import pyarrow as pa
    import pyarrow.parquet as pq

    for pack, rows in texts.items():
        d = tmp_path / "text" / pack / "Heldout"
        d.mkdir(parents=True)
        pq.write_table(pa.table({"doc_id": [f"{pack}-{k}" for k in range(len(rows))], "text": rows}), d / "p.parquet")
    doc = run(tmp_path, art, monkeypatch, "--packs", str(tmp_path / "text"))
    en = next(r for r in doc["result"]["packs"] if r["pack"] == "en-dclm")
    assert (en["non_nfc_docs"], en["non_nfc_bytes"]) == (1, len("Cafe\u0301 au lait".encode("utf-8")))
    assert doc["result"]["all"]["non_nfc_docs"] == 1
    assert doc["result"]["lanes"]["code"]["non_nfc_docs"] == 0


def test_shard_mode_checks_the_lane_of_every_shard(tmp_path, art, monkeypatch):
    one = {"en-dclm": TEXTS["en-dclm"]}
    write_shards(tmp_path / "shards", art, texts_by_pack=one, lane="english", index=0)
    write_shards(tmp_path / "shards", art, texts_by_pack=one, lane="code", index=1)  # the second shard is wrong
    with pytest.raises(SystemExit, match="validation-000001"):
        run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"))


def test_shard_mode_refuses_a_shard_without_a_lane(tmp_path, art, monkeypatch):
    one = {"en-dclm": TEXTS["en-dclm"]}
    write_shards(tmp_path / "shards", art, texts_by_pack=one, lane="english", index=0)
    write_shards(tmp_path / "shards", art, texts_by_pack=one, lane=None, index=1)  # the second shard has no lane
    with pytest.raises(SystemExit, match="no capability_lane in en-dclm-validation-000001"):
        run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"))


def test_shard_mode_scores_only_the_chosen_split(tmp_path, art, monkeypatch):
    one = {"en-dclm": TEXTS["en-dclm"]}
    write_shards(tmp_path / "shards", art, texts_by_pack=one, lane="english", split="validation")
    write_shards(tmp_path / "shards", art, texts_by_pack={"en-dclm": ["train text " * 20]}, lane="english",
                 split="train")
    doc = run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"))
    assert doc["result"]["all"]["docs"] == len(TEXTS["en-dclm"])
    assert doc["result"]["packs"][0]["lane_checked_shards"] == 1


def write_mini_heldout(tmp_path):
    """The shortest heldout_v1 doc of every slice, so Team 5's group metrics (en, code, every Indic slice) exist."""
    data = REPO / "teams/05-architecture/heldout_v1/data"
    docs = [json.loads(x) for x in (data / "heldout_v1.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    srcs = [json.loads(x) for x in (data / "heldout_v1_sources.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()]
    keep = sorted(min((i for i, s in enumerate(srcs) if s["slice"] == sl), key=lambda i: len(docs[i]["text"]))
                  for sl in {s["slice"] for s in srcs})
    jsonl, sources = tmp_path / "mini.jsonl", tmp_path / "mini_sources.jsonl"
    jsonl.write_text("".join(json.dumps(docs[i], ensure_ascii=False) + "\n" for i in keep), encoding="utf-8")
    sources.write_text("".join(json.dumps(srcs[i]) + "\n" for i in keep), encoding="utf-8")
    return jsonl, sources


def test_reference_mode_passes_and_fails_by_the_limits(tmp_path, art, monkeypatch):
    import torch

    jsonl, sources = write_mini_heldout(tmp_path)
    first = run(tmp_path, art, monkeypatch, "--jsonl", str(jsonl), "--sources", str(sources))["result"]
    assert first["all"]["non_nfc_docs"] >= 0 and set(first["nfc_by_slice"]) == set(first["slices"])

    # a checkpoint of the same seeded model, and a "trainer" metrics row made from the first run
    t5 = val_bpb.Team5(REPO)
    __import__("importlib").import_module("week2.kas_v2")
    torch.manual_seed(0)
    model = t5.LanguageModel(TINY, art.bytes, art.lengths)
    ckpt = tmp_path / "checkpoint.pt"
    torch.save({"model": model.state_dict()}, ckpt)
    row = {"step": 40, "val/bpb": first["all"]["bpb"], "val/scored_tokens": first["all"]["scored_tokens"],
           "val/utf8_bytes": first["all"]["utf8_bytes"], **first["groups"]}
    for name, s in first["slices"].items():
        row.update({f"val/slices/{name}/{k}": v for k, v in s.items()})

    def compare(ref_row):
        metrics = tmp_path / "metrics.jsonl"
        metrics.write_text(json.dumps({"step": 39, "loss": 1.0}) + "\n" + json.dumps(ref_row) + "\n", encoding="utf-8")
        return run(tmp_path, art, monkeypatch, "--jsonl", str(jsonl), "--sources", str(sources),
                   "--reference-metrics", str(metrics), "--reference-step", "40",
                   weights=("--checkpoint", str(ckpt)))["result"]["reference"]

    same = compare(row)
    assert same["verdict"] == "PASS"
    assert [c["row"] for c in same["compare"][:5]] == ["ALL (pooled)", "three-group mean", "english", "code",
                                                       "indic mean"]
    assert all(c["bpb_pass"] for c in same["compare"] if c["kind"] in ("all", "group"))

    off = compare(dict(row, **{"val/bpb": row["val/bpb"] + 0.0015,
                               "val/groups/code_bpb": row["val/groups/code_bpb"] + 0.0015}))
    by = {c["row"]: c for c in off["compare"]}
    assert off["verdict"] == "FAIL"
    assert by["ALL (pooled)"]["bpb_pass"] is False  # 0.0015 > 0.001
    assert by["code"]["bpb_pass"] is True  # 0.0015 <= 0.002
