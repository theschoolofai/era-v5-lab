"""val_bpb.py on a vocabulary of the production size (Lab 6: p1536's 131,072 ids + a top-1M dictionary + 12 more ids).

KE2's top-1M dictionary and encoder are not public yet, so the dictionary here is synthetic, in #1445's layout: p1536's
131,072 ids first (its reserved block 130,725-131,071 and the EOS 130,822 stay where they are), then the dictionary ids,
then the extra ids at the end. Its units join the end of one word, a space and the start of the next, so they cross the
tokenizer's word boundaries as joined units do; filler units bring the dictionary to its full size.

Everything under val_bpb.py is the real code, nothing is monkeypatched in the first test: Team 5's Artifacts checks every
row of the byte table against the tokenizer.json, the KAS model is built from the table, and its unigram prior comes from a
counts file of the same size (model.kas_prior). The shards are encoded with a greedy longest match over the whole table,
standing in for the production encoder, so dictionary ids really are scored.

  python -m pytest -q teams/09-evaluation/val_bpb/tests/test_val_bpb_vocab1m.py
  python teams/09-evaluation/val_bpb/tests/test_val_bpb_vocab1m.py <folder>   (writes the inputs, for a run by hand)

Settings (environment): VAL_BPB_TEST_VOCAB, the vocabulary size (default 1,131,084), and VAL_BPB_TEST_EXTRA, the extra ids
at the end (default 12; 0 gives #1445's 1,131,072). The rest is the dictionary. CPU only: about 1 minute and 2.2 GiB
on an 8-core laptop CPU.
"""
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import val_bpb  # noqa: E402
from test_val_bpb import EOS, REPO, TEXTS, TINY, write_packs, write_shards  # noqa: E402

BASE = val_bpb.P1536_VOCAB
VOCAB = int(os.environ.get("VAL_BPB_TEST_VOCAB", 1_131_084))
EXTRA = int(os.environ.get("VAL_BPB_TEST_EXTRA", 12))
DICTIONARY = VOCAB - BASE - EXTRA
POS = 32
BATCH = ["--max-batch-tokens", "64"]  # keeps the exact head's logits near 64 x VOCAB floats on a CPU


def byte_level():
    """GPT-2's byte-to-character map, the inverse of Team 5's raw_vocab alphabet."""
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = alphabet.copy(), 0
    for b in range(256):
        if b not in alphabet:
            alphabet.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(alphabet, chars)}


def joined_units(known: set) -> list:
    """Units across word boundaries: the last a characters of a word, the space and the first b of the next."""
    units, seen = [], set()
    for texts in TEXTS.values():
        for text in texts:
            for p, ch in enumerate(text):
                if ch != " " or p == 0 or text[p - 1].isspace():
                    continue
                for a, b in ((1, 2), (2, 3), (3, 1), (2, 1), (4, 4)):
                    raw = text[max(0, p - a):p + 1 + b].encode("utf-8")
                    if 3 <= len(raw) <= POS and raw not in known and raw not in seen:
                        seen.add(raw)
                        units.append(raw)
    return units


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(root: Path) -> SimpleNamespace:
    """The synthetic production tokenizer.json, raw byte table, unigram counts and model config, written under root."""
    import numpy as np

    if DICTIONARY < 1:
        raise ValueError(f"VAL_BPB_TEST_VOCAB {VOCAB} leaves no dictionary above p1536 and {EXTRA} extra ids")
    with np.load(REPO / val_bpb.BYTE_TABLE, allow_pickle=False) as z:
        base_bytes, base_lengths = z["bytes"], z["lengths"]
    spec = json.loads((REPO / "teams/03-tokenizer/release/tokenizer.json").read_text(encoding="utf-8"))
    added = {t["id"] for t in spec["added_tokens"]}
    known = {base_bytes[i, : int(base_lengths[i])].tobytes() for i in range(BASE)}

    units = joined_units(known)[:DICTIONARY]
    n_joined = len(units)
    k = 0
    while len(units) < DICTIONARY:
        raw = f"~u{k:07d}~".encode()
        k += 1
        if raw not in known:
            units.append(raw)
    extras = [f"<|extra_{i:02d}|>".encode() for i in range(EXTRA)]

    rows = np.zeros((VOCAB, POS), dtype=np.uint8)
    lengths = np.zeros(VOCAB, dtype=np.int16)
    rows[:BASE], lengths[:BASE] = base_bytes, base_lengths
    for i, raw in enumerate(units + extras, BASE):
        rows[i, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        lengths[i] = len(raw)

    to_char = byte_level()
    vocab = spec["model"]["vocab"]
    for i, raw in enumerate(units, BASE):
        vocab["".join(to_char[b] for b in raw)] = i
    for i, raw in enumerate(extras, BASE + DICTIONARY):
        spec["added_tokens"].append({"id": i, "content": raw.decode(), "single_word": False, "lstrip": False,
                                     "rstrip": False, "normalized": False, "special": True})
        vocab[raw.decode()] = i
    tokenizer = root / "tokenizer.json"
    tokenizer.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8", newline="\n")
    tok_sha = sha256_bytes(tokenizer.read_bytes())

    table = root / "raw_table.npz"
    write_table(table, rows, lengths, tok_sha)

    specials = sorted(added) + list(range(BASE + DICTIONARY, VOCAB))
    counts = {"tokenizer_sha256": tok_sha, "vocab_size": VOCAB, "total": [1] * VOCAB, "eos_id": EOS,
              "special_ids": specials,
              "summary": {"tokens": VOCAB, "ids_seen": VOCAB, "ids_zero": 0, "special_ids_seen": len(specials), "docs": 1},
              "sources": {"synthetic": {"sha256": "0" * 64, "bytes": 0, "docs": 1, "tokens": VOCAB}}}
    counts_path = root / "counts.json"
    counts_path.write_text(json.dumps(counts), encoding="utf-8", newline="\n")
    prior = {"path": str(counts_path), "sha256": sha256_bytes(counts_path.read_bytes()), "tokenizer_sha256": tok_sha}

    config = root / "config.json"
    config.write_text(json.dumps({"config": {"model": {**TINY, "vocab_size": VOCAB, "kas_prior": prior}}}), encoding="utf-8")
    no_prior = root / "config_no_prior.json"
    no_prior.write_text(json.dumps({"config": {"model": {**TINY, "vocab_size": VOCAB}}}), encoding="utf-8")

    reserved = set(added) | set(range(BASE + DICTIONARY, VOCAB))
    encoder = GreedyEncoder(rows, lengths, reserved, tok_sha)
    return SimpleNamespace(root=root, tokenizer=tokenizer, tokenizer_sha=tok_sha, table=table, config=config,
                           no_prior=no_prior, rows=rows, lengths=lengths, encoder=encoder, joined=n_joined)


def write_table(path: Path, rows, lengths, tok_sha: str):
    """Team 4's format-v2 raw table, with the content hash Team 5's Artifacts recomputes."""
    import numpy as np

    h = hashlib.sha256(f"ke2-table-v2|raw|{POS}|".encode())
    h.update(np.ascontiguousarray(rows).tobytes())
    h.update(np.ascontiguousarray(lengths).tobytes())
    np.savez(path, bytes=rows, lengths=lengths, pos_dim=np.int64(POS), kind=np.str_("raw"),
             format_version=np.int64(2), tokenizer_sha256=np.str_(tok_sha), table_sha256=np.str_(h.hexdigest()),
             n_truncated=np.int64(0), n_empty_rows=np.int64(0))


class GreedyEncoder:
    """Stands in for the production encoder: greedy longest match over every ordinary row, dictionary units included."""

    def __init__(self, rows, lengths, reserved, tok_sha):
        self.tokenizer_sha = tok_sha
        self.lookup = {}
        for i in range(len(lengths)):
            if i not in reserved:
                self.lookup.setdefault(rows[i, : int(lengths[i])].tobytes(), i)

    def encode(self, text):
        raw, ids, i = text.encode("utf-8"), [], 0
        while i < len(raw):
            for n in range(min(POS, len(raw) - i), 0, -1):
                t = self.lookup.get(raw[i:i + n])
                if t is not None:
                    ids.append(t)
                    i += n
                    break
            else:
                raise ValueError(f"byte {raw[i]} has no row")
        return ids


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    pytest.importorskip("torch")
    b = build(tmp_path_factory.mktemp("vocab"))
    b.shards = b.root / "shards"
    write_shards(b.shards, b.encoder)
    return b


@pytest.fixture(scope="module")
def loaded(big):
    """Team 5's Artifacts for the synthetic tokenizer and table, loaded once through val_bpb's own loader."""
    a = SimpleNamespace(tokenizer=big.tokenizer, byte_table=big.table, tokenizer_sha256=big.tokenizer_sha)
    return val_bpb.load_artifacts(val_bpb.Team5(REPO), a, {"vocab_size": VOCAB})


def run(tmp_path, big, *args, config=None, table=None):
    out = tmp_path / f"out{len(list(tmp_path.glob('out*')))}"
    val_bpb.main([*args, "--repo", str(REPO), "--model-config", str(config or big.config), "--tokenizer", str(big.tokenizer),
                  "--tokenizer-sha256", big.tokenizer_sha, "--byte-table", str(table or big.table), "--random-init",
                  "--out", str(out)])
    return json.loads((out / "val_bpb.json").read_text(encoding="utf-8")), (out / "val_bpb.md").read_text(encoding="utf-8")


def cached(monkeypatch, loaded):
    monkeypatch.setattr(val_bpb, "load_artifacts", lambda t5, a, m: loaded)


def expected_counts(big):
    ids = {pack: [big.encoder.encode(t) for t in texts] for pack, texts in TEXTS.items()}
    raw = {pack: sum(len(t.encode("utf-8")) for t in texts) for pack, texts in TEXTS.items()}
    return ids, raw


def test_the_synthetic_vocabulary_has_the_production_layout(big):
    assert len(big.lengths) == VOCAB and big.rows.shape == (VOCAB, POS)
    assert big.joined > 50  # units the test texts really use, before the filler
    assert int(big.lengths.min()) >= 1 and int(big.lengths.max()) <= POS
    ids, _ = expected_counts(big)
    used = [t for docs in ids.values() for doc in docs for t in doc]
    assert sum(t >= BASE for t in used) > 0, "the encoder used no dictionary id"
    for pack, docs in ids.items():
        assert any(t >= BASE for doc in docs for t in doc), f"{pack}: no dictionary id"


def test_shards_score_dictionary_ids_with_the_stored_bytes(tmp_path, big):
    """The real loading path, nothing patched: bytes are n_raw_bytes, every text id plus one EOS per doc is scored."""
    doc, md = run(tmp_path, big, "--shards", str(big.shards), *BATCH)
    ids, raw = expected_counts(big)
    h, res = doc["header"], doc["result"]
    assert h["vocab_size"] == VOCAB and h["max_batch_tokens"] == 64 and h["rule"] == "production"
    for row in res["packs"]:
        pack = row["pack"]
        assert row["utf8_bytes"] == raw[pack]
        assert row["scored_tokens"] == sum(len(d) + 1 for d in ids[pack])
        assert row["ids_above_p1536"] == sum(t >= BASE for d in ids[pack] for t in d) > 0
        assert math.isfinite(row["bpb"]) and row["bpb"] > 0
    assert res["all"]["ids_above_p1536"] == sum(r["ids_above_p1536"] for r in res["packs"])
    assert f"vocabulary {VOCAB:,} ids" in md


def test_lab_rule_scores_one_token_fewer_per_doc_on_the_same_bytes(tmp_path, big, monkeypatch, loaded):
    cached(monkeypatch, loaded)
    prod, _ = run(tmp_path, big, "--shards", str(big.shards), *BATCH)
    lab, _ = run(tmp_path, big, "--shards", str(big.shards), "--rule", "lab", *BATCH)
    for p, l in zip(prod["result"]["packs"], lab["result"]["packs"]):
        assert l["utf8_bytes"] == p["utf8_bytes"]
        assert l["scored_tokens"] == p["scored_tokens"] - p["docs"]
        assert l["ids_above_p1536"] == p["ids_above_p1536"]


def test_batch_size_does_not_change_the_bits(tmp_path, big, monkeypatch, loaded):
    cached(monkeypatch, loaded)
    small, _ = run(tmp_path, big, "--shards", str(big.shards), "--max-batch-tokens", "16")
    large, _ = run(tmp_path, big, "--shards", str(big.shards), "--max-batch-tokens", "256")
    assert small["header"]["max_batch_tokens"] == 16 and large["header"]["max_batch_tokens"] == 256
    for s, l in zip(small["result"]["packs"], large["result"]["packs"]):
        assert s["scored_tokens"] == l["scored_tokens"]
        assert s["bits"] == pytest.approx(l["bits"], rel=1e-6)


def test_an_id_beyond_the_table_is_named(tmp_path, big, monkeypatch, loaded):
    cached(monkeypatch, loaded)

    class Beyond:
        tokenizer_sha = big.tokenizer_sha

        def encode(self, text):
            return big.encoder.encode(text) + [VOCAB]  # one id past the last row

    shards = tmp_path / "beyond"
    write_shards(shards, Beyond(), texts_by_pack={"en-dclm": TEXTS["en-dclm"]})
    with pytest.raises(ValueError, match=f"token id {VOCAB} is not below the table's {VOCAB:,} rows"):
        run(tmp_path, big, "--shards", str(shards), *BATCH)


def test_a_wrong_byte_in_a_dictionary_row_stops_the_run(tmp_path, big):
    """Team 5's Artifacts compares every table row with the tokenizer.json: a bad dictionary row is refused, not scored."""
    rows = big.rows.copy()
    rows[BASE + 5, 0] ^= 0x01
    bad = tmp_path / "bad_table.npz"
    write_table(bad, rows, big.lengths, big.tokenizer_sha)
    with pytest.raises(ValueError, match=f"row mismatch at ID {BASE + 5}"):
        run(tmp_path, big, "--shards", str(big.shards), *BATCH, table=bad)


def test_a_model_of_another_vocabulary_needs_its_own_unigram_prior(tmp_path, big):
    with pytest.raises(SystemExit, match="model.kas_prior"):
        run(tmp_path, big, "--shards", str(big.shards), *BATCH, config=big.no_prior)


def test_text_mode_refuses_a_tokenizer_that_gives_no_dictionary_ids(tmp_path, big, monkeypatch, loaded):
    """The HF tokenizer.json cannot reach the joined units (no merges lead to them), so text would be scored in a
    segmentation the model never saw. val_bpb stops and points to production-encoded shards."""
    cached(monkeypatch, loaded)
    write_packs(tmp_path)
    with pytest.raises(SystemExit, match="does not encode as the production encoder does. Score production-encoded"):
        run(tmp_path, big, "--packs", str(tmp_path / "Cap1-packs"), *BATCH)


if __name__ == "__main__":  # write the synthetic inputs, for a run of val_bpb.py by hand (logs/vocab1m_cpu.log)
    if len(sys.argv) != 2:
        sys.exit("usage: python test_val_bpb_vocab1m.py <empty folder>")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    made = build(out)
    write_shards(out / "shards", made.encoder)
    print(f"vocabulary {VOCAB:,} ids (dictionary {DICTIONARY:,}, extra {EXTRA}); in {out.name}: tokenizer.json "
          f"(sha256 {made.tokenizer_sha}), raw_table.npz, counts.json, config.json, shards/")
