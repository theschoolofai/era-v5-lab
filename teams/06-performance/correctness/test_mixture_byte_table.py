"""Plain byte table of the mixture loader: TSAI's gap 2 from KE2's real-shard run (G6, 7 Dec). CPU only, no download.

`byte_table: {folder, sha256, dictionary_manifest}` reads a dictionary's plain byte table (byte_table_lengths.u8,
byte_table_bytes.bin, byte_table_offsets.u32 and their byte_table.sha256, #1510) with Team 5's reader (#1528), and
ties it to the shards' dictionary: `sha256` pins byte_table.sha256, and the dictionary's MANIFEST.json must hash to
`shards.dictionary_sha256`, with vocab_size = the table's rows and eos_token_id = the shards' EOS.
Team 4's .npz form (p1536) is unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dataio.mixture import loader as ml
from dataio.mixture.config import manifest_digest
from test_mixture_loader import EOS_ID, Corpus, byte_lengths

V = 131072
FILES = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_manifest(path: Path, vocab_size=V, eos=EOS_ID, version="g6-test") -> str:
    """A dictionary MANIFEST.json with a correct dictionary_sha256 (#1510's digest rule); returns that sha."""
    m = {"dictionary_version": version, "vocab_size": vocab_size, "eos_token_id": eos, "files": {},
         "built_with_encoder_sha256": "e" * 64}
    m["dictionary_sha256"] = manifest_digest(m)
    path.write_text(json.dumps(m, indent=1))
    return m["dictionary_sha256"]


def write_table(folder: Path, lengths) -> str:
    """The three plain-table files (rows = the fixture's byte lengths, any bytes) and byte_table.sha256; returns the
    sha256 of byte_table.sha256 (the pin)."""
    folder.mkdir(parents=True, exist_ok=True)
    lengths = np.asarray(lengths, dtype=np.uint8)
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]).astype("<u4")
    data = np.random.default_rng(0).integers(0, 256, size=int(offsets[-1]), dtype=np.uint8).tobytes()
    blobs = dict(zip(FILES, (lengths.tobytes(), data, offsets.tobytes())))
    for name, blob in blobs.items():
        (folder / name).write_bytes(blob)
    listing = f"rows {len(lengths)}\n" + "".join(f"{_sha(blobs[n])}  {n}\n" for n in FILES)
    (folder / "byte_table.sha256").write_text(listing)
    return _sha(listing.encode())


def pin_corpus(c: Corpus, dictionary_sha256: str) -> None:
    """Make the fixture's shards name another dictionary, as the shard writer would: manifests and header slots."""
    for path in sorted(c.root.glob("*-*-[0-9]*.json")):
        m = json.loads(path.read_text())
        bin_path = c.root / f"{m['shard_id']}.bin"
        raw = bytearray(bin_path.read_bytes())
        raw[12:44] = bytes.fromhex(dictionary_sha256)
        bin_path.write_bytes(bytes(raw))
        path.write_text(json.dumps(dict(m, dictionary_sha256=dictionary_sha256, payload_sha256=_sha(bytes(raw)))))


@pytest.fixture
def plain(tmp_path):
    """A corpus pinned to a test dictionary, with that dictionary's manifest and plain byte table."""
    c = Corpus(tmp_path / "shards")
    dsha = write_manifest(tmp_path / "MANIFEST.json")
    pin_corpus(c, dsha)
    pin = write_table(tmp_path / "bt", byte_lengths(np.arange(V)))
    spec = {"folder": str(tmp_path / "bt"), "sha256": pin, "dictionary_manifest": str(tmp_path / "MANIFEST.json")}

    def config(**kw):
        cfg = c.config(**kw)
        cfg["shards"]["dictionary_sha256"] = dsha
        cfg["byte_table"] = dict(spec)
        return cfg

    return c, dsha, pin, config, tmp_path


def test_plain_table_gives_the_same_batches_as_the_npz(plain):
    c, dsha, pin, config, _ = plain
    folder = ml.MixtureLoader(config())
    npz_cfg = config()
    npz_cfg["byte_table"] = str(c.byte_table)                 # Team 4's .npz with the same lengths
    npz = ml.MixtureLoader(npz_cfg)
    for _ in range(3):
        assert np.array_equal(folder.next().numpy(), npz.next().numpy())
    bt = folder.header()["byte_table"]
    assert (bt["sha256"], bt["dictionary_sha256"], bt["rows"]) == (pin, dsha, V)
    assert folder.config_sha256 != npz.config_sha256           # the table is part of the run's identity


def test_pin_must_match_the_listing(plain):
    _, _, pin, config, tmp = plain
    cfg = config()
    cfg["byte_table"]["sha256"] = _sha(b"another listing")
    with pytest.raises(ValueError, match="byte_table.sha256 pins"):
        ml.MixtureLoader(cfg)


def test_files_must_match_the_listing(plain):
    _, _, _, config, tmp = plain
    path = tmp / "bt" / "byte_table_bytes.bin"
    raw = bytearray(path.read_bytes())
    raw[0] ^= 0xFF                                            # same size, one byte changed
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="byte_table_bytes.bin: sha256 .*, byte_table.sha256 says"):
        ml.MixtureLoader(config())


def test_offsets_must_agree_with_lengths(plain):
    """A listing that matches broken files: Team 5's reader still refuses the offsets."""
    _, _, _, config, tmp = plain
    lengths = byte_lengths(np.arange(V)).astype(np.uint8)
    pin = write_table(tmp / "bt", lengths)
    off = np.fromfile(tmp / "bt" / FILES[2], dtype="<u4")
    off[5] += 1
    off.tofile(tmp / "bt" / FILES[2])
    listing = f"rows {V}\n" + "".join(f"{_sha((tmp / 'bt' / n).read_bytes())}  {n}\n" for n in FILES)
    (tmp / "bt" / "byte_table.sha256").write_text(listing)
    cfg = config()
    cfg["byte_table"]["sha256"] = _sha(listing.encode())
    assert pin != cfg["byte_table"]["sha256"]
    with pytest.raises(ValueError, match="offsets do not agree"):
        ml.MixtureLoader(cfg)


def test_manifest_must_hash_to_its_dictionary_sha(plain):
    _, _, _, config, tmp = plain
    m = json.loads((tmp / "MANIFEST.json").read_text())
    (tmp / "MANIFEST.json").write_text(json.dumps(dict(m, vocab_size=V + 1)))   # body edited, sha kept
    with pytest.raises(ValueError, match="is not the sha256 of its body"):
        ml.MixtureLoader(config())


def test_table_of_another_dictionary_is_refused(plain):
    """A valid manifest and table of another dictionary, with the shards still on theirs."""
    _, dsha, _, config, tmp = plain
    other = write_manifest(tmp / "MANIFEST.json", version="another dictionary")
    assert other != dsha
    with pytest.raises(ValueError, match=f"dictionary {other}, the shards use {dsha}"):
        ml.MixtureLoader(config())


@pytest.mark.parametrize("field, value, match", [("vocab_size", V + 7, "the dictionary's vocab_size is"),
                                                  ("eos_token_id", EOS_ID + 1, "eos_token_id")])
def test_rows_and_eos_must_match_the_dictionary(plain, field, value, match):
    c, _, _, config, tmp = plain
    kw = {"vocab_size": V, "eos": EOS_ID, field.replace("eos_token_id", "eos"): value}
    dsha = write_manifest(tmp / "MANIFEST.json", **kw)
    pin_corpus(c, dsha)
    cfg = config()
    cfg["shards"]["dictionary_sha256"] = dsha
    with pytest.raises(ValueError, match=match):
        ml.MixtureLoader(cfg)


def test_byte_table_keys_are_required(plain):
    _, _, _, config, _ = plain
    for key in ("folder", "sha256", "dictionary_manifest"):
        cfg = config()
        cfg["byte_table"].pop(key)
        with pytest.raises(ValueError, match=rf"byte_table: missing \['{key}'\]"):
            ml.MixtureLoader(cfg)


def test_listing_format(plain):
    _, _, _, config, tmp = plain
    path = tmp / "bt" / "byte_table.sha256"
    good = path.read_text()
    for bad, match in ((good.replace("rows", "lines"), "first line must be 'rows <V>'"),
                       ("\n".join(good.splitlines()[:-1]) + "\n", r"no sha256 for \['byte_table_offsets.u32'\]"),
                       (good + good.splitlines()[1] + "\n", "once each")):
        path.write_text(bad)
        cfg = config()
        cfg["byte_table"]["sha256"] = _sha(bad.encode())
        with pytest.raises(ValueError, match=match):
            ml.MixtureLoader(cfg)


def test_without_tokenizers_the_error_names_it(plain, monkeypatch):
    """Team 5's artifacts.py imports tokenizers at the top. Without it the dictionary checks still run first, and the
    folder form then stops with a message naming tokenizers; the .npz form never imports Team 5's reader."""
    import builtins
    import sys
    c, dsha, _, config, tmp = plain
    real = builtins.__import__

    def no_tokenizers(name, *args, **kwargs):
        if name.split(".")[0] == "tokenizers":
            raise ModuleNotFoundError("No module named 'tokenizers'", name="tokenizers")
        return real(name, *args, **kwargs)

    for mod in [m for m in sys.modules if m == "tokenizers" or m.startswith(("tokenizers.", "harness.week2"))]:
        monkeypatch.delitem(sys.modules, mod)
    monkeypatch.setattr(builtins, "__import__", no_tokenizers)
    with pytest.raises(RuntimeError, match="needs 'tokenizers', which is not installed"):
        ml.MixtureLoader(config())
    other = write_manifest(tmp / "MANIFEST.json", version="another dictionary")
    with pytest.raises(ValueError, match=f"dictionary {other}, the shards use {dsha}"):
        ml.MixtureLoader(config())                            # refused before any import
    npz_cfg = config()
    npz_cfg["byte_table"] = str(c.byte_table)
    ml.MixtureLoader(npz_cfg).next()
