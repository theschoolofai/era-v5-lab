"""piece_check.py reads G1 shards written before and after Data A's R5 (tokenizer sha256 in header slots 3-10), and
dictionary shards (#2025: the dictionary's sha256 there, and its plain byte table).

CPU only, tiny fake shards: a .bin (256-slot int32 header + uint32 tokens), its .json manifest and .idx.npy offsets.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab5" / "packed_rows"))
import piece_check  # noqa: E402

EOS = piece_check.EOS
SHA = hashlib.sha256(b"a stand-in tokenizer.json").hexdigest()
DICTIONARY = hashlib.sha256(b"a stand-in dictionary").hexdigest()
DOCS = [[11, 12, EOS], [13, EOS], [14, 15, 16, EOS]]
NEW_ID = 131_090                     # an id the dictionary adds: not in the p1536 table (131,072 rows)
DICTIONARY_DOCS = [[11, 12, EOS], [13, NEW_ID, 14, EOS]]


def write_shard(folder, sha_in_header=None, manifest_sha=None, slot=None, dictionary=None, docs=DOCS):
    """A two-file shard of docs; sha_in_header goes into slots 3-10, slot=(i, v) sets one more header slot."""
    tokens = np.array([t for d in docs for t in d], dtype="<u4")
    header = np.zeros(256, dtype="<i4")
    header[:3] = [20261025, 2, len(tokens)]
    if sha_in_header is not None:
        header[3:11] = np.frombuffer(bytes.fromhex(sha_in_header), dtype="<i4")
    if slot is not None:
        header[slot[0]] = slot[1]
    path = Path(folder) / "xx-test-train-000000.bin"
    path.write_bytes(header.tobytes() + tokens.tobytes())
    meta = {"token_count": len(tokens), "eos_token_id": EOS}
    if manifest_sha is not None:
        meta["tokenizer_sha256"] = manifest_sha
    if dictionary is not None:
        meta["dictionary_sha256"] = dictionary
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")
    np.save(path.with_name(path.name[:-4] + ".idx.npy"), np.cumsum([0] + [len(d) for d in docs]).astype(np.int64))
    return path


def dictionary_shard(folder, sha_in_header=DICTIONARY, docs=DICTIONARY_DOCS):
    return write_shard(folder, sha_in_header, manifest_sha=SHA, dictionary=DICTIONARY, docs=docs)


def plain_table(folder, rows=131_100):
    """A plain byte table folder (#1510's three files and byte_table.sha256): (its path, the row lengths, its pin)."""
    folder = Path(folder) / "byte_table"
    folder.mkdir()
    lengths = (np.arange(rows) % 7 + 1).astype(np.uint8)
    files = {"byte_table_lengths.u8": lengths.tobytes(), "byte_table_bytes.bin": b"a" * int(lengths.sum()),
             "byte_table_offsets.u32": np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]).astype("<u4").tobytes()}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    listing = f"rows {rows}\n" + "".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in files.items())
    (folder / "byte_table.sha256").write_bytes(listing.encode("ascii"))
    return folder, lengths, hashlib.sha256(listing.encode("ascii")).hexdigest()


def npz_table(folder, tokenizer=SHA):
    """Team 4's .npz with the p1536 row count; the lengths are the plain table's."""
    path = Path(folder) / f"{tokenizer[:8]}.npz"
    np.savez(path, bytes=np.zeros((131_072, 1), np.uint8), lengths=np.arange(131_072) % 7 + 1, tokenizer_sha256=tokenizer)
    return path


def run(*args):
    """piece_check.main() with these arguments: (exit code or message, stdout)."""
    out = io.StringIO()
    with mock.patch.object(sys, "argv", ["piece_check.py", *map(str, args)]), contextlib.redirect_stdout(out):
        try:
            piece_check.main()
            code = 0
        except SystemExit as e:
            code = e.code or 0
    return code, out.getvalue()


class HeaderAcrossR5(unittest.TestCase):
    def read(self, **kw):
        with TemporaryDirectory() as d:
            tokens, offsets = piece_check.shard_documents(write_shard(d, **kw))
            docs = [tokens[int(offsets[i]):int(offsets[i + 1])].tolist() for i in range(len(offsets) - 1)]
            del tokens          # a memmap: release the file before the folder is removed (Windows)
            return docs

    def refused(self, **kw):
        with TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as caught:
                piece_check.shard_documents(write_shard(d, **kw))
            return str(caught.exception)

    def test_pre_r5_zeros_pass(self):
        """corpus-v1 / sample-1pct: slots 3-10 zero, no sha in the manifest."""
        self.assertEqual(self.read(), DOCS)

    def test_zeros_pass_with_a_manifest_sha(self):
        """An older shard whose manifest gained tokenizer_sha256 still reads (zeros are accepted)."""
        self.assertEqual(self.read(manifest_sha=SHA), DOCS)

    def test_r5_sha_matching_the_manifest_passes(self):
        self.assertEqual(self.read(sha_in_header=SHA, manifest_sha=SHA), DOCS)

    def test_sha_byte_layout(self):
        """Slots 3-10 are the 32 raw sha256 bytes, read back as Aneesha's header[3:11].astype('<i4').tobytes().hex()."""
        with TemporaryDirectory() as d:
            raw = write_shard(d, sha_in_header=SHA, manifest_sha=SHA).read_bytes()
        self.assertEqual(raw[12:44].hex(), SHA)

    def test_wrong_sha_fails(self):
        other = hashlib.sha256(b"another tokenizer").hexdigest()
        self.assertIn("slots 3-10", self.refused(sha_in_header=other, manifest_sha=SHA))

    def test_sha_in_header_without_one_in_the_manifest_fails(self):
        self.assertIn("slots 3-10", self.refused(sha_in_header=SHA))

    def test_nonzero_slot_11_fails(self):
        self.assertIn("slot 11", self.refused(sha_in_header=SHA, manifest_sha=SHA, slot=(11, 1)))

    def test_nonzero_last_slot_fails(self):
        self.assertIn("slot 255", self.refused(slot=(255, 7)))

    def test_slots_0_to_2_still_checked(self):
        self.assertIn("slots 0-2", self.refused(slot=(1, 3)))   # version 3
        self.assertIn("slots 0-2", self.refused(slot=(2, 99)))  # token count not the manifest's

    def test_a_dictionary_shard_needs_its_dictionary_in_the_header(self):
        """The loader's rule (Team 6's read_shard, #1547): not zeros, and not the tokenizer's sha256."""
        self.assertEqual(self.read(sha_in_header=DICTIONARY, manifest_sha=SHA, dictionary=DICTIONARY), DOCS)
        self.assertIn("slots 3-10 are zero", self.refused(manifest_sha=SHA, dictionary=DICTIONARY))
        self.assertIn(f"slots 3-10 hold dictionary sha256 {SHA}",
                      self.refused(sha_in_header=SHA, manifest_sha=SHA, dictionary=DICTIONARY))
        self.assertIn("slots 3-10 hold tokenizer sha256", self.refused(sha_in_header=DICTIONARY, manifest_sha=SHA))


class DictionaryTable(unittest.TestCase):
    """--byte-table on dictionary shards (#2025)."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.shard = dictionary_shard(self.dir)
        self.folder, self.lengths, pin = plain_table(self.dir)
        self.pin({DICTIONARY: {"byte_table_sha256": pin, "rows": len(self.lengths)}})

    def pin(self, pins):
        path = self.dir / "pins.json"
        path.write_text(json.dumps({"_note": "test", **pins}), encoding="utf8")
        patch = mock.patch.object(piece_check, "PINS", path)
        patch.start()
        self.addCleanup(patch.stop)

    def pieces(self, change=None):
        """Pieces of both documents as a loader writes them, by hand from the format; change=(field, i, v) breaks piece 1."""
        rows = [dict(doc=n, piece=0, input_ids=[EOS, *doc[:-1]], targets=list(doc), pos_ids=list(range(len(doc))),
                     byte_lengths=[*(int(self.lengths[t]) for t in doc[:-1]), 0]) for n, doc in enumerate(DICTIONARY_DOCS)]
        if change:
            rows[1][change[0]][change[1]] = change[2]
        path = self.dir / "theirs.json"
        path.write_text(json.dumps(rows), encoding="utf8")
        return path

    def check(self, table, *extra, shard=None, pieces=None):
        return run("--shard", shard or self.shard, "--byte-table", table, "--check", pieces or self.pieces(), *extra)

    def test_a_loaders_pieces_are_checked_with_the_plain_table(self):
        self.assertEqual(self.check(self.folder), (0, "document 0: matches\ndocument 1: matches\n"))
        code, out = self.check(self.folder, pieces=self.pieces(("byte_lengths", 1, 99)))
        self.assertEqual(code, 1)
        self.assertIn(f"document 1: piece 0, byte_lengths: differs at position 1 (format {self.lengths[NEW_ID]}, other 99", out)

    def test_the_p1536_table_serves_only_ids_it_has(self):
        table = npz_table(self.dir)
        self.assertIn(f"document 1: id {NEW_ID} is not in the byte table (131072 rows); give the dictionary's plain",
                      self.check(table)[0])
        self.assertEqual(run("--shard", self.shard, "--byte-table", table, "--docs", 0, "--out", self.dir / "o.json")[0], 0)

    def test_another_table_is_refused(self):
        other = hashlib.sha256(b"another tokenizer").hexdigest()
        self.assertIn(f"byte table of tokenizer {other}", self.check(npz_table(self.dir, other))[0])
        (self.folder / "byte_table_lengths.u8").write_bytes(self.lengths[::-1].tobytes())
        self.assertIn("byte_table_lengths.u8: its sha256", self.check(self.folder)[0])
        self.pin({DICTIONARY: {"byte_table_sha256": "a" * 64, "rows": len(self.lengths)}})
        self.assertIn("is not the pin", self.check(self.folder)[0])
        self.pin({})
        self.assertIn("has no byte table pin", self.check(self.folder)[0])

    def test_a_folder_needs_a_dictionary_shard(self):
        (self.dir / "old").mkdir()
        old = write_shard(self.dir / "old", sha_in_header=SHA, manifest_sha=SHA)
        self.assertIn("names no dictionary", self.check(self.folder, shard=old)[0])

    def test_nothing_to_check_is_not_a_pass(self):
        (self.dir / "none.json").write_text("[]", encoding="utf8")
        self.assertIn("no pieces to check", self.check(self.folder, pieces=self.dir / "none.json")[0])

    def test_against_reader_is_refused(self):
        code, _ = run("--shard", self.shard, "--byte-table", self.folder, "--tokenizer", "t.json", "--against-reader")
        self.assertIn("no dictionary encoder", code)


if __name__ == "__main__":
    unittest.main()
