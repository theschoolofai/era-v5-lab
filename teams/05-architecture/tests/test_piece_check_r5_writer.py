"""piece_check.py on a shard written by Data A's own R5 code (#1349), not a hand-made header.

The shard is written the way Team 1's shard_writer.finish() writes one: Team 6's write_shard() (header slots 0-2,
then zeros, then the tokens), then Team 1's stamp_tokenizer_sha() puts the tokenizer sha256 into slots 3-10.
piece_check must read it, agree with Team 1's verify_shards.header_sha(), and build the format's pieces from it.
A dictionary shard has the dictionary's sha256 there: piece_check and Team 6's loader must agree on it (#2025).

Until #1349 is on main, shard_writer has no stamp_tokenizer_sha and these tests skip with that reason.
Needs numpy, pyarrow, tokenizers and torch (shard_writer's imports); CPU only.
"""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

LAB = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab5" / "packed_rows"))
import piece_check  # noqa: E402

try:
    sys.path.insert(0, str(LAB / "teams" / "01-data-a" / "shards"))
    import shard_writer  # noqa: E402  (puts teams/06-performance on the path for dataio)
    import verify_shards  # noqa: E402
    from dataio.loader import open_shard  # noqa: E402
    from dataio.mixture.shards import read_shard  # noqa: E402
    from dataio.prepare_fineweb import write_shard  # noqa: E402
    MISSING = None if hasattr(shard_writer, "stamp_tokenizer_sha") else (
        "Data A's R5 (#1349) is not on this branch: shard_writer has no stamp_tokenizer_sha")
except ImportError as e:
    MISSING = f"Team 1's shard writer cannot be imported here ({e})"

EOS = piece_check.EOS
SHA = hashlib.sha256(b"a stand-in tokenizer.json").hexdigest()
DICTIONARY = hashlib.sha256(b"a stand-in dictionary").hexdigest()
DOCS = [[11, 12, EOS], [13, EOS], [14, 15, 16, 17, 18, EOS]]


def r5_shard(folder, manifest_sha=SHA):
    """A shard of DOCS as shard_writer.finish() writes it: G6 write_shard, then Team 1's R5 stamp."""
    path = Path(folder) / "xx-test-train-000000.bin"
    tokens = np.array([t for d in DOCS for t in d], dtype=np.int64)
    write_shard(path, tokens)
    shard_writer.stamp_tokenizer_sha(path, SHA)
    np.save(path.with_name(path.name[:-4] + ".idx.npy"), np.cumsum([0] + [len(d) for d in DOCS]).astype("<i8"))
    meta = {"token_count": len(tokens), "eos_token_id": EOS, "tokenizer_sha256": manifest_sha}
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf8")
    return path


@unittest.skipIf(MISSING, MISSING)
class PieceCheckOnTeam1R5Shard(unittest.TestCase):
    def test_team1_stamp_is_where_piece_check_reads_it(self):
        """Team 1's header_sha and piece_check's check_header read the same 32 bytes (slots 3-10)."""
        with TemporaryDirectory() as d:
            path = r5_shard(d)
            header = np.fromfile(path, dtype="<i4", count=256)
            self.assertEqual(verify_shards.SHA_SLOTS, slice(3, 11))
            self.assertEqual(verify_shards.header_sha(header), SHA)
            self.assertEqual(path.read_bytes()[12:44], bytes.fromhex(SHA))
            self.assertIsNone(piece_check.check_header(header, json.loads(path.with_suffix(".json").read_text())))

    def test_documents_read_back(self):
        """piece_check and Team 6's open_shard read the same tokens from the R5 shard."""
        with TemporaryDirectory() as d:
            path = r5_shard(d)
            tokens, offsets = piece_check.shard_documents(path)
            docs = [tokens[int(offsets[i]):int(offsets[i + 1])].tolist() for i in range(len(offsets) - 1)]
            self.assertEqual(docs, DOCS)
            self.assertEqual(len(open_shard(path)), int(offsets[-1]))
            del tokens          # a memmap: release the file before the folder is removed (Windows)

    def test_pieces_from_the_r5_shard(self):
        """The format's pieces of the long document, L = 4: EOS (the start token) first, the second piece starts with target 4."""
        lengths = np.arange(200)                 # stand-in byte lengths: token t has t bytes
        with TemporaryDirectory() as d:
            tokens, offsets = piece_check.shard_documents(r5_shard(d))
            doc = tokens[int(offsets[2]):int(offsets[3])].tolist()
            del tokens
        pieces = piece_check.format_pieces(doc, 4, lengths)
        self.assertEqual([p["targets"] for p in pieces], [[14, 15, 16, 17], [18, EOS]])
        self.assertEqual([p["input_ids"] for p in pieces], [[piece_check.START, 14, 15, 16], [17, 18]])
        self.assertEqual(pieces[1]["byte_lengths"], [18, 0])
        self.assertEqual(pieces[1]["pos_ids"], [0, 1])

    def test_manifest_disagreeing_with_the_stamp_is_refused(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as caught:
                piece_check.shard_documents(r5_shard(d, manifest_sha="0" * 64))
        self.assertIn("slots 3-10 hold tokenizer sha256", str(caught.exception))

    def test_team6_loader_and_piece_check_agree_on_dictionary_shards(self):
        """Both read a shard that holds its dictionary's sha256, and both refuse the tokenizer's sha256 or zeros there."""
        for stamp, accepted in ((DICTIONARY, True), (SHA, False), ("0" * 64, False)):
            with self.subTest(stamp=stamp[:8]), TemporaryDirectory() as d:
                path = r5_shard(d)
                shard_writer.stamp_tokenizer_sha(path, stamp)
                manifest, index = path.with_suffix(".json"), path.with_name(path.stem + ".idx.npy")
                manifest.write_text(json.dumps({
                    **json.loads(manifest.read_text()), "schema_version": "shard-v1", "shard_id": path.stem,
                    "dictionary_sha256": DICTIONARY, "encoder_sha256": "e" * 64, "token_dtype": "uint32",
                    "doc_count": len(DOCS), "payload_bytes": path.stat().st_size, "payload_uri": path.name,
                    "payload_sha256": verify_shards.sha256(path), "index_uri": index.name,
                    "index_sha256": verify_shards.sha256(index), "pack_id": "xx-test", "capability_lane": "english",
                    "language": "en", "split": "train"}), encoding="utf8")
                if accepted:
                    self.assertEqual(read_shard(manifest, SHA, EOS, dictionary_sha256=DICTIONARY).doc_count, len(DOCS))
                    self.assertEqual(len(piece_check.shard_documents(path)[1]), len(DOCS) + 1)
                else:
                    with self.assertRaisesRegex(ValueError, "header slots 3-10"):
                        read_shard(manifest, SHA, EOS, dictionary_sha256=DICTIONARY)
                    with self.assertRaisesRegex(SystemExit, "slots 3-10"):
                        piece_check.shard_documents(path)


if __name__ == "__main__":
    unittest.main()
