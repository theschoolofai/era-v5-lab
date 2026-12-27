"""#2047 part 2: --heldout-shards reads the held-out ids from shards written by the training shards' encoder.

On a dictionary run the training ids come from Team 1's unit encoder; tokenizer.json gives other ids (#1945), so
part 1 (#2086) refuses held-out text there. With --heldout-shards the trainer reads the same held-out documents as
shard-v1 validation shards, checked with Team 6's read_shards against the loader's tokenizer, dictionary, encoder and
EOS. The text file stays the scored set: its bytes are val/bpb's denominator, it gives the slices, and every shard
document must be one of its records, by id, with the record's byte count.

The stand-in dictionary has 31 ids of one byte each, and its shards merge text: "bbbb" (4 bytes) is 3 ids, so the
bytes the ids stand for (n_bytes, 3) differ from the text's (n_raw_bytes, 4), as a dictionary's would after
normalization.

    python -m pytest teams/05-architecture/tests/test_week2_heldout_shards.py -q
"""
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
import train_week2  # noqa: E402
from week2 import mixture_source  # noqa: E402
from week2.heldout_shards import HeldoutShardWindows  # noqa: E402
from test_mixture_source import BOS, PAD, StandInLoader, leak_summary  # noqa: E402
from test_week2_model import fixture  # noqa: E402

TOKENIZER, DICTIONARY, ENCODER, EOS = "a" * 64, "d" * 64, "e" * 64, 9
VOCAB = 31
TEXTS = [("doc-0", "bbbb", [3, 4, 5]), ("doc-1", "cc", [6, 7])]      # (id, text, the dictionary's ids)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_shard(folder, docs, sid="heldout-validation-000000", dictionary=DICTIONARY, encoder=ENCODER,
                n_bytes=None, n_raw_bytes=None):
    """One shard-v1 validation shard: docs = [(doc_id, ids)], each ended with EOS. n_bytes/n_raw_bytes: the
    docs.parquet columns (default: one byte per id, and the text's bytes from TEXTS)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tokens, starts = [], [0]
    for _, ids in docs:
        tokens += list(ids) + [EOS]
        starts.append(len(tokens))
    header = np.zeros(256, dtype="<i4")
    header[:3] = (20261025, 2, len(tokens))
    header[3:11] = np.frombuffer(bytes.fromhex(dictionary), dtype="<i4")
    (folder / f"{sid}.bin").write_bytes(header.tobytes() + np.array(tokens, dtype="<u4").tobytes())
    np.save(folder / f"{sid}.idx.npy", np.array(starts, dtype=np.int64))
    texts = {d: t for d, t, _ in TEXTS}
    columns = {
        "doc_id": [d for d, _ in docs],
        "n_tokens": np.diff(starts).tolist(),
        "n_bytes": n_bytes or [len(ids) for _, ids in docs],
        "n_raw_bytes": n_raw_bytes or [len(texts.get(d, "").encode("utf8")) for d, _ in docs],
    }
    pq.write_table(pa.table(columns), folder / f"{sid}.docs.parquet")
    manifest = {
        "schema_version": "shard-v1", "shard_id": sid, "pack_id": "heldout", "capability_lane": "heldout",
        "language": "mul", "split": "validation", "token_dtype": "uint32", "eos_token_id": EOS,
        "tokenizer_sha256": TOKENIZER, "dictionary_sha256": dictionary, "encoder_sha256": encoder,
        "token_count": len(tokens), "doc_count": len(docs), "payload_bytes": 1024 + 4 * len(tokens),
        "payload_uri": f"{sid}.bin", "payload_sha256": sha(folder / f"{sid}.bin"),
        "index_uri": f"{sid}.idx.npy", "index_sha256": sha(folder / f"{sid}.idx.npy"),
        "sample_metadata_uri": f"{sid}.docs.parquet", "sample_metadata_sha256": sha(folder / f"{sid}.docs.parquet"),
    }
    (folder / f"{sid}.json").write_text(json.dumps(manifest), encoding="utf8")
    return folder


def write_texts(path, docs=TEXTS):
    path.write_text("".join(json.dumps({"id": d, "text": t}) + "\n" for d, t, _ in docs), encoding="utf8")
    return path


class Artifacts:
    """The run's byte table: 31 ids of one byte each; text is never encoded on this path."""
    bos_id, pad_id, normalize_input = BOS, PAD, False
    lengths = np.ones(VOCAB, dtype=np.int16)

    def encode(self, text):
        raise AssertionError("the held-out text was encoded; --heldout-shards reads the ids from the shards")


PINS = {"tokenizer_sha256": TOKENIZER, "dictionary_sha256": DICTIONARY, "encoder_sha256": ENCODER, "eos_id": EOS}


class HeldoutShardWindowsTests(unittest.TestCase):
    def windows(self, root, seq_len=8, shard=None, texts=None, **pins):
        folder = shard or write_shard(root / "shards", [(d, ids) for d, _, ids in TEXTS])
        text = texts or write_texts(root / "heldout.jsonl")
        return HeldoutShardWindows(folder, text, Artifacts(), seq_len, start_id=EOS, **{**PINS, **pins})

    def test_the_windows_hold_the_shard_ids_and_the_bytes_of_the_text(self):
        with TemporaryDirectory() as temp:
            val = self.windows(Path(temp))
        self.assertEqual(val.windows, [([EOS, 3, 4], [3, 4, 5], [1, 1, 1]), ([EOS, 6], [6, 7], [1, 1])])
        self.assertEqual(val.raw_bytes, 6)                # "bbbb" + "cc": val/bpb's denominator, the text's bytes
        self.assertEqual(val.encoded_bytes, 5)            # the bytes the ids stand for (evaluate's conservation check)
        self.assertEqual((val.document_count, val.tokens), (2, 5))
        self.assertEqual(len(val.shards), 1)

    def test_a_long_document_carries_its_previous_id_into_the_next_window(self):
        with TemporaryDirectory() as temp:
            val = self.windows(Path(temp), seq_len=2)
        self.assertEqual(val.windows[:2], [([EOS, 3], [3, 4], [1, 1]), ([4], [5], [1])])

    def test_slices_come_from_the_sources_sidecar(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            sources = root / "sources.jsonl"
            sources.write_text("".join(json.dumps({"id": d, "slice": name, "text_sha256": hashlib.sha256(
                t.encode("utf8")).hexdigest()}) + "\n" for (d, t, _), name in zip(TEXTS, ("en", "hi"))), encoding="utf8")
            folder = write_shard(root / "shards", [(d, ids) for d, _, ids in TEXTS])
            val = HeldoutShardWindows(folder, write_texts(root / "heldout.jsonl"), Artifacts(), 8, start_id=EOS,
                                      sources_path=sources, **PINS)
        self.assertEqual(val.window_slices, ["en", "hi"])
        self.assertEqual(val.slice_raw_bytes, {"en": 4, "hi": 2})
        self.assertEqual(val.slice_encoded_bytes, {"en": 3, "hi": 2})

    def refused(self, why, **kwargs):
        with TemporaryDirectory() as temp, self.assertRaises((ValueError, FileNotFoundError)) as caught:
            root = Path(temp)
            shard = kwargs.pop("shard", None)
            self.windows(root, shard=shard(root) if shard else None, **kwargs)
        self.assertIn(why, str(caught.exception))

    def test_shards_of_another_dictionary_are_refused(self):
        self.refused("dictionary", dictionary_sha256="f" * 64)

    def test_shards_of_another_encoder_are_refused(self):
        self.refused("encoder", encoder_sha256="f" * 64)

    def test_shards_of_another_tokenizer_are_refused(self):
        self.refused("tokenizer_sha256", tokenizer_sha256="f" * 64)

    def test_a_record_missing_from_the_shards_is_refused(self):
        self.refused("doc-1", shard=lambda root: write_shard(root / "s", [("doc-0", [3, 4, 5])]))

    def test_a_shard_document_not_in_the_text_is_refused(self):
        self.refused("not in", shard=lambda root: write_shard(
            root / "s", [(d, ids) for d, _, ids in TEXTS] + [("doc-9", [2])]))

    def test_a_document_in_the_shards_twice_is_refused(self):
        self.refused("twice", shard=lambda root: write_shard(
            root / "s", [(d, ids) for d, _, ids in TEXTS] + [("doc-0", [3, 4, 5])]))

    def test_a_document_of_other_text_bytes_is_refused(self):
        self.refused("n_raw_bytes", shard=lambda root: write_shard(
            root / "s", [(d, ids) for d, _, ids in TEXTS], n_raw_bytes=[5, 2]))

    def test_ids_that_do_not_add_up_to_n_bytes_are_refused(self):
        self.refused("n_bytes", shard=lambda root: write_shard(
            root / "s", [(d, ids) for d, _, ids in TEXTS], n_bytes=[4, 2]))

    def test_an_id_outside_the_byte_table_is_refused(self):
        self.refused("byte table", shard=lambda root: write_shard(
            root / "s", [("doc-0", [3, 4, VOCAB]), ("doc-1", [6, 7])]))

    def test_changed_sample_metadata_is_refused(self):
        def tampered(root):
            folder = write_shard(root / "s", [(d, ids) for d, _, ids in TEXTS])
            pq.write_table(pa.table({"doc_id": ["doc-0", "doc-1"], "n_tokens": [4, 3], "n_bytes": [3, 2],
                                     "n_raw_bytes": [4, 2], "extra": [0, 0]}),
                           folder / "heldout-validation-000000.docs.parquet")
            return folder
        self.refused("docs.parquet sha256", shard=tampered)


class PinnedLoader(StandInLoader):
    """The stand-in loader, naming what made its training shards' ids, as MixtureLoader does."""
    bos = EOS
    dictionary_sha256, encoder_sha256, eos = DICTIONARY, ENCODER, EOS
    tables = {"en-a": SimpleNamespace(shards=[
        SimpleNamespace(shard_id=s.shard_id, payload_sha256=s.payload_sha256, manifest={"tokenizer_sha256": TOKENIZER})
        for s in StandInLoader.tables["en-a"].shards])}


class TrainerReadsHeldoutShardsTests(unittest.TestCase):
    """The trainer, with only the config, Artifacts and the loader replaced (test_week2_validation_start_token's way)."""

    def run_trainer(self, root, mixture=True, vocab=None, extra=()):
        cfg, byte_rows, _ = fixture()
        cfg["model"].update(ke_max_pos=byte_rows.shape[1], mtp_weight=0.0)
        cfg["run"]["pack"] = True
        lengths = np.ones(len(byte_rows), dtype=np.int16)
        if vocab is not None:                           # a dictionary's size: part 1's refusal applies to the text
            cfg["model"].update(vocab_size=vocab, head_mode="kas_v2", ke_max_pos=32)
            cfg["run"]["head_chunk"] = 64   # a dictionary run must set it (#2118)
            byte_rows, lengths = np.zeros((vocab, 32), dtype=np.uint8), np.ones(vocab, dtype=np.int16)
        encoded = []
        artifacts = SimpleNamespace(
            bytes=byte_rows, lengths=lengths, pos_dim=byte_rows.shape[1], bos_id=BOS, pad_id=PAD,
            encode=lambda text: encoded.append(text) or [2] * len(text), identity=lambda: {}, normalize_input=False,
        )
        val = write_texts(root / "heldout.jsonl")
        shards = write_shard(root / "shards", [(d, ids) for d, _, ids in TEXTS])
        leak = root / "leak_summary.json"
        leak.write_text(json.dumps(leak_summary(heldout=val.read_bytes(), dictionary=DICTIONARY)), encoding="utf8")
        argv = ["train_week2.py", "--config", "fixture.yaml", "--tokenizer", "fixture.json",
                "--byte-table", "fixture.npz", "--heldout-data", str(val), "--heldout-shards", str(shards),
                "--eval-batch-tokens", "64", "--smoke", "--smoke-steps", "1", "--smoke-batch-size", "2",
                "--no-checkpoint", "--out", str(root / "out"), *extra]
        if mixture:
            argv += ["--mixture-config", "mixture.yaml", "--leak-check", str(leak)]
        else:
            train = root / "train.jsonl"
            train.write_text('{"text":"aaaa"}\n', encoding="utf8")
            argv += ["--train-data", str(train)]
        with (
            patch.object(sys, "argv", argv),
            patch.object(train_week2, "load_runtime", return_value=cfg),
            patch.object(train_week2, "Artifacts", return_value=artifacts),
            patch.object(mixture_source, "load_loader", side_effect=lambda path, **kw: PinnedLoader(2, 8)),
            patch("sys.stderr", new_callable=io.StringIO) as err,
        ):
            try:
                train_week2.main()
                stopped = None
            except BaseException as e:
                stopped = e
        manifest = root / "out" / "manifest.json"
        return stopped, err.getvalue(), encoded, json.loads(manifest.read_text()) if manifest.exists() else None

    def test_a_mixture_run_scores_the_shard_ids_and_records_the_shards(self):
        with TemporaryDirectory() as temp:
            stopped, err, encoded, manifest = self.run_trainer(Path(temp))
        self.assertIsNone(stopped, err)
        self.assertEqual(encoded, [])                     # the held-out text was never encoded
        self.assertEqual(manifest["heldout_documents"], 2)
        self.assertEqual([s["shard_id"] for s in manifest["heldout_shards"]],
                         ["heldout-validation-000000"])

    def test_at_a_dictionary_vocabulary_the_shards_replace_the_refused_text(self):
        class Reached(Exception):
            pass

        def reader(*args, **kwargs):
            raise Reached(kwargs)

        with TemporaryDirectory() as temp, patch("week2.heldout_shards.HeldoutShardWindows", side_effect=reader):
            stopped, err, encoded, _ = self.run_trainer(Path(temp), vocab=1_287_967)
        self.assertIsInstance(stopped, Reached, err)      # past part 1's refusal, into the shard reader
        self.assertEqual(stopped.args[0]["dictionary_sha256"], DICTIONARY)
        self.assertEqual(stopped.args[0]["encoder_sha256"], ENCODER)
        self.assertEqual(encoded, [])

    def test_without_the_mixture_loader_the_shards_are_refused(self):
        with TemporaryDirectory() as temp:
            stopped, err, encoded, manifest = self.run_trainer(Path(temp), mixture=False)
        self.assertIsInstance(stopped, SystemExit)
        self.assertEqual(stopped.code, 2)
        self.assertIn("--heldout-shards needs --mixture-config", err)
        self.assertIsNone(manifest)


if __name__ == "__main__":
    unittest.main()
