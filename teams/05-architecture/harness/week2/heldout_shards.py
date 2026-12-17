"""Held-out windows from shards written by the dictionary's encoder (#2047, part 2).

On a dictionary run the training shards come from Team 1's unit encoder. Encoding the held-out text with
tokenizer.json gives other ids (Team 9, #1945), so the trainer refuses that above 131,072 ids (#2086). This reads the
same held-out set as shards written by the training shards' encoder, and builds DocumentWindows' windows from their ids.

The shards are tied to the held-out text file, which keeps its role: the official sha256, the slices, the leak summary
and the train/held-out overlap check all stay on it. Each shard document must be one text record, by id, with
`n_raw_bytes` equal to the record's UTF-8 bytes, and every record must be there once. The ids' bytes from the run's
byte table must equal the document's `n_bytes`. The shards are read with Team 6's `read_shards`, the loader's own
checks, pinned to the run's dictionary, encoder and EOS.

The windows follow DocumentWindows for held-out text: the start token, then the document's ids without its final EOS,
cut every seq_len, a later window taking the previous id as context. Only the ids differ from the text path.
"""
import hashlib
from pathlib import Path
import sys

import numpy as np

from .data import DocumentWindows, read_texts

TEAM6 = Path(__file__).resolve().parents[3] / "06-performance"


def _read_shards(folder, *, tokenizer_sha256, eos_id, dictionary_sha256):
    if str(TEAM6) not in sys.path:
        sys.path.append(str(TEAM6))
    from dataio.mixture.shards import read_shards
    return read_shards([Path(folder)], tokenizer_sha256=tokenizer_sha256, eos_id=eos_id, split="validation",
                       verify="full", dictionary_sha256=dictionary_sha256)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class HeldoutShardWindows(DocumentWindows):
    """DocumentWindows' held-out windows, with ids read from the shards in `folder` instead of encoded from the text.

    tokenizer_sha256, dictionary_sha256, encoder_sha256 and eos_id are the training shards' (the mixture loader's),
    so the held-out ids come from the same encoder and dictionary as the ids the model trains on."""

    def __init__(self, folder, text_path, artifacts, seq_len, *, tokenizer_sha256, dictionary_sha256, encoder_sha256,
                 eos_id, sources_path=None, start_id=None):
        import pyarrow.parquet as pq
        from .scoring import source_slices

        shards = _read_shards(folder, tokenizer_sha256=tokenizer_sha256, eos_id=eos_id,
                              dictionary_sha256=dictionary_sha256)
        bad = sorted({s.encoder_sha256 for s in shards} - {encoder_sha256})
        if bad:
            raise ValueError(f"--heldout-shards: written by encoder {bad[0]}, the training shards by {encoder_sha256}")
        records = list(read_texts(text_path, require_ids=True, records=True))
        slices = source_slices(sources_path, records) if sources_path else [None] * len(records)

        by_id = {}
        for s in shards:
            meta_path = Path(s.bin_path).parent / s.manifest["sample_metadata_uri"]
            if _sha256(meta_path) != s.manifest.get("sample_metadata_sha256"):   # read_shards checks .bin and .idx only
                raise ValueError(f"--heldout-shards: {s.shard_id}: {meta_path.name} sha256 differs from its manifest")
            meta = pq.read_table(meta_path, columns=["doc_id", "n_bytes", "n_raw_bytes"]).to_pydict()
            if len(meta["doc_id"]) != s.doc_count:
                raise ValueError(f"--heldout-shards: {s.shard_id}: {len(meta['doc_id'])} metadata rows, "
                                 f"{s.doc_count} documents")
            tokens = np.memmap(s.bin_path, dtype="<u4", mode="r", offset=1024)
            index = np.load(s.idx_path, allow_pickle=False)
            for i, doc_id in enumerate(meta["doc_id"]):
                if doc_id in by_id:
                    raise ValueError(f"--heldout-shards: document {doc_id} is in the shards twice")
                by_id[doc_id] = (s.shard_id, np.asarray(tokens[index[i]:index[i + 1]]),
                                 int(meta["n_bytes"][i]), int(meta["n_raw_bytes"][i]))
        texts = {doc["id"] for doc in records}
        extra = sorted(set(by_id) - texts)
        if extra:
            raise ValueError(f"--heldout-shards: {len(extra)} documents are not in {Path(text_path).name} "
                             f"(first: {extra[0]})")

        first = artifacts.bos_id if start_id is None else start_id
        lengths = artifacts.lengths
        self.windows, self.window_slices = [], []
        self.raw_bytes = self.encoded_bytes = self.tokens = self.document_count = 0
        self.slice_raw_bytes, self.slice_encoded_bytes = {}, {}
        self.document_hashes = set()
        self.pad_id, self.seq_len = artifacts.pad_id, seq_len
        for doc, slice_name in zip(records, slices):
            if doc["id"] not in by_id:
                raise ValueError(f"--heldout-shards: document {doc['id']} of {Path(text_path).name} is in no shard")
            shard_id, ids, n_bytes, n_raw = by_id[doc["id"]]
            raw = len(doc["text"].encode("utf8"))
            if n_raw != raw:
                raise ValueError(f"--heldout-shards: {shard_id}: document {doc['id']} has n_raw_bytes {n_raw}, "
                                 f"the text has {raw} bytes")
            if int(ids.max()) >= len(lengths):
                raise ValueError(f"--heldout-shards: {shard_id}: document {doc['id']}: id {int(ids.max())} is not in "
                                 f"the byte table ({len(lengths):,} rows)")
            ids = [int(t) for t in ids[:-1]]                 # the final EOS is not scored, as for held-out text
            size = sum(int(lengths[t]) for t in ids)
            if size != n_bytes:
                raise ValueError(f"--heldout-shards: {shard_id}: document {doc['id']}: its ids are {size} bytes, "
                                 f"n_bytes says {n_bytes}")
            self.document_count += 1
            self.document_hashes.add(hashlib.sha256(doc["text"].encode("utf8")).hexdigest())
            self.raw_bytes += raw
            self.encoded_bytes += size
            self.tokens += len(ids)
            if slice_name is not None:
                self.slice_raw_bytes[slice_name] = self.slice_raw_bytes.get(slice_name, 0) + raw
                self.slice_encoded_bytes[slice_name] = self.slice_encoded_bytes.get(slice_name, 0) + size
            for start in range(0, len(ids), seq_len):
                target = ids[start:start + seq_len]
                previous = first if start == 0 else ids[start - 1]
                self.windows.append(([previous] + target[:-1], target, [int(lengths[t]) for t in target]))
                self.window_slices.append(slice_name)
        if not self.windows or not self.raw_bytes:
            raise ValueError("--heldout-shards: empty held-out set")
        self.shards = [{"shard_id": s.shard_id, "payload_sha256": s.payload_sha256,
                        "index_sha256": s.manifest.get("index_sha256"),
                        "sample_metadata_sha256": s.manifest.get("sample_metadata_sha256")} for s in shards]
