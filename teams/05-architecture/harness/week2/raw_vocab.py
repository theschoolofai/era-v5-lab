"""Strict raw tokenizer bytes, matching Team 4's public byte-table contract.

ByteLevel pieces are byte encodings, not standalone Unicode text. In particular,
decoding a single token can replace an incomplete UTF-8 sequence with U+FFFD.
Added tokens instead use their literal UTF-8 content, including special tokens.
"""

import numpy as np


class VocabHoleError(ValueError):
    """A vocabulary ID is absent or has no bytes; never substitute an empty row."""


def raw_token_bytes(spec, vocab_size, max_bytes=32, duplicates=None):
    """Return exact bytes in ID order without calling tokenizer.decode().

    The frozen p1536 tokenizer uses a ByteLevel BPE vocabulary. The inverse
    alphabet and added-token precedence follow teams/04-ke2/src/ke2/tokenizer.py.
    A missing or empty token raises VocabHoleError, as in Team 4's strict builder.
    Overlength tokens fail rather than being truncated to the codec's limit.

    duplicates maps an id whose row repeats an earlier row's bytes to that earlier
    id, as a dictionary's duplicate_rows.tsv lists them (#1510). A tokenizer.json
    holds one entry per string, so such an id has no entry of its own; its bytes
    are the earlier id's. A listed id that does have an entry is refused.
    """
    packed, lengths, starts = raw_token_byte_arrays(
        spec, vocab_size, max_bytes=max_bytes, duplicates=duplicates
    )
    return tuple(
        packed[int(starts[tid]) : int(starts[tid] + lengths[tid])].tobytes()
        for tid in range(vocab_size)
    )


def raw_token_byte_arrays(spec, vocab_size, max_bytes=32, duplicates=None):
    """Return packed uint8 bytes, per-ID lengths and per-ID start offsets.

    Repeated IDs alias the earlier row's start instead of appending duplicate bytes.
    The byte values are exact raw token bytes; ByteLevel decoding and added-token
    precedence match :func:`raw_token_bytes`.
    """
    duplicates = duplicates or {}
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = alphabet.copy()
    extra = 0
    for byte in range(256):
        if byte not in alphabet:
            alphabet.append(byte)
            chars.append(256 + extra)
            extra += 1
    inverse = {chr(char): byte for byte, char in zip(alphabet, chars)}
    pieces = {tid: piece for piece, tid in spec["model"]["vocab"].items()}
    added = {token["id"]: token["content"] for token in spec.get("added_tokens", [])}
    lengths = np.zeros(vocab_size, dtype=np.int64)
    starts = np.zeros(vocab_size, dtype=np.int64)
    packed = bytearray()
    for tid in range(vocab_size):
        if tid in duplicates:
            if tid in added or tid in pieces:
                raise ValueError(
                    f"token id {tid} is listed as a duplicate row but has its own tokenizer entry"
                )
            first = duplicates[tid]
            if not 0 <= first < tid:
                raise ValueError(f"token id {tid} is listed as repeating id {first}, which is not earlier")
            starts[tid] = starts[first]
            lengths[tid] = lengths[first]
            continue
        if tid in added:
            raw = added[tid].encode("utf8")
            if not raw:
                raise VocabHoleError(f"token id {tid} yields an empty byte string")
            if len(raw) > max_bytes:
                raise ValueError(f"Token ID {tid} has {len(raw)} bytes, exceeding limit {max_bytes}")
            starts[tid] = len(packed)
            lengths[tid] = len(raw)
            packed.extend(raw)
        elif tid in pieces:
            piece = pieces[tid]
            start = len(packed)
            try:
                packed.extend(inverse[char] for char in piece)
            except KeyError as error:
                raise ValueError(f"Token ID {tid} contains a non-ByteLevel character") from error
            length = len(packed) - start
            if not length:
                raise VocabHoleError(f"token id {tid} yields an empty byte string")
            if length > max_bytes:
                raise ValueError(f"Token ID {tid} has {length} bytes, exceeding limit {max_bytes}")
            starts[tid] = start
            lengths[tid] = length
        else:
            raise VocabHoleError(f"token id {tid} has no vocabulary entry (hole in id space)")
    return np.frombuffer(packed, dtype=np.uint8), lengths, starts
