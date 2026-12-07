"""The production SFT codec (PT-001): the final dictionary's unit encoder with the structural splicer, persisted SFT records, and their reader.

convert.convert(..., codec=NativeCodec) encodes rendered chats through this instead of tokenizers.Tokenizer.from_file (the legacy path,
still available with --tokenizer and kept separate). A record holds, together, what training needs: input_ids, the loss mask, the turn
boundaries (token offsets, role, ORIGINAL source turn index, whether the turn is a target) and the codec provenance.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
SCHEMA = "sft-record-v1"
CONTRACT = "structural-segments-v1"      # chat-format/splice_encode.py: ids do not depend on which turns are targets


def _splicer_module():
    path = str(TEAM / "chat-format")
    if path not in sys.path:
        sys.path.insert(0, path)
    import splice_encode
    return splice_encode


class TurnMismatch(ValueError):
    """The rendered text has a different number of turns than the source messages plus render's own effort system turn."""
    skip_reason = "rendered turns do not match the source messages"


@dataclass
class NativeEncoding:
    ids: list
    mask: list
    turns: list


class NativeCodec:
    def __init__(self, splicer, provenance: dict):
        self.splicer, self.provenance = splicer, dict(provenance, contract=CONTRACT)
        self.markers = splicer.markers

    @classmethod
    def from_encoder(cls, encode_fn, markers: dict, decode_rows=None, provenance: dict | None = None) -> "NativeCodec":
        se = _splicer_module()
        return cls(se.ChatSplicer(encode_fn, markers, decode_rows), provenance or {})

    @classmethod
    def from_dirs(cls, dictionary_dir: str, encoder: str, threads: int = 2) -> "NativeCodec":
        """The final dictionary folder (MANIFEST.json, tokenizer_p1536.json) and the encoder binary; sha256 pins are read into the provenance."""
        pipe = str(TEAM.parent / "01-data-a" / "pipeline")
        if pipe not in sys.path:
            sys.path.insert(0, pipe)
        from tokenize_stage import Dictionary, UnitTokenizer   # ImportError when the pipeline is absent: the caller decides
        d = Path(dictionary_dir)
        tok = UnitTokenizer(Dictionary(str(d), verify=False), threads=threads, binary=str(encoder), eos=False, rt_check=False)
        se = _splicer_module()
        markers = se.load_marker_ids(d / "tokenizer_p1536.json")
        manifest = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
        prov = {"dictionary_sha256": manifest.get("dictionary_sha256"), "dictionary_version": manifest.get("dictionary_version"),
                "encoder_sha256": hashlib.sha256(Path(encoder).read_bytes()).hexdigest(),
                "p1536_tokenizer_sha256": hashlib.sha256((d / "tokenizer_p1536.json").read_bytes()).hexdigest()}
        return cls(se.ChatSplicer(lambda ts: [x.ids for x in tok.encode_batch(list(ts))], markers, decode_rows=tok.decode), prov)

    def count(self, text: str) -> int:
        return len(self.splicer.encode(text))

    def count_many(self, texts) -> list[int]:
        return [len(x) for x in self.splicer.encode_batch(list(texts))] if texts else []

    def encode(self, text: str, spans, messages) -> NativeEncoding:
        ids, mask, segs = self.splicer.encode_with_layout(text, spans)
        return NativeEncoding([int(i) for i in ids], [int(m) for m in mask], turn_table(segs, messages))


def turn_table(segs, messages) -> list[dict]:
    """[{role, source_turn, train, start, end}] in token offsets, one per rendered turn (<|im_start|> .. <|im_end|>). A rendered turn
    that is not a source message (render's effort system turn, the adapter's tools turn) has source_turn None."""
    turns, cur = [], None
    for kind, p, _, _, a, b in segs:
        if kind == "marker" and p == "<|im_start|>":
            cur = {"start": a}
        elif cur is not None and "role" not in cur and kind == "text":
            cur["role"] = p.strip()
        elif kind == "marker" and p == "<|im_end|>" and cur is not None:
            cur["end"] = b
            turns.append(cur)
            cur = None
    lead = 0 if messages and messages[0].get("role") == "system" else 1      # render() adds an effort system turn first otherwise
    if len(turns) != len(messages) + lead:
        raise TurnMismatch(f"rendered turns ({len(turns)}) do not match the source messages ({len(messages)}) plus the effort turn ({lead})")
    for k, t in enumerate(turns):
        m = messages[k - lead] if 0 <= k - lead < len(messages) else None
        t["source_turn"] = None if m is None else m.get("turn", k - lead)
        t["train"] = bool(m is not None and t["role"] == "assistant" and m.get("train", True))
    return turns


def build_record(rec_id: str, set_id: str, codec: NativeCodec, text: str, spans, messages, effort: str, source_id=None) -> dict:
    enc = codec.encode(text, spans, messages)
    rec = {"schema": SCHEMA, "id": rec_id, "set": set_id, "effort": effort, "input_ids": enc.ids, "loss_mask": enc.mask,
           "turns": enc.turns, "provenance": {"codec": codec.provenance}}
    if source_id is not None:
        rec["source_id"] = source_id
    validate_record(rec)
    return rec


def validate_record(rec: dict) -> None:
    for key in ("schema", "id", "input_ids", "loss_mask", "turns", "provenance"):
        if key not in rec:
            raise ValueError(f"record has no {key}" if key != "provenance" else "record has no provenance")
    if rec["schema"] != SCHEMA:
        raise ValueError(f"unknown record schema {rec['schema']!r}")
    n = len(rec["input_ids"])
    if len(rec["loss_mask"]) != n:
        raise ValueError(f"input_ids and loss_mask differ in length ({n} vs {len(rec['loss_mask'])})")
    allowed = [False] * n
    for t in rec["turns"]:
        if not (0 <= t["start"] < t["end"] <= n):
            raise ValueError(f"turn boundaries {t['start']}..{t['end']} outside the {n} ids")
        if t["train"]:
            for i in range(t["start"], t["end"]):
                allowed[i] = True
    for i, m in enumerate(rec["loss_mask"]):
        if m not in (0, 1):
            raise ValueError(f"loss_mask[{i}] is {m!r}")
        if m and not allowed[i]:
            raise ValueError(f"loss_mask[{i}] is 1 outside every trained assistant turn")


def write_records(path, records) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            validate_record(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_records(path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            validate_record(r)
            out.append(r)
    return out
