"""Splice encoder: chat and FIM markers as single ids, everything else through the production unit encoder.

Why: the production encoder (supertok_enc with the final dictionary) reads every byte as plain text, so the string "<|im_start|>" comes out as
several unit ids, not as the marker id. The markers must be placed by code. This module cuts a text at the marker strings, encodes the pieces between
them with the encoder (no EOS), and puts the marker ids in between. Markers come from the dictionary's tokenizer_p1536.json (added_tokens); the
reserved strings (subagent_call, subagent_return) stay plain text, as special_tokens_v1.md says.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

# special_tokens_v1.md: the live markers (ids come from the tokenizer file, never written here)
LIVE_MARKERS = (
    "<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_result|>", "<|/tool_result|>",
    "<|endoftext|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|file_sep|>", "<|repo_name|>",
)
RESERVED_PLAIN = ("<|subagent_call|>", "<|subagent_return|>")


def load_marker_ids(tokenizer_json: str | Path) -> dict[str, int]:
    """marker string -> id, from added_tokens of the frozen tokenizer file. Raises when a live marker is missing."""
    d = json.load(open(tokenizer_json, encoding="utf-8"))
    ids = {t["content"]: int(t["id"]) for t in d.get("added_tokens", [])}
    missing = [m for m in LIVE_MARKERS if m not in ids]
    if missing:
        raise ValueError(f"markers missing from the tokenizer file: {missing}")
    return {m: ids[m] for m in LIVE_MARKERS}


class ChatSplicer:
    """encode_fn: list[str] -> list of uint32 arrays, no EOS, each text alone (UnitTokenizer(eos=False).encode_batch(...) ids)."""

    def __init__(self, encode_fn: Callable[[Sequence[str]], list], markers: dict[str, int], decode_rows: Callable[[Sequence[int]], bytes] | None = None):
        self.encode_fn, self.markers, self.decode_rows = encode_fn, dict(markers), decode_rows
        self._by_id = {v: k for k, v in self.markers.items()}
        self._re = re.compile("(" + "|".join(re.escape(m) for m in sorted(self.markers, key=len, reverse=True)) + ")")

    def split(self, text: str) -> list[tuple[str, str]]:
        """[("marker", "<|im_start|>"), ("text", "user\\n"), ...]; empty pieces are dropped."""
        out = []
        for part in self._re.split(text):
            if not part:
                continue
            out.append(("marker", part) if part in self.markers else ("text", part))
        return out

    def encode(self, text: str) -> np.ndarray:
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: Sequence[str]) -> list[np.ndarray]:
        pieces = [self.split(t) for t in texts]
        flat = [p for ps in pieces for kind, p in ps if kind == "text"]
        enc = iter(self.encode_fn(flat) if flat else [])
        out = []
        for ps in pieces:
            ids: list[np.ndarray] = []
            for kind, p in ps:
                ids.append(np.array([self.markers[p]], dtype=np.uint32) if kind == "marker" else np.asarray(next(enc), dtype=np.uint32))
            out.append(np.concatenate(ids) if ids else np.zeros(0, dtype=np.uint32))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        """Marker ids give their strings, other ids their bytes (needs decode_rows). The inverse of encode, up to the encoder's normalisation."""
        if self.decode_rows is None:
            raise ValueError("decode needs decode_rows")
        out, run = [], []
        for i in map(int, ids):
            if i in self._by_id:
                if run:
                    out.append(self.decode_rows(run).decode("utf-8"))
                    run = []
                out.append(self._by_id[i])
            else:
                run.append(i)
        if run:
            out.append(self.decode_rows(run).decode("utf-8"))
        return "".join(out)

    def loss_mask(self, ids: Sequence[int]) -> np.ndarray:
        """1 on assistant-turn tokens (after '<|im_start|>assistant\\n' up to and including the closing '<|im_end|>'), 0 elsewhere. The turn header
        itself is not trained on. Needs the id of 'assistant' text: callers pass ids made by encode(), whose 'assistant\\n' piece is checked by text."""
        raise NotImplementedError("use render.py's mask rules on the spliced ids; see test_splice_encode.py for the agreement test")
