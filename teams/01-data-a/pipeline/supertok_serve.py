"""One `supertok_enc serve` worker and its reply format, shared by every caller (KE2, 7 Dec 2026).

`supertok_enc serve unit TOKENIZER TABLES THREADS [EOS_ID|-1] [FIELD] [check]` is a long-lived process: a batch of JSON lines on its stdin ended
by an empty line, one binary reply per batch on its stdout (little endian):

    magic u32 (0x53544B31, or 0x53544B32 when the process was started with `check`), n_docs u32,
    per document: n_ids u32, n_bytes_nfc u64, n_bytes_raw u64 [, round_trip u32 with `check`],
    then all ids, u32 each, in document order.

Two programs used to carry their own copy of this protocol (tokenize_stage.UnitTokenizer, the shard writer's and verifier's encoder, and
Team 3's dict_checks.CmdEncoder). This module is the only one now: it starts the process, sends a batch, reads and checks the reply, and
stops the process. A failure is a ServeError (a RuntimeError) that says which check failed and where the process wrote its stderr; a
caller that must exit (a command line check) turns it into SystemExit with the same text.
"""
from __future__ import annotations

import json
import struct
import subprocess
from dataclasses import dataclass

import numpy as np

MAGIC = 0x53544B31
MAGIC_RT = 0x53544B32   # the reply of a worker started with `check`: one more field per document, the decode round-trip flag


class ServeError(RuntimeError):
    pass


@dataclass
class Reply:
    """One document of a batch reply."""
    ids: np.ndarray        # uint32, with the EOS when the worker was started with an EOS id
    n_bytes_nfc: int       # UTF-8 bytes of the normalised text the ids stand for (the worker's own count)
    n_bytes_raw: int       # UTF-8 bytes of the input text
    round_trip: bool | None  # the worker's own decode check; None when it was not started with `check`


def batch_lines(texts, field: str = "text", with_id: bool = False) -> bytes:
    """The request: one JSON line per text, then the empty line that ends the batch."""
    def line(i, t):
        return json.dumps({"id": i, field: t} if with_id else {field: t}, ensure_ascii=False).encode("utf-8") + b"\n"
    return b"".join(line(i, t) for i, t in enumerate(texts)) + b"\n"


def parse_reply(read, n_docs: int, check: bool | None = None, vocab_size: int | None = None) -> list[Reply]:
    """Parse one batch reply. read(n) returns exactly n bytes or raises ServeError. check: True if the reply must carry the round-trip flag, False if it
    must not, None to take either. vocab_size: when given, an id at or above it is an error."""
    magic, n = struct.unpack("<II", read(8))
    want = {True: (MAGIC_RT,), False: (MAGIC,), None: (MAGIC, MAGIC_RT)}[check]
    if magic not in want or n != n_docs:
        raise ServeError(f"bad batch header: magic {magic:#x}, {n} docs; expected magic {' or '.join(f'{m:#x}' for m in want)} and {n_docs} docs")
    rt = magic == MAGIC_RT
    meta = np.frombuffer(read((24 if rt else 20) * n),
                         dtype=np.dtype([("n", "<u4"), ("nfc", "<u8"), ("raw", "<u8")] + ([("rt", "<u4")] if rt else [])))
    total = int(meta["n"].sum())
    ids = np.frombuffer(read(4 * total), dtype="<u4")
    if vocab_size is not None and total and int(ids.max()) >= vocab_size:
        raise ServeError("an id outside the vocabulary came back")
    out, at = [], 0
    for r in meta:
        k = int(r["n"])
        out.append(Reply(ids[at:at + k].copy(), int(r["nfc"]), int(r["raw"]), bool(r["rt"]) if rt else None))
        at += k
    return out


class ServeWorker:
    """A running serve process. `args` is the whole command (binary first). `stderr` is an open binary file (the process writes its messages there)."""

    def __init__(self, args, stderr=None, check: bool | None = None):
        """check: True if the process was started with `check` (replies must carry the flag), False if not, None when the reply tells (a command given as text)."""
        self.args, self.check = list(args), check
        self._stderr = stderr
        self.p = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)

    # ---- one batch -------------------------------------------------------------------------------------------------------
    def _where(self) -> str:
        name = getattr(self._stderr, "name", None)
        return f"; its stderr is in {name}" if name else ""

    def _read(self, n: int) -> bytes:
        b = self.p.stdout.read(n)
        if len(b) != n:
            rc = self.p.wait()
            raise ServeError(f"supertok_enc serve ended (exit {rc}) in the middle of a batch{self._where()}")
        return b

    def request(self, texts, field: str = "text", with_id: bool = False, vocab_size: int | None = None) -> list[Reply]:
        """Send the texts as one batch and read the reply: one Reply per text, in order."""
        try:
            self.p.stdin.write(batch_lines(texts, field, with_id))
            self.p.stdin.flush()
        except (BrokenPipeError, ValueError):
            rc = self.p.wait()
            raise ServeError(f"supertok_enc serve is gone (exit {rc}){self._where()}") from None
        return self.read_reply(len(texts), vocab_size)

    def read_reply(self, n_docs: int, vocab_size: int | None = None) -> list[Reply]:
        return parse_reply(self._read, n_docs, self.check, vocab_size)

    # ---- stop ------------------------------------------------------------------------------------------------------------
    def close(self, timeout: float = 60) -> int | None:
        """Close its stdin and wait for it; a process that does not stop in `timeout` seconds is killed. Returns its exit status."""
        if self.p.poll() is None:
            try:
                self.p.stdin.close()
            except Exception:
                pass
            try:
                self.p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        return self.p.returncode

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
