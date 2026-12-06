"""Hash-bound engineering input bridge for already-tokenized shard windows.

Uses the native numeric-window reader and sampler. Evaluation continues through
DocumentWindows, with original held-out text bytes. No re-tokenization occurs here.
"""
import json
from pathlib import Path

from .data import _load_window_cache, _sha256


class ShardWindows:
    def __init__(self, path, artifacts, seq_len, *, engineering=False, study=None):
        scientific = study is not None and study['payload']['mode'] == 'scientific' and not study['payload']['launch_blockers']
        if not engineering and not scientific:
            raise ValueError("Shard-window input is engineering-only until the data protocol is frozen")
        path = Path(path).resolve()
        declaration = json.loads(path.read_text(encoding="utf8"))
        allowed_purposes={"scientific_training"} if scientific else {"engineering_preflight_only","scientific_training"}
        if (declaration.get("schema") != "g5-shard-windows/1"
                or declaration.get("purpose") not in allowed_purposes
                or declaration.get("boundary_policy") != "bos_then_text_and_eos"
                or declaration.get("seq_len") != seq_len):
            raise ValueError("Shard-window declaration/schema/sequence/boundary mismatch")
        directory = (path.parent / declaration["cache_directory"]).resolve()
        if not directory.is_relative_to(path.parent):
            raise ValueError("Shard-window cache must stay inside the declaration directory")
        metadata_path = directory / "metadata.json"
        if _sha256(metadata_path) != declaration["metadata_sha256"]:
            raise ValueError("Shard-window metadata checksum mismatch")
        metadata = json.loads(metadata_path.read_text(encoding="utf8"))
        identity = metadata["identity"]
        if identity.get("artifacts") != artifacts.identity() or identity.get("seq_len") != seq_len:
            raise ValueError("Shard-window artifact or sequence identity mismatch")
        self.eos_id = artifacts.tokenizer.token_to_id("<|endoftext|>")
        if self.eos_id is None or declaration.get("eos_id") != self.eos_id:
            raise ValueError("Shard-window EOS identity mismatch")
        if identity.get("boundary_policy") != declaration["boundary_policy"]:
            raise ValueError("Shard-window metadata boundary mismatch")
        self.__dict__.update(_load_window_cache(directory, identity, artifacts, zero_byte_ids=(self.eos_id,)))
        self.training_byte_policy = "tokenizer-normalized content bytes, EOS excluded"

    def batch(self, indices, device):
        # Keep tensor layout, padding and byte accounting identical to the native reader.
        from .data import DocumentWindows
        return DocumentWindows.batch(self, indices, device)

    def close(self):
        for value in (self.windows.tokens, self.windows.rows):
            mapping = getattr(value, "_mmap", None)
            if mapping is not None:
                mapping.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def training_windows(path, artifacts, seq_len, *, engineering=False, study=None):
    if str(path).endswith(".shard-windows.json"):
        return ShardWindows(path, artifacts, seq_len, engineering=engineering, study=study)
    from .data import DocumentWindows
    return DocumentWindows(path, artifacts, seq_len)
