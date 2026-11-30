"""Adapt the single-process G5 trainer to Team 7's checkpoint contract."""

import hashlib
import os
from pathlib import Path
import tempfile

import torch


class CheckpointProgress:
    def __init__(self, stream, identity, run_id, allow_change=False):
        self.stream = stream
        self.identity = identity
        self.run_id = run_id
        self.history = None
        self.allow_change = allow_change
        self.changed_from = None  # the checkpoint's identity, when a resume crosses a change

    def state_dict(self):
        sampler = self.stream.state_dict()
        if "rng" in sampler:  # BatchStream's generator state; Team 6's mixture loader state is plain JSON
            sampler["rng"] = sampler["rng"].tolist()
        return {
            "identity_sha256": self.identity, "run_id": self.run_id,
            "sampler": sampler, "history": self.history,
        }

    def load_state_dict(self, state):
        if state["identity_sha256"] != self.identity:
            if not self.allow_change:
                raise ValueError("G5 code/config/artifact/data/device/software identity changed")
            self.changed_from = state["identity_sha256"]
        if state.get("run_id") != self.run_id:
            raise ValueError("G5 checkpoint run ID does not match --run-id")
        sampler = dict(state["sampler"])
        if "rng" in sampler:
            sampler["rng"] = torch.tensor(sampler["rng"], dtype=torch.uint8, device="cpu")
        self.stream.load_state_dict(sampler)
        self.history = state["history"]

    def add_skip(self, k):
        """Team 7's Checkpointer calls loader.add_skip(k) on restore when a rollback skips k batches (#1006 review)."""
        if not hasattr(self.stream, "add_skip"):
            # Team 7's CheckpointError, so the trainer's restore catches it and exits 78 rather than with a
            # traceback (Pradeep's note on #1006). The Checkpointer is the only caller, so its module is on the path.
            from ckpt.ckpt import CheckpointError
            raise CheckpointError("skipping batches on restore needs a batch source with add_skip (the mixture loader)")
        self.stream.add_skip(k)

    def next_batch_id(self):
        if hasattr(self.stream, "next_batch_id"):  # Team 6's mixture loader has its own (#1002 contract)
            return self.stream.next_batch_id()
        state = self.stream.state_dict()
        try:
            batch = self.stream.next("cpu")
        finally:
            self.stream.load_state_dict(state)
        digest = hashlib.sha256()
        for tensor in batch:
            digest.update(tensor.numpy().tobytes())
        return {"position": state["offset"], "sha256": digest.hexdigest()}


def write_native_checkpoint(state, path):
    """Publish the compatibility artifact only after its write has finished."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
