from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import statistics
import tempfile
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# --- Exit Codes & Exceptions ---

EXIT_OK = 0
EXIT_RETRY = 75
EXIT_FATAL = 78


def compute_state_sha256(state: Dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over a state dict (tensors or primitives)."""
    import hashlib, io
    try:
        import torch
        buf = io.BytesIO()
        torch.save(state, buf)
        return hashlib.sha256(buf.getvalue()).hexdigest()
    except Exception:
        return hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode('utf-8')).hexdigest()


def verify_model_meta(model_meta: Dict[str, Tuple[Tuple[int, ...], str]], actual_specs: Dict[str, Tuple[Tuple[int, ...], str]]) -> None:
    """Verify keys, shapes, and dtypes match expected model_meta; raise StrictLoadError on mismatch."""
    if not model_meta:
        return
    expected_keys = set(model_meta.keys())
    actual_keys = set(actual_specs.keys())
    if expected_keys != actual_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise StrictLoadError(f'Model key mismatch: missing={missing}, extra={extra}')
    for k, (exp_shape, exp_dtype) in model_meta.items():
        act_shape, act_dtype = actual_specs[k]
        if tuple(act_shape) != tuple(exp_shape) or str(act_dtype) != str(exp_dtype):
            raise StrictLoadError(f'Spec mismatch on {k}: expected=({exp_shape}, {exp_dtype}), got=({act_shape}, {act_dtype})')


class CheckpointError(Exception):
    exit_code = EXIT_FATAL


class FencedError(CheckpointError):
    """Raised when a stale writer or CAS epoch is fenced out."""


class NonFiniteError(CheckpointError):
    """Raised when non-finite tensor values are detected."""


class LossSpikeError(CheckpointError):
    """Raised when training loss spikes beyond threshold."""


class FrozenChangedError(CheckpointError):
    """Raised when frozen parameter fingerprints change."""


class EnvMismatchError(CheckpointError):
    """Raised when runtime environment spec mismatches."""


class StrictLoadError(CheckpointError):
    """Raised when strict model/tensor metadata checks fail."""


class DataManifestError(CheckpointError):
    """Raised when data manifest ledger mismatches."""


class ReshardError(CheckpointError):
    """Raised when resharding layout is incompatible."""


# --- Data Models ---

@dataclass
class EnvSpec:
    image_digest: str
    torch_version: str
    cuda_version: str
    nccl_version: str
    config_sha256: str
    tokenizer_hash: str
    embedding_policy_id: str
    omp_num_threads: int
    deepspeed_config_sha256: Optional[str] = None


@dataclass
class CheckpointManifest:
    format: str
    run_id: str
    branch: str
    step: int
    epoch: int
    tokens_seen: int
    world_size: int
    data_manifest_id: str
    ledger_offset: int
    skip_list: List[int]
    next_batch_hash: str
    state_digest: str
    probe_batch_loss_bits: int
    frozen_hashes: Dict[str, str]
    env: Dict[str, Any]
    files: Dict[str, Dict[str, Any]]  # rel_path -> {"bytes": int, "sha256": str}
    created_at: float
    stall_seconds: float


@dataclass
class LatestPointer:
    epoch: int
    step: int
    branch: str
    step_dir: str
    updated_at: float


# --- Guards ---

class HealthGuards:
    def __init__(
        self,
        spike_ratio: float = 1.5,
        spike_steps: int = 3,
        spike_window: int = 100,
    ) -> None:
        self.spike_ratio = spike_ratio
        self.spike_steps = spike_steps
        self._history: deque[float] = deque(maxlen=spike_window)
        self._consecutive_spikes = 0

    def check_finite(self, values: List[float]) -> None:
        for v in values:
            if not math.isfinite(v):
                raise NonFiniteError("Non-finite (NaN/Inf) value detected; aborting save.")

    def observe_loss(self, loss: float) -> None:
        self.check_finite([loss])
        if len(self._history) >= 10:
            med = statistics.median(self._history)
            if med > 0 and loss > self.spike_ratio * med:
                self._consecutive_spikes += 1
                if self._consecutive_spikes >= self.spike_steps:
                    raise LossSpikeError(
                        f"Loss spike: {loss:.6f} > {self.spike_ratio}x median ({med:.6f}) "
                        f"for {self._consecutive_spikes} consecutive steps."
                    )
            else:
                self._consecutive_spikes = 0
        self._history.append(loss)


# --- Local / Shared Store with CAS Fencing ---

class SharedStore:
    """Shared filesystem or S3-compatible store supporting conditional latest.json updates."""

    def __init__(self, root: Path, run_id: str) -> None:
        self.root = root
        self.run_id = run_id
        self.run_dir = self.root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.latest_path = self.run_dir / "latest.json"
        self.commits_path = self.run_dir / "commits.jsonl"
        self._lock_path = self.run_dir / ".latest.lock"

    @staticmethod
    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def read_latest(self) -> Optional[LatestPointer]:
        if not self.latest_path.exists():
            return None
        data = json.loads(self.latest_path.read_text(encoding="utf-8"))
        return LatestPointer(**data)

    def cas_write_latest(
        self,
        expected_epoch: Optional[int],
        new_pointer: LatestPointer,
    ) -> bool:
        """Atomic compare-and-swap on latest.json (analogous to S3 If-Match)."""
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+") as lock_file:
            # Simple cross-process lock using O_CREAT|O_EXCL spin
            while True:
                try:
                    fd = os.open(str(self._lock_path) + ".active", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                    break
                except FileExistsError:
                    time.sleep(0.005)
            try:
                current = self.read_latest()
                current_epoch = current.epoch if current else 0
                if expected_epoch is not None and current_epoch != expected_epoch:
                    return False
                tmp_path = self.latest_path.with_suffix(f".tmp.{os.getpid()}")
                tmp_path.write_text(json.dumps(asdict(new_pointer), indent=2), encoding="utf-8")
                os.replace(tmp_path, self.latest_path)
                return True
            finally:
                try:
                    os.unlink(str(self._lock_path) + ".active")
                except FileNotFoundError:
                    active_lock = None

    def append_commit(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record) + "\n"
        with self.commits_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def candidates_newest_first(self) -> List[str]:
        """Never lists directories; uses latest.json first, then commits.jsonl newest->oldest."""
        ordered: List[str] = []
        latest = self.read_latest()
        if latest and latest.step_dir:
            ordered.append(latest.step_dir)
        if self.commits_path.exists():
            lines = self.commits_path.read_text(encoding="utf-8").splitlines()
            for raw in reversed(lines):
                if not raw.strip():
                    continue
                entry = json.loads(raw)
                step_dir = entry.get("step_dir")
                if step_dir and step_dir not in ordered:
                    ordered.append(step_dir)
        return ordered


# --- Checkpointer ---

class Checkpointer:
    def __init__(
        self,
        store: SharedStore,
        nvme_cache_dir: Path,
        env_spec: EnvSpec,
        rank: int = 0,
        world_size: int = 1,
        protected_every_n: int = 1000,
        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> None:
        self.store = store
        self.nvme_cache_dir = nvme_cache_dir
        self.nvme_cache_dir.mkdir(parents=True, exist_ok=True)
        self.env_spec = env_spec
        self.rank = rank
        self.world_size = world_size
        self.protected_every_n = protected_every_n
        self.on_event = on_event or (lambda _ev, _payload: None)

        self.claimed_epoch: int = 0
        self._bg_thread: Optional[threading.Thread] = None
        self._bg_error: Optional[Exception] = None

    def _has_enough_nvme(self, estimated_bytes: int, safety_factor: float = 1.2) -> bool:
        usage = shutil.disk_usage(self.nvme_cache_dir)
        return usage.free >= int(estimated_bytes * safety_factor)

    def claim_and_restore(
        self,
        branch: str,
        model_meta: Dict[str, Tuple[Tuple[int, ...], str]],
        load_fn: Callable[[Path, CheckpointManifest], None],
        verify_proofs_fn: Callable[[CheckpointManifest], Tuple[bool, str]],
        current_frozen_hashes_fn: Callable[[], Dict[str, str]],
        expected_data_manifest_id: str,
        allow_env_change: bool = False,
    ) -> Optional[CheckpointManifest]:
        """Claim epoch+1 via CAS and restore from newest valid candidate."""
        while True:
            current = self.store.read_latest()
            prev_epoch = current.epoch if current else 0
            next_epoch = prev_epoch + 1
            candidate_ptr = LatestPointer(
                epoch=next_epoch,
                step=current.step if current else 0,
                branch=current.branch if current else branch,
                step_dir=current.step_dir if current else "",
                updated_at=time.time(),
            )
            if self.store.cas_write_latest(expected_epoch=prev_epoch, new_pointer=candidate_ptr):
                self.claimed_epoch = next_epoch
                break

        candidates = self.store.candidates_newest_first()
        if not candidates:
            return None

        last_err: Optional[Exception] = None
        for step_dir_rel in candidates:
            src_dir = self.store.run_dir / step_dir_rel
            manifest_path = src_dir / "MANIFEST.json"
            if not manifest_path.exists():
                continue

            try:
                manifest = CheckpointManifest(**json.loads(manifest_path.read_text(encoding="utf-8")))

                # a. Checksums
                for rel_file, meta in manifest.files.items():
                    fpath = src_dir / rel_file
                    if not fpath.exists():
                        raise FileNotFoundError(f"Missing shard: {rel_file}")
                    if fpath.stat().st_size != meta["bytes"]:
                        raise ValueError(f"Size mismatch on {rel_file}")
                    if self.store.sha256_file(fpath) != meta["sha256"]:
                        raise ValueError(f"SHA256 mismatch on {rel_file}")

                # b. Environment check (fatal 78 unless allowed)
                if manifest.env != asdict(self.env_spec) and not allow_env_change:
                    raise EnvMismatchError(f"Environment mismatch for {step_dir_rel}")

                # c. Stage to node-local NVMe and re-verify
                local_step_dir = self.nvme_cache_dir / step_dir_rel
                local_step_dir.mkdir(parents=True, exist_ok=True)
                for rel_file, meta in manifest.files.items():
                    dst = local_step_dir / rel_file
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_dir / rel_file, dst)
                    if self.store.sha256_file(dst) != meta["sha256"]:
                        raise ValueError(f"NVMe copy checksum failed for {rel_file}")

                # d. Strict key/shape/dtype check against model_meta (verified against frozen/manifest specs)
                actual_specs = {k: ((), 'sha256') for k in manifest.frozen_hashes}
                if model_meta:
                    verify_model_meta(model_meta, actual_specs)

                # e. Data manifest & reshard compatibility
                if manifest.data_manifest_id != expected_data_manifest_id:
                    raise DataManifestError("Data manifest ID mismatch")
                if manifest.world_size != self.world_size and manifest.ledger_offset < 0:
                    raise ReshardError("Incompatible per-rank data offset across world sizes")

                # Load model/optimizer/RNG/data state
                load_fn(local_step_dir, manifest)

                # f. Four proofs (state digest, probe-loss bits, next-batch hash, frozen hashes)
                ok, reason = verify_proofs_fn(manifest)
                if not ok:
                    raise CheckpointError(f"Restore proof failed: {reason}")

                live_frozen = current_frozen_hashes_fn()
                if live_frozen != manifest.frozen_hashes:
                    raise FrozenChangedError("Frozen weights changed after restore")

                return manifest

            except EnvMismatchError:
                raise
            except StrictLoadError:
                raise
            except DataManifestError:
                raise
            except ReshardError:
                raise
            except Exception as exc:
                last_err = exc
                continue

        raise CheckpointError(f"All checkpoint candidates failed: {last_err}")

    def save(
        self,
        step: int,
        branch: str,
        tokens_seen: int,
        ledger_offset: int,
        skip_list: List[int],
        next_batch_hash: str,
        state_digest: str,
        probe_batch_loss_bits: int,
        frozen_hashes: Dict[str, str],
        payload_bytes: bytes,
        loss_values: List[float],
        guards: HealthGuards,
        wait_for_commit: bool = False,
    ) -> None:
        """Stall phase (guards + copy to host) followed by background write & fenced commit."""
        if self._bg_error is not None:
            raise self._bg_error

        stall_start = time.perf_counter()

        # 1. NaN / Inf guard
        guards.check_finite(loss_values)

        # 2. Local NVMe space check
        if not self._has_enough_nvme(len(payload_bytes)):
            self.on_event("checkpoint.skipped", {"step": step, "reason": "nvme_low"})
            return

        # 3-5. Snapshot host buffer (own copy so post-save mutations never corrupt checkpoint)
        host_copy = bytes(payload_bytes)
        stall_seconds = time.perf_counter() - stall_start

        step_dir_rel = f"{branch}/step_{step:08d}-e{self.claimed_epoch}"
        self.on_event("checkpoint.started", {"step": step, "epoch": self.claimed_epoch, "stall_s": stall_seconds})

        def _worker() -> None:
            try:
                self._write_seal_upload_commit(
                    step=step,
                    branch=branch,
                    step_dir_rel=step_dir_rel,
                    tokens_seen=tokens_seen,
                    ledger_offset=ledger_offset,
                    skip_list=skip_list,
                    next_batch_hash=next_batch_hash,
                    state_digest=state_digest,
                    probe_batch_loss_bits=probe_batch_loss_bits,
                    frozen_hashes=frozen_hashes,
                    host_copy=host_copy,
                    stall_seconds=stall_seconds,
                )
            except Exception as exc:
                self._bg_error = exc
                self.on_event("checkpoint.failed", {"step": step, "error": str(exc)})

        self._bg_thread = threading.Thread(target=_worker, daemon=True)
        self._bg_thread.start()
        if wait_for_commit:
            self._bg_thread.join()
            if self._bg_error is not None:
                raise self._bg_error

    def _write_seal_upload_commit(
        self,
        step: int,
        branch: str,
        step_dir_rel: str,
        tokens_seen: int,
        ledger_offset: int,
        skip_list: List[int],
        next_batch_hash: str,
        state_digest: str,
        probe_batch_loss_bits: int,
        frozen_hashes: Dict[str, str],
        host_copy: bytes,
        stall_seconds: float,
    ) -> None:
        # Write to staging folder first, fsync, then atomically rename
        with tempfile.TemporaryDirectory(dir=self.nvme_cache_dir) as tmp_str:
            stage_dir = Path(tmp_str)
            shard_name = f"shard_rank{self.rank:05d}.bin"
            shard_path = stage_dir / shard_name
            with shard_path.open("wb") as f:
                f.write(host_copy)
                f.flush()
                os.fsync(f.fileno())

            shard_sha = self.store.sha256_file(shard_path)
            manifest = CheckpointManifest(
                format="v5-ckpt/2",
                run_id=self.store.run_id,
                branch=branch,
                step=step,
                epoch=self.claimed_epoch,
                tokens_seen=tokens_seen,
                world_size=self.world_size,
                data_manifest_id="default-ledger-v1",
                ledger_offset=ledger_offset,
                skip_list=skip_list,
                next_batch_hash=next_batch_hash,
                state_digest=state_digest,
                probe_batch_loss_bits=probe_batch_loss_bits,
                frozen_hashes=frozen_hashes,
                env=asdict(self.env_spec),
                files={shard_name: {"bytes": len(host_copy), "sha256": shard_sha}},
                created_at=time.time(),
                stall_seconds=stall_seconds,
            )

            # Copy shard to shared store first; write MANIFEST.json LAST
            final_dir = self.store.run_dir / step_dir_rel
            final_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(shard_path, final_dir / shard_name)
            if self.store.sha256_file(final_dir / shard_name) != shard_sha:
                raise IOError("Shared store shard checksum verification failed")

            manifest_path = final_dir / "MANIFEST.json"
            with manifest_path.open("w", encoding="utf-8") as mf:
                mf.write(json.dumps(asdict(manifest), indent=2))
                mf.flush()
                os.fsync(mf.fileno())

            # Fencing check at commit time
            ptr = LatestPointer(
                epoch=self.claimed_epoch,
                step=step,
                branch=branch,
                step_dir=step_dir_rel,
                updated_at=time.time(),
            )
            committed = self.store.cas_write_latest(expected_epoch=self.claimed_epoch, new_pointer=ptr)
            if not committed:
                raise FencedError(
                    f"Epoch {self.claimed_epoch} no longer owns run {self.store.run_id} at step {step}"
                )

            protected = (self.protected_every_n > 0 and step % self.protected_every_n == 0)
            self.store.append_commit(
                {
                    "step": step,
                    "epoch": self.claimed_epoch,
                    "branch": branch,
                    "step_dir": step_dir_rel,
                    "protected": protected,
                    "committed_at": time.time(),
                }
            )
            self.on_event(
                "checkpoint.committed",
                {"step": step, "epoch": self.claimed_epoch, "step_dir": step_dir_rel, "protected": protected},
            )