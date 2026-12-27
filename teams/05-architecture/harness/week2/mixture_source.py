"""Team 6's mixture loader (#991, `dataio.mixture`) as the G5 trainer's batch source.

The loader gives each step a batch of packed rows in #890's format; this adapter hands them to the trainer in the
same tuple `BatchStream.next()` gives for packed rows, so the training step is unchanged:
(input_ids, targets, byte_lengths, doc_ids, pos_ids), the first three int64 and the last two int32, all [rows, L].

Its state is the loader's own `state_dict()` (about 1 KB of JSON, the same on every data-parallel rank), saved in the
G5 checkpoint through `CheckpointProgress`, so a resume continues the same data stream. `next_batch_id()` is the
loader's, as Team 7's loader contract asks (#1002: the same id on every rank).

Held-out guard (TSAI's review of #1006, 30 Nov): the trainer's exact-document overlap check reads a JSONL training
file, so it cannot see the loader's shards. With the loader, the trainer instead needs Data A's leak check
(`teams/01-data-a/shards/leak_check.py`, its `leak_summary.json`) for the shards it reads: passed, zero leaks, and
every shard the loader reads in its train set. `check_leak_summary` decides that; the trainer refuses to start
otherwise and records the result in the manifest next to `batch_source`.

Byte table guard (#1926): the trainer's --byte-table gives the model its bytes for every id and the held-out bytes; the
loader's byte table (its stage config's `byte_table`) gives the byte count of every training target. They must be the
same table. `check_byte_table` compares the two names (sha256) and the byte count of every id; the trainer refuses to
start otherwise and records the loader's table in the manifest.

Repeated ids (#2055): the final dictionary's shards hold ids whose bytes repeat a lower id's. TSAI's ruling: each counts
as its first id. With `first_ids` the rows reach the trainer mapped, inputs and targets. Rows a loader has already
mapped pass through unchanged.
"""

from pathlib import Path
import sys

from .repeated_ids import to_first_ids

TEAM6 = Path(__file__).resolve().parents[3] / "06-performance"
TEAM8_COMPOSITION = Path(__file__).resolve().parents[3] / "08-monitoring" / "metrics_logger" / "composition.py"
_TEAM8 = None


def team8_composition():
    """Team 8's per-batch composition helpers (metrics_logger/composition.py), loaded from their file once: the trainer
    writes the keys their private panels 35 to 37 and the indic_share alarm read, with their definitions of the lanes and
    of the Indic share (native plus the translated `ind-<lang>-sangraha-s` packs, as in Team 2's 8%)."""
    global _TEAM8
    if _TEAM8 is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("team8_composition", TEAM8_COMPOSITION)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _TEAM8 = module
    return _TEAM8


def load_loader(config_path, dp_rank=0, dp_world=1):
    """Build Team 6's MixtureLoader from its config YAML (teams/06-performance/dataio/mixture)."""
    if str(TEAM6) not in sys.path:
        sys.path.insert(0, str(TEAM6))
    try:
        from dataio.mixture import MixtureLoader
    except ImportError as error:
        raise RuntimeError(
            "--mixture-config needs Team 6's loader (teams/06-performance/dataio/mixture, #991)"
        ) from error
    return MixtureLoader(str(config_path), dp_rank=dp_rank, dp_world=dp_world)


class BatchShapeError(ValueError):
    """A loader batch whose shape is not the trainer's run.batch_size x model.block_size. MixtureStream checks every
    stage of the loader's schedule at start (#2054), so this means a batch that left its stage's shape. A retry restores
    to before the same batch and gets it again, so the trainer holds on it (loader_errors) instead of crash-looping."""


def loader_errors():
    """Team 6's loader errors that a retry would raise again at the same batch (#1872): `CapReached` (the next batch
    would read past a cap) and `ShareOutOfBounds` (a batch share is out of bounds, `on_violation: error`). The trainer
    stops on them with a hold (exit 78) and an exit note, not a crash that Team 7's job wrapper retries.

    It finds Team 6's folder itself, so it does not depend on load_loader having run first. The folder goes last on
    sys.path, so it cannot hide another team's module. Empty when Team 6's loader cannot be imported: then no batch
    comes from it, so neither error can be raised."""
    if str(TEAM6) not in sys.path:
        sys.path.append(str(TEAM6))
    try:
        from dataio.mixture import CapReached, ShareOutOfBounds
    except ImportError:
        return ()
    return (CapReached, ShareOutOfBounds, BatchShapeError)


def data_parallel(environ=None):
    """(rank, world) from torchrun's RANK and WORLD_SIZE (1 process when unset). Pure data parallelism: the
    data-parallel rank is the global rank (Team 6's loader wants the DP rank, loader.py note 6)."""
    import os

    env = os.environ if environ is None else environ
    try:
        rank, world = int(env.get("RANK", "0")), int(env.get("WORLD_SIZE", "1"))
    except ValueError as error:
        raise ValueError(f"RANK and WORLD_SIZE must be whole numbers: {error}") from None
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"RANK {rank} is outside WORLD_SIZE {world}")
    return rank, world


def rank_stream(config_path, batch_size, seq_len, rank=0, world=1, first_ids=None):
    """The MixtureStream of one data-parallel rank (TSAI's review of #1006: multi-process support).

    `batch_size` is the GLOBAL row count (run.batch_size, the same on any number of processes) and must divide by
    `world`; the rank's loader gives rows [rank::world] of each global batch, batch_size / world rows. The loader's
    state is the same on every rank (#1002), so a checkpoint saved by any rank resumes on any world size: each rank
    rebuilds its loader for its own rank and world and loads that one state. `first_ids`: as in MixtureStream."""
    if batch_size % world:
        raise ValueError(f"run.batch_size {batch_size} does not divide by WORLD_SIZE {world}: each rank needs the "
                         "same number of rows")
    return MixtureStream(load_loader(config_path, dp_rank=rank, dp_world=world), batch_size // world, seq_len,
                         first_ids=first_ids)


def split_fields(batch):
    """The five fields of a [rows, 5, L] batch, as Team 6's `fields()` names them (doc_ids, pos_ids as int32)."""
    import torch

    if batch.dim() != 3 or batch.shape[1] != 5:
        raise ValueError(f"mixture batch must be [rows, 5, L], got {list(batch.shape)}")
    x, y, lengths, doc_ids, pos_ids = (batch[:, i] for i in range(5))
    return x.long(), y.long(), lengths.long(), doc_ids.to(torch.int32), pos_ids.to(torch.int32)


class MixtureStream:
    """BatchStream's interface (next, state_dict, load_state_dict) over Team 6's loader.

    first_ids: the run's Artifacts.first_ids ([V], or None when no row of the table repeats another)."""

    def __init__(self, loader, rows, seq_len, first_ids=None):
        self.loader = loader
        self.first_ids = first_ids
        self.rows = rows
        self.seq_len = seq_len
        self._last = None   # (global batch number, the loader's rows) of the batch next() returned last
        self.check_stages()
        if hasattr(loader, "composition"):
            team8_composition()   # load Team 8's composition.py now, so a missing file stops the run at the start

    def check_stages(self):
        """Refuse at start a stage of the loader's schedule whose shape the trainer cannot take (#2054). Each batch is
        also checked in next(), but the loader has advanced its state by then, and a later stage with another seq_len
        or rows would only fail at its first batch, days into the run. Stage rows are global (all ranks); this stream
        holds one rank's share, rows = run.batch_size / WORLD_SIZE. A loader without stages (a stand-in) is not checked."""
        world = int(getattr(self.loader, "dp_world", 1))
        bad = [s for s in getattr(self.loader, "stages", ()) if (s.seq_len, s.rows) != (self.seq_len, self.rows * world)]
        if bad:
            raise ValueError(
                "the loader's stage schedule has " + ", ".join(
                    f"{s.rows} rows x {s.seq_len} positions from batch {s.from_batch}" for s in bad)
                + f"; the trainer takes run.batch_size={self.rows * world} rows x model.block_size={self.seq_len} at every "
                "step. A stage with another shape would stop the run at its first batch: change the stage config, or "
                "start a run whose settings match that stage")

    def next(self, device):
        raw = self.loader.next()
        self._last = (int(getattr(self.loader, "position", 0)) - 1, raw)   # the loader's position is now that batch + 1
        batch = split_fields(raw)
        shape = tuple(batch[0].shape)
        if shape != (self.rows, self.seq_len):
            raise BatchShapeError(
                f"mixture batch is {shape[0]} rows x {shape[1]} positions; the trainer expects "
                f"run.batch_size={self.rows} rows x model.block_size={self.seq_len} (set the loader's stage)"
            )
        x, y, *rest = batch
        batch = (to_first_ids(x, self.first_ids), to_first_ids(y, self.first_ids), *rest)
        return tuple(t.to(device) for t in batch)

    def composition_row(self):
        """Team 8's composition keys for the batch next() returned last (teams/08-monitoring/docs/composition_w5.md,
        section 2), for the trainer's metrics row of that step:

        - indic_share: native plus translated Indic tokens / all real tokens of the batch; lane_share_tokens and
          lane_share_bytes: {lane: share}. From the loader's own composition(n) (tokens and target bytes per pack), each
          pack's lane from the loader's pack tables, through Team 8's batch_composition, so the definitions are theirs.
        - data_tokens_seen: the real tokens the loader has placed in batches 0..n, from its plan (passes x supply). It
          is the loader's position in the data, restored with the loader's state, so a resumed run continues it with
          no state of its own. Batches skipped after a rollback (add_skip) are counted: the data moved past them.

        {} when there is no batch yet, when the loader gives no composition (a stand-in), or when this process holds
        one rank's rows of several (dp_world > 1: the global batch would be rebuilt every step; a multi-rank trainer
        should read the loader's composition log, which rank 0 combines)."""
        if self._last is None or not hasattr(self.loader, "composition"):
            return {}
        if int(getattr(self.loader, "dp_world", 1)) != 1:
            return {}
        n, raw = self._last
        line = self.loader.composition(n, batch=raw, hashes=False)   # the keys read no batch hash (task 8, #2039)
        team8 = team8_composition()
        tables, nbytes = self.loader.tables, line.get("by_pack_bytes") or {}
        docs = [{"pack": p, "domain": tables[p].lane, "tokens": t, "bytes": nbytes.get(p, 0)}
                for p, t in sorted(line["by_pack"].items()) if t]
        out = team8.composition_metrics(team8.batch_composition(docs))
        passes, supply = self.loader.passes(n + 1), self.loader.supply
        out["data_tokens_seen"] = float(round(sum(passes[p] * supply[p] for p in passes)))
        return out

    def state_dict(self):
        return self.loader.state_dict()

    def load_state_dict(self, state):
        self.loader.load_state_dict(state)

    def next_batch_id(self):
        return self.loader.next_batch_id()

    def add_skip(self, k):
        """Skip the next k batches (Team 7's Checkpointer calls this on restore after a loss-spike rollback)."""
        self.loader.add_skip(k)

    def shard_manifest(self):
        """The loader's shard list hash (its `manifest`: sha256 of `<payload_sha256>  <shard_id>` lines, sorted)."""
        return getattr(self.loader, "manifest", None)

    def shards(self):
        """{shard_id: payload_sha256} of every shard the loader reads (from its per-pack tables)."""
        out = {}
        for table in (getattr(self.loader, "tables", None) or {}).values():
            for s in table.shards:
                out[s.shard_id] = s.payload_sha256
        return out

    def pad_id(self):
        """The id the loader pads its rows with (its shard config's pad_id), or None when the loader does not say."""
        v = getattr(self.loader, "pad", None)
        return None if v is None else int(v)

    def bos_id(self):
        """The id the loader puts before the first token of every document (its shard config's bos_id; EOS 130822
        under TSAI's 3 Dec rule), or None when the loader does not say. Held-out validation starts its documents
        with the same id, so the first-window predictions are conditioned on a row the model trains."""
        v = getattr(self.loader, "bos", None)
        return None if v is None else int(v)

    def identity(self):
        """What fixes the batches: the loader's config hash (seed, stages, weights, packing, ids)."""
        return getattr(self.loader, "config_sha256", None)

    def dictionary_sha256(self):
        """The dictionary whose ids the loader's shards hold, or None when the loader does not say."""
        return getattr(self.loader, "dictionary_sha256", None)

    def shard_pins(self):
        """What made the loader's shard ids: {"tokenizer_sha256", "dictionary_sha256", "encoder_sha256", "eos_id"}, or
        None when the loader does not say. Held-out shards (--heldout-shards, #2047) must match all four."""
        tokenizers = {(getattr(s, "manifest", None) or {}).get("tokenizer_sha256") for table in (getattr(self.loader, "tables", None) or {}).values()
                      for s in table.shards}
        pins = {"tokenizer_sha256": tokenizers.pop() if len(tokenizers) == 1 else None,
                "dictionary_sha256": getattr(self.loader, "dictionary_sha256", None),
                "encoder_sha256": getattr(self.loader, "encoder_sha256", None),
                "eos_id": getattr(self.loader, "eos", None)}
        return None if any(v is None for v in pins.values()) else pins

    def byte_table(self):
        """The loader's byte table (#1926): {"name", "sha256", "dictionary_sha256", "eos_id", "byte_len"}, or None when
        the loader does not say. `sha256` names the table as the trainer's artifacts do: the .npz file's sha256, or a
        plain table folder's byte_table.sha256. `byte_len` is the loader's byte count per id; it counts EOS as no text."""
        table, lengths = getattr(self.loader, "byte_table", None), getattr(self.loader, "byte_len", None)
        if table is None or lengths is None:
            return None
        eos = getattr(self.loader, "eos", None)
        return {"name": table.get("name"), "sha256": table.get("sha256"),
                "dictionary_sha256": self.dictionary_sha256(),
                "eos_id": None if eos is None else int(eos), "byte_len": lengths}


def check_byte_table(loader_table, trainer_sha256, trainer_lengths):
    """Problems that stop a run whose loader reads ids through another byte table than the trainer's; [] when the
    two are the same table (#1926).

    The same table means: the same sha256 (the .npz file, or the plain folder's byte_table.sha256), and the same byte
    count for every id. EOS is left out: the loader counts it as no text (#890), the trainer's table has its bytes.
    The pad id alone (checked before) passes a table of the same size from another dictionary."""
    import numpy as np

    problems = []
    if trainer_sha256 is not None and loader_table.get("sha256") != trainer_sha256:
        problems.append(f"the loader's byte table {loader_table.get('name')} has sha256 {loader_table.get('sha256')}, "
                        f"the trainer's --byte-table has {trainer_sha256}")
    ours = np.asarray(trainer_lengths, dtype=np.int64)
    theirs = np.asarray(loader_table["byte_len"], dtype=np.int64)
    if len(ours) != len(theirs):
        problems.append(f"the loader's byte table has {len(theirs)} ids, the trainer's has {len(ours)}")
    else:
        differ = ours != theirs
        eos = loader_table.get("eos_id")
        if eos is not None and 0 <= eos < len(differ):
            differ[eos] = False
        if differ.any():
            first = int(np.flatnonzero(differ)[0])
            problems.append(f"{int(differ.sum())} ids have another byte count in the loader's byte table, the first "
                            f"is id {first} ({int(theirs[first])} bytes in the loader's, {int(ours[first])} in the "
                            "trainer's)")
    if problems:
        problems.append("point the stage config's byte_table and the trainer's --byte-table at the same table")
    return problems


def check_leak_summary(summary, shards, manifest, heldout_sha256=None, dictionary_sha256=None):
    """Problems that stop a run on these shards, from a leak_summary.json; [] when it covers them.

    Covered means: the check passed with zero leaking pairs; and every shard the loader reads is in its train set with
    the same payload sha256 (the whole list at once when the train set's shard_list_sha256 equals the loader's
    manifest, else shard by shard, for a loader reading a subset).

    With `heldout_sha256` (the file the run scores; TSAI's review of #1006, 30 Nov) the check must also list that file
    among its `heldout_sets` (lab5/heldout_guard/heldout_leak_check.py writes them): Data A's validation shards are a
    different set from the one a run is scored on. Without it, the summary must have compared against at least one
    validation shard, as before.

    With `dictionary_sha256` (the dictionary of the loader's shards) the check must say that it read the shards with that
    dictionary's byte table (`settings.dictionary_sha256`). Read with the tokenizer, a dictionary's ids lose text, so a
    leak gives 0 pairs (#2009).
    """
    problems = []
    if not isinstance(summary, dict):
        return ["the leak check is not a JSON object (expected Data A's leak_summary.json)"]
    leaks = summary.get("leaks") or {}
    if summary.get("passed") is not True or leaks.get("pairs") != 0:
        problems.append(f"the leak check did not pass (passed={summary.get('passed')!r}, pairs={leaks.get('pairs')!r})")
    sets = summary.get("sets") or {}
    train, validation = sets.get("train") or {}, sets.get("validation") or {}
    if heldout_sha256 is not None:
        listed_files = [h.get("sha256") for h in summary.get("heldout_sets") or [] if isinstance(h, dict)]
        if heldout_sha256 not in listed_files:
            problems.append(f"the leak check does not cover the held-out file this run scores (sha256 {heldout_sha256}; "
                            f"its heldout_sets list {listed_files or 'none'}): run "
                            "lab5/heldout_guard/heldout_leak_check.py with --heldout set to that file")
    elif not validation.get("shards"):
        problems.append("the leak check compared against no validation shards")
    read_with = (summary.get("settings") or {}).get("dictionary_sha256")
    if dictionary_sha256 is not None and read_with != dictionary_sha256:
        problems.append(f"the leak check did not read the shards with their dictionary (the loader's shards are of "
                        f"{dictionary_sha256}; its settings.dictionary_sha256 is {read_with!r}): run "
                        "lab5/heldout_guard/heldout_leak_check.py with --byte-table")
    if not shards and not manifest:
        problems.append("the loader reports no shards to check")
        return problems
    if manifest and train.get("shard_list_sha256") == manifest:
        return problems
    listed = summary.get("shards") or {}
    missing = sorted(sid for sid, sha in shards.items()
                     if (listed.get(sid) or {}).get("set") != "train" or (listed.get(sid) or {}).get("payload_sha256") != sha)
    if not shards:
        problems.append(f"the leak check's train set ({train.get('shard_list_sha256')}) is not the loader's shard list ({manifest})")
    elif missing:
        problems.append(f"{len(missing)} of the loader's {len(shards)} shards are not in the leak check's train set "
                        f"(first: {missing[0]})")
    return problems

