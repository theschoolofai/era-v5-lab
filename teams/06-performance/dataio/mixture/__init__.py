"""Mixture-aware loader for shard-v1 data: `MixtureLoader` (loader.py), config reading (config.py), the shard-v1
reader (shards.py) and the command line (`python -m dataio.mixture`, __main__.py). The Trainer's batch (KE2's
format) is in loader.py: MixtureLoader.trainer().

The names below come from loader.py, which imports torch. They load on first use, so `from dataio.mixture import
shards` (and the loader pins, manifest_sha256 and catalog_sha256) works where torch is not installed."""
import importlib

__all__ = ["CapReached", "MixtureLoader", "ShareOutOfBounds", "TrainerBatch", "TrainerView", "contract_factory",
           "fields", "make_loader", "to_trainer_rows", "trainer_sha256"]


def __getattr__(name):
    if name in __all__:
        return getattr(importlib.import_module("dataio.mixture.loader"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
