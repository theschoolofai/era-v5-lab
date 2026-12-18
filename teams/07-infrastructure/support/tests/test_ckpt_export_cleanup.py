"""export_safetensors() removes its scratch copy of the commit on every path.

The export copies the whole commit (weights and optimizer state) into a new temp folder. It removed that copy only when
the export succeeded, and never removed the folder itself: a damaged file, a key mismatch or an error in the DeepSpeed
route left the full copy in the temp directory. Teams 9, 10 and 12 and the eval watcher (one export per commit of the
main run) call it, so failures would fill that disk.

  python -m pytest -q teams/07-infrastructure/support/tests/test_ckpt_export_cleanup.py
"""
import glob
import os
import sys
import tempfile

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_ckpt import SEED, Env  # noqa: E402  (the trainer, its folders and sys.path, as the other checkpoint tests use them)
from ckpt import ckpt as ckpt_mod  # noqa: E402
from ckpt.ckpt import IntegrityError, StrictLoadError, export_safetensors, run_url  # noqa: E402
from trainer.tiny import TinyLM, make_probe_fn  # noqa: E402


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """One store with a committed checkpoint at step 6, made once for the module."""
    env = Env(tmp_path_factory.mktemp("store"))
    env.run("--run-id", "x", "--steps", 6, "--interval-s", 999, check=0)
    return env


@pytest.fixture
def temp_dir(tmp_path, monkeypatch):
    """tempfile.mkdtemp() writes here, so the test sees everything the export leaves behind."""
    d = tmp_path / "tmp"
    d.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(d))
    return d


def left_in(d):
    return sorted(os.listdir(d))


def test_a_successful_export_leaves_nothing_in_the_temp_dir(saved, temp_dir, tmp_path):
    out = export_safetensors(run_url(saved.remote, "x"), lambda: TinyLM(SEED), make_probe_fn(SEED), str(tmp_path / "x.safetensors"))
    assert out["step"] == 6 and os.path.getsize(out["path"]) > 0
    assert left_in(temp_dir) == []


def test_a_key_mismatch_leaves_nothing_in_the_temp_dir(saved, temp_dir, tmp_path):
    with pytest.raises(StrictLoadError):
        export_safetensors(run_url(saved.remote, "x"), lambda: torch.nn.Linear(2, 2), make_probe_fn(SEED), str(tmp_path / "y.safetensors"))
    assert left_in(temp_dir) == []


def test_a_damaged_file_leaves_nothing_in_the_temp_dir(tmp_path, temp_dir):
    env = Env(tmp_path / "damaged")
    env.run("--run-id", "d", "--steps", 6, "--interval-s", 999, check=0)
    files = sorted(f for f in glob.glob(os.path.join(env.remote, "d", "**", "*.distcp"), recursive=True))
    assert files, "the trainer wrote no checkpoint file to damage"
    with open(files[0], "r+b") as f:
        f.seek(100)
        byte = f.read(1)
        f.seek(100)
        f.write(bytes([byte[0] ^ 1]))
    with pytest.raises(IntegrityError):
        export_safetensors(run_url(env.remote, "d"), lambda: TinyLM(SEED), make_probe_fn(SEED), str(tmp_path / "d.safetensors"))
    assert left_in(temp_dir) == []


def test_an_error_in_the_deepspeed_route_leaves_nothing_in_the_temp_dir(saved, temp_dir, tmp_path, monkeypatch):
    """No DeepSpeed run is needed: the manifest says deepspeed and export_ds fails after the files are copied."""
    import ckpt.ds_ckpt as ds

    seen = {}

    def failing_export_ds(ck, c, man, local_dir, *a):
        seen["copied"] = sorted(os.listdir(local_dir))
        raise RuntimeError("zero_to_fp32 failed")

    real_init = ckpt_mod.Checkpointer.__init__

    def deepspeed_manifest(self, *a, **k):
        real_init(self, *a, **k)
        real = self.store.get_json

        def get_json(key):
            v = real(key)
            return dict(v, backend="deepspeed") if key.endswith(ckpt_mod.MANIFEST) else v
        self.store.get_json = get_json

    monkeypatch.setattr(ckpt_mod.Checkpointer, "__init__", deepspeed_manifest)
    monkeypatch.setattr(ds, "export_ds", failing_export_ds)
    with pytest.raises(RuntimeError, match="zero_to_fp32"):
        export_safetensors(run_url(saved.remote, "x"), lambda: TinyLM(SEED), make_probe_fn(SEED), str(tmp_path / "z.safetensors"))
    assert seen["copied"], "the commit was not copied before export_ds ran"
    assert left_in(temp_dir) == []
