"""Explicit cache placement and fail-closed local-store separation."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TEAM / "harness"), str(TEAM / "tests")]
import train_week2 as trainer
import test_week2_exposure_v5 as exposure_fixture


def test_cache_override_requires_store(tmp_path, capsys):
    _, _, args = exposure_fixture.Exposure().setup_run(tmp_path)
    args += ["--out", str(tmp_path / "out"), "--checkpoint-cache-dir", str(tmp_path / "cache")]
    with patch.object(sys, "argv", args), pytest.raises(SystemExit) as error:
        trainer.main()
    assert error.value.code == 2
    assert "--checkpoint-cache-dir requires --checkpoint-store" in capsys.readouterr().err


@pytest.mark.parametrize("layout", ["equal", "cache_inside_store", "store_inside_cache", "symlink", "default_inside_store"])
def test_overlapping_store_refused_before_input_reads(tmp_path, capsys, layout):
    _, _, args = exposure_fixture.Exposure().setup_run(tmp_path)
    store, cache, output = tmp_path / "store", tmp_path / "cache", tmp_path / "out"
    if layout == "equal":
        cache = store
    elif layout == "cache_inside_store":
        cache = store / "cache"
    elif layout == "store_inside_cache":
        store = cache / "store"
    elif layout == "default_inside_store":
        output = store / "out"
    marker = store / "r1/main/step_00000000-e1/marker"
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"durable checkpoint")
    (store / "r1/pins.json").write_text("[0]")
    before = {p.relative_to(store): p.read_bytes() for p in store.rglob("*") if p.is_file()}
    if layout == "symlink":
        try:
            cache.symlink_to(store, target_is_directory=True)
        except OSError:
            pytest.skip("symlink creation unavailable")
    args += ["--out", str(output), "--checkpoint-store", str(store), "--run-id", "r1"]
    if layout != "default_inside_store":
        args += ["--checkpoint-cache-dir", str(cache)]
    with patch.object(sys, "argv", args), patch.object(trainer, "load_runtime") as load, pytest.raises(SystemExit) as error:
        trainer.main()
    assert error.value.code == 2
    assert "non-overlapping paths" in capsys.readouterr().err
    load.assert_not_called()
    assert not output.exists()
    assert before == {p.relative_to(store): p.read_bytes() for p in store.rglob("*") if p.is_file()}


def test_separate_paths_and_remote_store(tmp_path):
    cache = tmp_path / "store-other"
    assert trainer._checkpoint_cache_root(tmp_path / "out", cache, str(tmp_path / "store")) == cache.resolve()
    assert trainer._checkpoint_cache_root(tmp_path / "out", cache, "s3://bucket/checkpoints") == cache.resolve()


@pytest.mark.parametrize("source", ["default", "cli", "no_store"])
def test_cache_placement(tmp_path, monkeypatch, source):
    # An exported shell variable must neither relocate a cache nor break a no-store smoke run.
    monkeypatch.setenv("V5_CKPT_CACHE_ROOT", str(tmp_path / "ignored-environment-cache"))
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    monkeypatch.setenv("V5_RUNS_DIR", str(tmp_path / "notes"))
    cfg, artifacts, args = exposure_fixture.Exposure().setup_run(tmp_path)
    output = tmp_path / "out"
    args += ["--out", str(output), "--run-id", "placement", "--watchdog-s", "0", "--stop-after", "1"]
    if source != "no_store":
        args += ["--checkpoint-store", str(tmp_path / "store"), "--checkpoint-at-start", "--checkpoint-interval-s", "0.0001"]
    if source == "cli":
        args += ["--checkpoint-cache-dir", str(tmp_path / "cli-cache")]
    expected = tmp_path / "cli-cache" if source == "cli" else output / "checkpoint-cache"
    with patch.object(trainer, "load_runtime", return_value=cfg), \
         patch.object(trainer, "Artifacts", return_value=artifacts), patch.object(sys, "argv", args), \
         patch.object(sys, "path", [str(TEAM.parent / "07-infrastructure"), *sys.path]):
        trainer.main()
    assert (output / "checkpoint.pt").exists()
    manifest = json.loads((output / "manifest.json").read_text())
    if source == "no_store":
        assert "team7_checkpoint" not in manifest
        assert not expected.exists()
    else:
        assert (expected / "placement/main").is_dir()
        assert manifest["team7_checkpoint"]["cache_root"] == str(expected.resolve())
    if source == "cli":
        assert not (output / "checkpoint-cache").exists()
    assert not (tmp_path / "ignored-environment-cache").exists()
