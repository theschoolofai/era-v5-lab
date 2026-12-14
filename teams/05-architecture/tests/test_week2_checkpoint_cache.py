"""Cache placement follows the G7 root interface; legacy output placement is unchanged."""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

TEAM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TEAM / 'harness'), str(TEAM / 'tests')]
import train_week2 as trainer
import test_week2_exposure_v5 as exposure_fixture


@pytest.mark.parametrize('source', ['cli', 'environment'])
def test_cache_override_requires_store(tmp_path, monkeypatch, capsys, source):
    monkeypatch.delenv('V5_CKPT_CACHE_ROOT', raising=False)
    _, _, args = exposure_fixture.Exposure().setup_run(tmp_path)
    args += ['--out', str(tmp_path / 'out')]
    if source == 'cli':
        args += ['--checkpoint-cache-dir', str(tmp_path / 'cache')]
    else:
        monkeypatch.setenv('V5_CKPT_CACHE_ROOT', str(tmp_path / 'cache'))
    with patch.object(sys, 'argv', args), pytest.raises(SystemExit) as error:
        trainer.main()
    assert error.value.code == 2
    assert '--checkpoint-cache-dir requires --checkpoint-store' in capsys.readouterr().err


@pytest.mark.parametrize('source', ['default', 'cli', 'environment', 'cli_over_environment'])
def test_cache_placement(tmp_path, monkeypatch, source):
    monkeypatch.delenv('V5_CKPT_CACHE_ROOT', raising=False)
    monkeypatch.setenv('V5_EVENTS_DIR', str(tmp_path / 'events'))
    monkeypatch.setenv('V5_RUNS_DIR', str(tmp_path / 'notes'))
    cfg, artifacts, args = exposure_fixture.Exposure().setup_run(tmp_path)
    output = tmp_path / 'out'
    args += ['--out', str(output), '--checkpoint-store', str(tmp_path / 'store'),
             '--run-id', 'placement', '--checkpoint-at-start', '--checkpoint-interval-s',
             '0.0001', '--watchdog-s', '0', '--stop-after', '1']
    if source in ('environment', 'cli_over_environment'):
        monkeypatch.setenv('V5_CKPT_CACHE_ROOT', str(tmp_path / 'environment-cache'))
    if source in ('cli', 'cli_over_environment'):
        args += ['--checkpoint-cache-dir', str(tmp_path / 'cli-cache')]
    expected = {'default': output / 'checkpoint-cache', 'cli': tmp_path / 'cli-cache',
                'environment': tmp_path / 'environment-cache',
                'cli_over_environment': tmp_path / 'cli-cache'}[source]
    with patch.object(trainer, 'load_runtime', return_value=cfg), \
         patch.object(trainer, 'Artifacts', return_value=artifacts), patch.object(sys, 'argv', args):
        trainer.main()
    assert (expected / 'placement' / 'main').is_dir()
    assert (output / 'checkpoint.pt').exists()
    if source != 'default':
        assert not (output / 'checkpoint-cache').exists()
    if source == 'cli_over_environment':
        assert not (tmp_path / 'environment-cache').exists()
