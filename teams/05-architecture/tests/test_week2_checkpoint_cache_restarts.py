"""Shared cache placement using G7 retention and the existing epilog contract."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import pytest
import numpy as np
pytestmark = pytest.mark.skipif(os.name != 'posix', reason='epilog rehearsal requires POSIX')
REPO = Path(__file__).resolve().parents[3]

def worker(root, label, stop):
    for p in ['teams/05-architecture/tests', 'teams/05-architecture/harness', 'teams/07-infrastructure']:
        sys.path.insert(0, str(REPO / p))
    import torch
    torch.set_num_threads(1)
    from unittest.mock import patch
    import test_week2_exposure_v5 as fixture
    import train_week2 as trainer
    import ckpt.ckpt as ck
    ck.provenance(os.environ.get('GIT_SHA', ''))
    test = fixture.Exposure()
    cfg, art, args = test.setup_run(root)
    args[args.index('--smoke-steps') + 1] = '12'
    args += [
        '--out', str(root / 'attempts' / label / 'train'),
        '--checkpoint-store', str(root / 'store'), '--run-id', 'r1',
        '--checkpoint-interval-s', '0.0001', '--watchdog-s', '0',
        '--stop-after', str(stop),
        '--checkpoint-at-start' if label in ['01', 'control'] else '--resume-committed',
    ]
    if label == 'bad':
        args += ['--lr', '0.99']
    args += ['--checkpoint-cache-dir', str(root / 'cache')]
    with (patch.object(trainer, 'load_runtime', return_value=cfg),
          patch.object(trainer, 'Artifacts', return_value=art),
          patch.object(sys, 'argv', args)):
        trainer.main()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def cache_stats(root):
    cache = root / 'cache/r1'
    return dict(
        bytes=sum(p.stat().st_size for p in cache.rglob('*') if p.is_file()),
        saved_steps=len(list((cache / 'main').glob('step_*'))),
        restore_steps=len(list((cache / 'restore').glob('main/step_*'))),
    )


def epilog(root):
    # Run the existing epilog only after process exit, against a bounded fixture root.
    cache = (root / 'cache').resolve()
    assert cache.is_relative_to(root.resolve()) and cache.name == 'cache'
    script = (REPO / 'teams/07-infrastructure/slurm/epilog.sh').read_text()
    assert script.count('/nvme/ckpt') == 1
    subprocess.run(['bash', '-c', script.replace('/nvme/ckpt', shlex.quote(str(cache)))], check=True, timeout=10)

def launch(root, label, stop):
    env = dict(
        os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        V5_EVENTS_DIR=str(root / 'events'), V5_RUNS_DIR=str(root / 'notes'),
    )
    with (root / (label + '.log')).open('w') as log:
        p = subprocess.run([sys.executable, '-B', __file__, str(root), label, str(stop)], env=env, stdout=log, stderr=log, timeout=180)
    if label == 'bad':
        assert p.returncode == 78, (p.returncode, (root / (label + '.log')).read_text())
        assert 'identity changed' in (root / (label + '.log')).read_text()
        return
    assert p.returncode == 0, (label, p.returncode, (root / (label + '.log')).read_text()[-6000:])

def same(a, b):
    import torch
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all((same(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all((same(x, y) for x, y in zip(a, b)))
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    return a == b

def test_shared_cache_real_trainer_restarts(tmp_path):
    import torch
    repeated = tmp_path / 'repeated'
    repeated.mkdir()
    control = tmp_path / 'control'
    control.mkdir()
    rows = []
    preserved = {}

    def chain():
        nonlocal preserved
        for index, stop in enumerate([3, 6, 9, 12], 1):
            label = f'{index:02d}'
            if index == 2:
                saved = {str(p): sha(p) for p in (repeated / 'cache/r1/main').rglob('*') if p.is_file()}
                launch(repeated, 'bad', 6)
                assert all((Path(k).exists() and sha(Path(k)) == v for k, v in saved.items()))
            launch(repeated, label, stop)
            assert all((Path(k).exists() and sha(Path(k)) == v for k, v in preserved.items()))
            stable = list((repeated / 'store/r1/main').rglob('*'))
            stable += list((repeated / 'attempts' / label / 'train').rglob('*'))
            preserved.update({str(p): sha(p) for p in stable if p.is_file()})
            before = cache_stats(repeated)
            assert before['saved_steps'] == 2
            if index > 1:
                assert (repeated / 'cache/r1/restore').exists()
            epilog(repeated)
            after = cache_stats(repeated)
            assert after['saved_steps'] == 2
            assert not (repeated / 'cache/r1/restore').exists()
            assert not (repeated / 'attempts' / label / 'train/checkpoint-cache').exists()
            rows.append(dict(attempt=label, step=stop, before_epilog=before, after_epilog=after))
            print(json.dumps(rows[-1]), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(chain)
        second = pool.submit(launch, control, 'control', 12)
        first.result()
        second.result()
    assert all((Path(k).exists() and sha(Path(k)) == v for k, v in preserved.items()))
    a = torch.load(repeated / 'attempts/04/train/checkpoint.pt', weights_only=False)
    b = torch.load(control / 'attempts/control/train/checkpoint.pt', weights_only=False)
    keys = ['model', 'optimizer', 'stream', 'step', 'trace', 'ntp_trace',
            'torch_rng', 'cuda_rng', 'python_rng', 'numpy_rng']
    equality = {key: same(a[key], b[key]) for key in keys}
    assert all(equality.values()), equality
    result = dict(measurements=rows, final_equal=equality, immutable_files_preserved=len(preserved))
    (tmp_path / 'cache-restarts.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    if len(sys.argv) > 1:
        worker(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
