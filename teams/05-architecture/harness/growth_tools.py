"""Growth utilities: artifact, checkpoint, import, packed-data and conversion checks."""

import argparse

import sys

def artifacts(argv=None):
    import argparse
    import json
    from pathlib import Path
    import sys
    from week2.artifacts import Artifacts, P1536_SHA256
    parser = argparse.ArgumentParser(description='Produce the complete lab artifact-validation receipt for CPU growth checks.')
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--table', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    artifacts = Artifacts(args.tokenizer, args.table, expected_tokenizer_sha=P1536_SHA256)
    report = {'tokenizer_path': str(args.tokenizer.resolve()), 'table_path': str(args.table.resolve()), 'lab_artifact_validation': 'PASS: full vocabulary raw-byte comparison and content hash', 'identity': artifacts.identity()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('PASS: complete frozen-p1536 tokenizer/raw-table validation')

def checkpoint_readiness(argv=None):
    import argparse
    import hashlib
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import torch

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    parser = argparse.ArgumentParser(description='Run the real local lazy-state/checkpoint tests and emit a version-bound receipt.')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    team = Path(__file__).resolve().parents[1]
    repo = team.parents[1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log = args.out.with_suffix('.tests.txt')
    selected = [str(team / 'tests/test_growth_lazy_checkpoint.py'), str(team / 'tests/test_week2_team7_checkpoints.py'), str(repo / 'teams/07-infrastructure/support/tests/test_ckpt.py') + '::test_t31_scalars_restored_and_checked', str(repo / 'teams/07-infrastructure/support/tests/test_ckpt.py') + '::test_t32_peak_lr_survives_a_restore_in_warmup', str(repo / 'teams/07-infrastructure/support/tests/test_ckpt.py') + '::test_t33_expert_never_updated_resumes_like_a_first_activation', str(repo / 'teams/07-infrastructure/support/tests/test_ckpt.py') + '::test_t34_missing_populated_optimizer_state_is_refused']
    command = [sys.executable, '-m', 'pytest', *selected, '-q']
    with log.open('w', encoding='utf8') as output:
        result = subprocess.run(command, cwd=repo, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8'), stdout=output, stderr=subprocess.STDOUT, timeout=180)
    passed = result.returncode == 0
    report = dict(status='PASS' if passed else 'BLOCKED', torch=str(torch.__version__), cuda_tested=torch.cuda.is_available(), checkpoint_code_sha256=sha(repo / 'teams/07-infrastructure/ckpt/ckpt.py'), optimizer_code_sha256=sha(team / 'harness/week2/optim.py'), checks={'selected_suite_passed': passed}, check_reporting='Aggregate gate only; individual case outcomes are in the test log.', test_log=dict(path=str(log.resolve()), sha256=sha(log)), command=command, scope='Single-process CPU and CUDA when available; no multi-node/FSDP correctness claim.')
    args.out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps(report, indent=2), flush=True)
    if not passed:
        raise SystemExit(2)

def import_checkpoints(argv=None):
    import argparse
    import gc
    import json
    from pathlib import Path
    import sys
    import torch
    from week2.artifacts import Artifacts, P1536_SHA256
    from week2.growth_native import _restore_model, file_sha256
    from week2.growth_optimizer import tree_sha256
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    a = p.parse_args(argv)
    plan = json.loads(a.plan.read_text(encoding='utf8'))
    data = Path(plan['data_root'])
    torch.set_num_threads(1)
    artifacts = Artifacts(data / 'artifacts/tokenizer_latest.json', data / 'artifacts/raw_table_P32.npz', expected_tokenizer_sha=P1536_SHA256)
    for row in plan['checkpoints']:
        path = Path(plan['checkpoint_root']) / row['path']
        assert file_sha256(path) == row['sha256'], str(path)
        state = torch.load(path, map_location='cpu', weights_only=False)
        identity = state['growth_native']['identity']
        assert artifacts.identity() == identity['artifacts']
        model, optimizer = _restore_model(state, identity, artifacts)
        assert tree_sha256(model.state_dict()) == tree_sha256(state['model'])
        assert tree_sha256(optimizer.state_dict()) == tree_sha256(state['optimizer'])
        print(json.dumps(dict(stage=row['stage'], seed=row['seed'], status='PASS')), flush=True)
        del state, model, optimizer
        gc.collect()
    print('All eight CPU import checks PASS; no training performed.', flush=True)

def packed(argv=None):
    import argparse, copy, json, sys
    from pathlib import Path
    import torch
    from week2.team7_checkpoints import CheckpointProgress
    from week2.growth_mixture_budget import plan_mixture_budget, mixture_stream
    from week2.growth_optimizer import tree_sha256
    p = argparse.ArgumentParser(description='Linux-only, real packed-shard prefix/resume qualification; no model training.')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    if sys.platform == 'win32':
        p.error('Run on Linux/Kaggle; G6 mixture locks/cache are not supported on Windows')
    cfg = json.loads(a.config.read_text())
    stage = cfg['stages'][0]
    make = lambda: mixture_stream(a.config, stage['rows'], stage['seq_len'])
    first = make()
    budget, initial = plan_mixture_budget(first, 32768, 8192, eos_id=cfg['shards']['eos_id'])
    progress = CheckpointProgress(first, 'packed-probe', 'packed-probe')
    progress.history = dict(route_window=[0, 6], growth_native={'scope': 'metadata round-trip only'}, lr_step=3)
    for _ in range(3):
        x, y, b, docs, pos = first.next('cpu')
        assert [t.dtype for t in [x, y, b, docs, pos]] == [torch.int64] * 3 + [torch.int32] * 2
        assert bool((b[y == cfg['shards']['eos_id']] == 0).all()) and bool((docs[y == -100] == 0).all())
        for row in range(len(x)):
            for piece in docs[row].unique().tolist():
                if piece:
                    at = docs[row] == piece
                    assert torch.equal(pos[row][at], torch.arange(int(at.sum()), dtype=torch.int32))
    saved = json.loads(json.dumps(progress.state_dict()))
    next_id = progress.next_batch_id()
    expected = [first.next('cpu') for _ in range(3)]
    other = make()
    restored = CheckpointProgress(other, 'packed-probe', 'packed-probe')
    restored.load_state_dict(saved)
    assert restored.next_batch_id() == next_id and restored.history == progress.history
    for wanted in expected:
        assert all((torch.equal(u, v) for u, v in zip(wanted, other.next('cpu'))))
    position = other.state_dict()['position']
    other.add_skip(2)
    assert position in other.state_dict()['skip'] and position + 1 in other.state_dict()['skip']
    other.next('cpu')
    assert other.state_dict()['position'] == position + 3
    report = dict(status='PASS', scope='Real G6 loader on exported frozen pool, packed fields and checkpoint-adapter state/history roundtrip; not model/GPU/SIGKILL qualification', budget=budget, manifest=initial['manifest'], config_sha256=initial['config_sha256'], dtype='fp32 required for upcoming T4 model runs', fp16_fallback=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2), encoding='utf8')
    print(str(a.out))

def prepare_stage(argv=None):
    import argparse
    import json
    from pathlib import Path
    from week2.artifacts import Artifacts, P1536_SHA256
    from week2.growth_native import convert_native_stage
    parser = argparse.ArgumentParser(description='Create a native step-zero growth checkpoint from pinned parent/template files.')
    for key in ('parent', 'template', 'out', 'tokenizer', 'byte-table'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args(argv)
    artifacts = Artifacts(args.tokenizer, args.byte_table, expected_tokenizer_sha=P1536_SHA256)
    print(json.dumps(convert_native_stage(args.parent, args.template, args.out, artifacts), indent=2))

COMMANDS = {'artifacts': artifacts, 'checkpoint-readiness': checkpoint_readiness, 'import-checkpoints': import_checkpoints, 'packed': packed, 'prepare-stage': prepare_stage}

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    if not argv or argv[0] in ('-h', '--help'):
        parser.print_help()
        return
    selected = parser.parse_args(argv[:1]).command
    return COMMANDS[selected](argv[1:])

if __name__ == '__main__':
    main()
