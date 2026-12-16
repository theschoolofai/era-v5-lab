"""Local checkpoint cache identity through the CLI, with external tools as stand-ins."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import quantize_eval as q


@pytest.fixture
def local_flow(tmp_path, monkeypatch, request):
    work, model = tmp_path / 'work', tmp_path / 'model'
    work.mkdir()
    model.mkdir()
    native = request.param == 'native'
    (model / ('checkpoint.pt' if native else 'model.safetensors')).write_bytes(b'fixed weights')
    if not native:
        (model / 'config.json').write_text('{"vocab_size": 2}', encoding='utf-8')
    evaluation = tmp_path / 'eval.json'
    evaluation.write_text('{"name":"fixture","items":[]}', encoding='utf-8')
    tokens = []
    for label, vocab in [('a', {'x': 0, 'y': 1}), ('b', {'x': 1, 'y': 0})]:
        path = tmp_path / f'{label}.json'
        path.write_text(json.dumps({'model': {'vocab': vocab}, 'added_tokens': []}), encoding='utf-8')
        tokens.append(path)
    calls = {'convert': [], 'evaluate': [], 'roundtrip': []}

    def export(cmd, **kwargs):
        out = Path(cmd[cmd.index('--out') + 1])
        out.mkdir(parents=True, exist_ok=True)
        tokenizer = Path(cmd[cmd.index('--tokenizer') + 1])
        (out / 'tokenizer.json').write_bytes(tokenizer.read_bytes())
        (out / 'tokenizer_config.json').write_text(json.dumps({
            'bos_token': cmd[cmd.index('--bos') + 1], 'eos_token': cmd[cmd.index('--eos') + 1]}), encoding='utf-8')
        (out / 'export_report.json').write_text(json.dumps({'target': q.GRANITE}), encoding='utf-8')

    def convert(py, src, folder, out, *args):
        data = (folder / 'tokenizer.json').read_bytes()
        roles = json.loads((folder / 'tokenizer_config.json').read_text(encoding='utf-8'))
        identity = [hashlib.sha256(data).hexdigest(), roles['bos_token'], roles['eos_token']]
        calls['convert'].append(identity)
        out.write_text(json.dumps(identity), encoding='utf-8')

    def evaluate(binary, path, *args):
        calls['evaluate'].append(json.loads(path.read_text(encoding='utf-8')))
        return dict(score=0, by_kind={}, eval_time=0, tps=0, rejected=0)

    def subprocess_run(cmd, **kwargs):
        if '-c' in cmd:
            return SimpleNamespace(returncode=0)
        tokenizer = Path(cmd[cmd.index('--tokenizer') + 1])
        digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        calls['roundtrip'].append(digest)
        out = Path(cmd[cmd.index('--out') + 1])
        out.mkdir(parents=True, exist_ok=True)
        name = cmd[cmd.index('--name') + 1]
        (out / f'gguf_roundtrip_{name}.md').write_text(digest, encoding='utf-8')
        return SimpleNamespace(returncode=0 if tokenizer == tokens[0] else 2)

    for name, fn in {
        'run': export, 'convert': convert, 'evaluate': evaluate,
        'find_bin': lambda *a: 'stub', 'llama_build': lambda *a: (1, 'stub'),
        'llama_tag': lambda *a: 'stub', 'machine_string': lambda: 'CPU',
        'convert_env': lambda *a: (work, Path(sys.executable)),
        'gguf_meta': lambda *a: {'n_ctx_train': 16, 'pre': q.PRE_TOKENIZER, 'n_vocab': 2},
        'tensor_types': lambda *a: {'router': 'BF16', 'output': 'BF16'},
        'load_eval': lambda *a: [], 'log': lambda *a: None,
    }.items():
        monkeypatch.setattr(q, name, fn)
    monkeypatch.setattr(q.subprocess, 'run', subprocess_run)

    def invoke(tokenizer, bos='<|begin_of_text|>', eos='<|endoftext|>'):
        digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
        scores = tmp_path / f'{tokenizer.stem}-scores.json'
        argv = ['quantize_eval.py', '--checkpoint', str(model), '--tokenizer', str(tokenizer),
                '--tokenizer-sha256', digest, '--work', str(work), '--eval', str(evaluation),
                '--formats', 'bf16', '--ctx', '16', '--no-record', '--no-a3', '--roundtrip',
                '--scores-out', str(scores), '--bos', bos, '--eos', eos]
        with patch.object(sys, 'argv', argv):
            q.main()
        return json.loads(scores.read_text(encoding='utf-8'))

    return work, tokens, calls, invoke


@pytest.mark.parametrize('local_flow', ['native', 'hf'], indirect=True)
def test_local_tokenizer_changes_conversion_and_roundtrip(local_flow):
    work, (a, b), calls, run = local_flow
    digest_a, digest_b = (hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b))
    identity_a = [digest_a, '<|begin_of_text|>', '<|endoftext|>']
    identity_b = [digest_b, '<|begin_of_text|>', '<|endoftext|>']
    first, second = run(a), run(b)
    assert calls['convert'] == [identity_a, identity_b]
    assert calls['evaluate'] == [identity_a, identity_b]
    assert second['tokenizer_sha256'] == digest_b
    assert first['tokenizer_roundtrip']['exit_code'] == 0
    assert second['tokenizer_roundtrip']['exit_code'] == 2
    assert calls['roundtrip'] == [digest_a, digest_b]
    assert len(list(work.glob('*-roundtrip/result.json'))) == 2
    again = run(a)
    assert calls['convert'] == [identity_a, identity_b]
    assert calls['evaluate'] == [identity_a, identity_b, identity_a]
    assert calls['roundtrip'] == [digest_a, digest_b]
    assert again['tokenizer_roundtrip']['exit_code'] == 0


def test_run_name_without_tokenizer_keeps_legacy_names():
    assert q.run_name('model', '0123456789abcdef') == 'model-01234567'
    assert q.run_name('model', '0123456789abcdef', q.ERNIE) == 'model-01234567-ernie'


@pytest.mark.parametrize('local_flow', ['native', 'hf'], indirect=True)
@pytest.mark.parametrize('option', ['bos', 'eos'])
def test_changed_special_token_reconverts(local_flow, option):
    work, (tokenizer, _), calls, run = local_flow
    first = run(tokenizer)
    second = run(tokenizer, **{option: '<|alternate|>'})
    assert len(calls['convert']) == 2
    assert calls['evaluate'] == calls['convert']
    assert calls['convert'][0] != calls['convert'][1]
    assert first['tokenizer_sha256'] == second['tokenizer_sha256']
    assert len(list(work.glob('*-roundtrip/result.json'))) == 2
    run(tokenizer)
    assert len(calls['convert']) == 2


def test_run_name_keeps_ernie_suffix_with_tokenizer():
    digest = hashlib.sha256(b'abcdef0123456789|bos|eos').hexdigest()[:8]
    assert q.run_name('model', '0123456789abcdef', q.ERNIE, tokenizer_sha256='abcdef0123456789',
                      bos='bos', eos='eos') == f'model-01234567-ernie-tok-{digest}'
