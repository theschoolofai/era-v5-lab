"""Cache identity contracts through the real CLIs; external tools/downloads are stand-ins."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quantize_eval as q

REV = 'a' * 40


@pytest.fixture
def flow(tmp_path, monkeypatch):
    work = tmp_path / 'work'
    work.mkdir()
    eval_file = tmp_path / 'eval.json'
    eval_file.write_text('{"name": "fixture", "items": []}', encoding='utf-8')
    calls = {'download': [], 'evaluate': []}

    def download(model, revision, dest):
        calls['download'].append((model, revision))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / 'weights').write_text(model + revision)
        (dest / 'config.json').write_text('{"vocab_size": 8}')

    def convert(py, src, model_dir, output, *args):
        output.write_bytes((model_dir / 'weights').read_bytes())

    monkeypatch.setattr(q, 'hf_download', download)
    monkeypatch.setattr(q, 'convert', convert)
    for name, fn in {
        'find_bin': lambda *a: 'stub', 'llama_build': lambda *a: (1, 'stub'),
        'llama_tag': lambda *a: 'stub', 'machine_string': lambda: 'CPU',
        'convert_env': lambda *a: (work, Path(sys.executable)),
        'gguf_meta': lambda *a: {'n_ctx_train': 16, 'pre': q.PRE_TOKENIZER, 'n_vocab': 8},
        'load_eval': lambda *a: [], 'log': lambda *a: None,
        'tensor_types': lambda *a: {'router': 'BF16', 'output': 'BF16'},
    }.items():
        monkeypatch.setattr(q, name, fn)

    def evaluate(binary, path, *args):
        calls['evaluate'].append(path.read_bytes())
        return {'score': 0, 'by_kind': {}, 'eval_time': 0, 'tps': 0, 'rejected': 0}

    monkeypatch.setattr(q, 'evaluate', evaluate)

    def run(model='one/model', revision=REV, extra=()):
        args = ['quantize_eval.py', '--model', model, '--revision', revision,
                '--work', str(work), '--eval', str(eval_file), '--formats', 'bf16',
                '--ctx', '16', '--no-record', *extra]
        with patch.object(sys, 'argv', args):
            q.main()

    return work, calls, run


@pytest.mark.parametrize('change', [{'revision': 'b' * 40}, {'model': 'two/model'}])
def test_changed_hub_identity_is_refused_before_reuse(flow, change):
    work, calls, run = flow
    run()
    scores = (work / 'model-scores.json').read_bytes()
    with pytest.raises(SystemExit, match='cache identity'):
        run(**change)
    assert len(calls['download']) == len(calls['evaluate']) == 1
    assert (work / 'model-scores.json').read_bytes() == scores


def test_matching_identity_reuses_the_completed_cache(flow):
    work, calls, run = flow
    run()
    original = (work / 'model-bf16.gguf').read_bytes()
    run()
    assert len(calls['download']) == 1
    assert calls['evaluate'] == [original, original]


@pytest.mark.parametrize('artifact', ['model-bf16.gguf', 'model-Q8_0.gguf', 'hf/model/config.json'])
def test_unverified_legacy_cache_is_not_adopted(flow, artifact):
    work, calls, run = flow
    path = work / artifact
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'legacy')
    with pytest.raises(SystemExit, match='cache identity'):
        run()
    assert not calls['download'] and not calls['evaluate']
    assert path.read_bytes() == b'legacy'


def test_changed_cached_base_is_refused(flow):
    work, calls, run = flow
    run()
    (work / 'model-bf16.gguf').write_bytes(b'changed weights')
    with pytest.raises(SystemExit, match='cache identity'):
        run()
    assert len(calls['evaluate']) == 1


def test_changed_tokenizer_is_refused(flow, tmp_path):
    work, calls, run = flow
    tok = tmp_path / 'tok.json'
    for version in (1, 2):
        tok.write_text(json.dumps({'model': {'vocab': {'x': 0}}, 'added_tokens': [], 'version': version}))
        extra = ('--tokenizer', str(tok), '--tokenizer-sha256', hashlib.sha256(tok.read_bytes()).hexdigest())
        if version == 1:
            run(extra=extra)
        else:
            with pytest.raises(SystemExit, match='cache identity'):
                run(extra=extra)
    assert len(calls['evaluate']) == 1


def test_symbolic_revision_is_not_a_pinned_cache_identity(flow):
    _, calls, run = flow
    with pytest.raises(SystemExit, match='40-character'):
        run(revision='main')
    assert not calls['download'] and not calls['evaluate']


@pytest.fixture
def kl_flow(flow, tmp_path, monkeypatch):
    path = HERE.parent / 'quality/kl_eval.py'
    if not path.is_file():
        pytest.skip('optional quality evaluator is not included in this export')
    work, _, run = flow
    run()
    spec = importlib.util.spec_from_file_location('g12_kl_cache_test', path)
    kl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kl)
    text = tmp_path / 'text.txt'
    text.write_text('fixed evaluation text')
    state = {'runtime': 'stub-v1', 'calls': [], 'fail': False}
    monkeypatch.setattr(kl, 'text_file', lambda *a: text)
    monkeypatch.setattr(kl, 'llama_version', lambda *a: state['runtime'])
    monkeypatch.setattr(kl.quantize_eval, 'machine_string', lambda: 'CPU')

    def perplexity(args, gguf, ngl, extra, log):
        reference = Path(extra[extra.index('--kl-divergence-base') + 1])
        state['calls'].append(reference)
        reference.write_bytes(b'partial' if state['fail'] else b'complete reference')
        if state['fail']:
            raise RuntimeError('injected interrupted reference')
        return 'Final estimate: PPL = 2.0 +/- 0.1', 0

    monkeypatch.setattr(kl, 'perplexity', perplexity)

    def run_kl(revision=REV):
        with patch.object(sys, 'argv', ['kl_eval.py', '--model', 'one/model', '--revision', revision,
                                      '--work', str(work), '--formats', '', '--out', str(tmp_path / 'kl.csv')]):
            kl.main()

    return work, text, state, run_kl


def test_kl_refuses_another_revision_before_scoring(kl_flow):
    _, _, state, run = kl_flow
    with pytest.raises(SystemExit, match='cache identity'):
        run(revision='b' * 40)
    assert not state['calls']


def test_kl_matching_inputs_reuse_reference(kl_flow):
    _, _, state, run = kl_flow
    run()
    run()
    assert len(state['calls']) == 1


@pytest.mark.parametrize('change', ['text', 'runtime'])
def test_kl_reference_is_bound_to_text_and_runtime(kl_flow, change):
    _, text, state, run = kl_flow
    run()
    if change == 'text':
        text.write_text('changed evaluation text')
    else:
        state['runtime'] = 'stub-v2'
    run()
    assert len(state['calls']) == 2
    assert state['calls'][0] != state['calls'][1]


def test_interrupted_kl_reference_is_not_reused(kl_flow):
    _, _, state, run = kl_flow
    state['fail'] = True
    with pytest.raises(RuntimeError, match='interrupted'):
        run()
    state['fail'] = False
    run()
    assert len(state['calls']) == 2


@pytest.mark.parametrize('payload', ['not json', '[]', '{}',
    json.dumps({'schema': 1, 'identity': {'model': 'one/model', 'revision': REV,
                'tokenizer_sha256': None, 'bos': None, 'eos': None}})])
def test_malformed_receipt_is_refused_before_work(flow, payload):
    work, calls, run = flow
    (work / 'model-cache.json').write_text(payload)
    with pytest.raises(SystemExit, match='cache identity'):
        run()
    assert not calls['download'] and not calls['evaluate']


def test_interrupted_conversion_is_not_adopted_on_retry(flow, monkeypatch):
    work, calls, run = flow
    original = q.convert

    def interrupted(py, src, model_dir, output, *args):
        output.write_bytes(b'incomplete conversion')
        raise RuntimeError('interrupted converter')

    with monkeypatch.context() as context:
        context.setattr(q, 'convert', interrupted)
        with pytest.raises(RuntimeError, match='interrupted converter'):
            run()
    assert q.convert is original
    with pytest.raises(SystemExit, match='cache identity'):
        run()
    assert len(calls['download']) == 1 and not calls['evaluate']
    assert (work / 'model-bf16.gguf').read_bytes() == b'incomplete conversion'


def test_kl_refuses_a_changed_base_before_scoring(kl_flow):
    work, _, state, run = kl_flow
    (work / 'model-bf16.gguf').write_bytes(b'wrong baseline')
    with pytest.raises(SystemExit, match='cache identity'):
        run()
    assert not state['calls']


def test_kl_reference_is_bound_to_a_replaced_verified_base(kl_flow):
    work, _, state, run = kl_flow
    run()
    base = work / 'model-bf16.gguf'
    base.write_bytes(b'replacement verified conversion')
    receipt = work / 'model-cache.json'
    # Importing another verified conversion and its receipt must not reuse the old reference.
    record = json.loads(receipt.read_text()) if receipt.exists() else {
        'schema': 1, 'identity': {'model': 'one/model', 'revision': REV}}
    record['bf16_sha256'] = hashlib.sha256(base.read_bytes()).hexdigest()
    receipt.write_text(json.dumps(record))
    run()
    assert len(state['calls']) == 2
    assert state['calls'][0] != state['calls'][1]
