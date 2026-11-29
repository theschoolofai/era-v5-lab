"""Generated job policy: real ledger, shards, reconciliation and independent leak check.

All documents and the reduced one-pack scope are synthetic. Upstream stages are
adopted fixtures and F2 is the existing stand-in; the ledger, shard writer/verifier, reconciliation and leak check run for real.
"""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

pa = pytest.importorskip('pyarrow')
import pyarrow.parquet as pq

JOB = Path(__file__).resolve().parents[1]
REPO = JOB.parents[3]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("plant_leak", [False, True])
def test_generated_policy_shards_reconciles_and_checks_leaks(tmp_path, monkeypatch, plant_leak):
    if '--validation-fraction' not in (REPO / 'teams/01-data-a/shards/run_shards.py').read_text():
        pytest.skip('requires PR #952 validation-shard support; validate in the combined checkout')
    sys.path.insert(0, str(REPO / 'teams/01-data-a/shards/tests'))
    import synthetic_run as synthetic
    import run_shards  # noqa: F401  (adds G6's tokenizer package to sys.path)
    from dataio.tokenizer import BrahmicTokenizer

    builder = module('validation_job_builder', JOB / 'build_inventory.py')
    prepare = module('validation_job_prepare', JOB / 'prepare_run.py')
    pack = 'en-fineweb-edu'
    scope = json.loads((JOB / 'approved_inputs.json').read_text())
    scope['packs'] = [p for p in scope['packs'] if p['pack_id'] == pack]
    scope['allowed_train_packs'] = [pack]
    scope['tsai_manifest_approval'] = 'Synthetic one-pack test scope; not a production approval.'
    job = tmp_path / 'job'
    job.mkdir()
    (job / 'approved_inputs.json').write_text(json.dumps(scope))
    monkeypatch.setattr(prepare, 'HERE', job)
    monkeypatch.setattr(prepare, 'REPO', tmp_path)

    def doc(doc_id, text=None):
        if text is None:
            text = f'The river carries water past the {doc_id} station to the sea.\n'
        return {'doc_id': doc_id, 'text': text, 'pack_id': pack, 'lang_label': 'en', 'url': ''}

    parts = {('train', f'{pack}/part-00000.parquet'): [doc('train-kept'), doc('train-f2')],
             ('heldout', f'{pack}/part-00000.parquet'): [doc('validation-kept'), doc('validation-f2')],
             ('heldout', f'{pack}/part-00001.parquet'): [doc('empty-text', '')],
             ('heldout', f'{pack}/part-00002.parquet'): [doc('all-f2')]}
    if plant_leak:
        parts[('heldout', f'{pack}/part-00000.parquet')][0]['text'] = parts[('train', f'{pack}/part-00000.parquet')][0]['text']
    raw = tmp_path / 'raw'
    for (split, part), docs in parts.items():
        dst = raw / split / part
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(docs), dst)
    bundle = tmp_path / 'out/inputs'
    builder.build(raw, bundle, job / 'approved_inputs.json')

    # Use G6's cached baseline only in this synthetic test; production keeps p1536 pinned.
    tokenizer = BrahmicTokenizer().path
    monkeypatch.setattr(prepare, 'TOKENIZER_SHA256', prepare.sha256(tokenizer))
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_bytes(b'synthetic model pin')
    monkeypatch.setattr(prepare, 'MODEL_FILES', {
        'config.json': ((model / 'config.json').stat().st_size, prepare.sha256(model / 'config.json'))})
    generated = json.loads(prepare.prepare(bundle, raw, tokenizer, None, 'validation-policy', model).read_text())
    assert generated['stages']['shards']['dataset_version'] == 'corpus-v1'
    shards = {**generated['stages']['shards'], 'any_tokenizer': True, 'dataset_version': 'test',
              'pack_table': str(bundle / 'pack_metadata.json')}
    assert shards['split'] == 'all' and shards['validation_fraction'] == 1.0

    # Bind the adopted synthetic cleaned fixture and raw ledger to the generated inventory.
    monkeypatch.setattr(synthetic, 'raw_sha', lambda split, part: prepare.sha256(raw / split / part))
    write_config = synthetic.write_config

    def with_inventory(path, outs, **extra):
        path = write_config(path, outs, **extra)
        config = json.loads(path.read_text())
        config['inventory'] = str(bundle / 'expected_inventory.json')
        config['stages']['ledger'] = {'raw': str(raw)}
        path.write_text(json.dumps(config))
        summary_path = outs['cleaned'] / 'job_summary.json'
        summary = json.loads(summary_path.read_text())
        summary['manifest_sha256'] = prepare.sha256(bundle / 'input_manifest.json')
        summary_path.write_text(json.dumps(summary))
        for (split, part), docs in parts.items():
            report = outs['cleaned'] / 'reports' / split / (part + '.json')
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text(json.dumps({'input_rows': len(docs), 'input_sha256': prepare.sha256(raw / split / part),
                                          'actions': {'keep': len(docs), 'fix': 0, 'drop': 0}}))
        return path

    monkeypatch.setattr(synthetic, 'write_config', with_inventory)
    assert generated['stages']['leak'] == {'workers': 16}

    def execute():
        return synthetic.make_run(tmp_path / 'pipeline', monkeypatch, parts,
                                  f2_drop=('train-f2', 'validation-f2', 'all-f2'), shards=shards,
                                  reconcile=True, leak=generated['stages']['leak'])

    if plant_leak:
        with pytest.raises(synthetic.rp.Stop, match='leak: no validation document'):
            execute()
        run = tmp_path / 'pipeline/runs/test-run'
        manifest = json.loads((run / 'pipeline_manifest.json').read_text())
        assert manifest['stages'][-1]['stage'] == 'reconcile'
        assert json.loads((run / 'reconcile/reconcile_summary.json').read_text())['ok']
        leaks = json.loads((run / 'leak/leak_summary.json').read_text())
        assert not leaks['passed'] and leaks['leaks']['pairs'] == 1
        assert leaks['leaks']['by_level']['tokens']['pairs'] == 1
        assert leaks['leaks']['by_level']['h1']['pairs'] == 1
        return
    run = execute()
    manifest = json.loads((run / 'pipeline_manifest.json').read_text())
    assert all(check['ok'] for check in manifest['checks'])
    assert [s['stage'] for s in manifest['stages']][-3:] == ['shards', 'reconcile', 'leak']
    assert manifest['stages'][-1]['command'][-2:] == ['--workers', '16']
    leak = json.loads((run / 'leak/leak_summary.json').read_text())
    assert leak['passed'] and leak['leaks']['pairs'] == 0
    assert json.loads((run / 'inventory_check.json').read_text())['ok']
    summary = json.loads((run / 'shards/shards_summary.json').read_text())
    statuses = {name: entry['status'] for name, entry in summary['parts'].items()}
    assert statuses == {f'train/{pack}/part-00000.parquet': 'written',
                        f'heldout/{pack}/part-00000.parquet': 'written',
                        f'heldout/{pack}/part-00001.parquet': 'all_left_out',
                        f'heldout/{pack}/part-00002.parquet': 'empty'}
    assert not any(entry.get('left_out', {}).get('not_in_slice', 0) for entry in summary['parts'].values())
    shard_manifests = [json.loads(p.read_text()) for p in (run / 'shards').glob(f'{pack}-*.json')
                       if not p.name.endswith('.quality_report.json')]
    assert {m['split'] for m in shard_manifests} == {'train', 'validation'}
    assert len({m['cleaning_pipeline_sha256'] for m in shard_manifests}) == 1
    reconcile = json.loads((run / 'reconcile/reconcile_summary.json').read_text())
    assert reconcile['kept'] == 3 and reconcile['totals']['in_shard'] == 2
    assert reconcile['totals']['left_out:empty'] == 1 and reconcile['ok']
    assert all(check['ok'] for check in reconcile['checks'])
